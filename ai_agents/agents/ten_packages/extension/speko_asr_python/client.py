import asyncio
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import urlparse, urlunparse

import websockets
from websockets.asyncio.client import ClientConnection
from websockets.exceptions import InvalidStatus, WebSocketException

from .continuation import (
    ContinuingSpeechSession,
    DialCancelled,
    DialRefused,
    DialUnknown,
    Limits,
    _NEVER_RETRY,
)
from .continuation_compat import ClientWebSocketResponse, GatewayError

EventHandler = Callable[[dict[str, Any]], Awaitable[None]]
DisconnectHandler = Callable[["SpekoRouterError | None"], Awaitable[None]]


class SpekoRouterError(Exception):
    def __init__(
        self,
        code: str,
        message: str,
        *,
        retryable: bool = False,
        request_id: str = "",
        hint: str = "",
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable
        self.request_id = request_id
        self.hint = hint

    @classmethod
    def from_event(cls, event: dict[str, Any]) -> "SpekoRouterError":
        error = event.get("error", {})
        return cls(
            str(error.get("code", "relay_error")),
            str(error.get("message", "Speko Router error")),
            retryable=bool(error.get("retryable", False)),
            request_id=str(error.get("request_id", "")),
            hint=str(error.get("hint", "")),
        )


class SpekoContinuationError(SpekoRouterError):
    """A continuing session gave up continuing the stream. Its cause (even a
    refused route) proves nothing about a fresh session, which classifies
    its own handshake."""

    # The Router refused a continuation dial outright: no outage spent it.
    refused = False


class SpekoCommitTimeout(SpekoRouterError):
    """input.commit got no transcript.final; the session itself is intact."""


# Set on a transcript.final that answers a commit whose caller stopped waiting
# (timeout); holds the context that caller passed to commit().
LATE_COMMIT_CONTEXT = "speko_late_commit_context"

# Router errors a new session cannot fix (the continuation module's own list).
NEVER_RETRY_CODES = frozenset(
    {
        "invalid_request",
        "authentication_failed",
        "insufficient_credit",
        "budget_exhausted",
    }
)

# Refusals of the account itself: a fresh session would be refused the same
# way, so they end the stream even when a continuation met them.
ACCOUNT_REFUSAL_CODES = frozenset(
    {"authentication_failed", "insufficient_credit"}
)

# Commit answers that arrived before commit() learned their id, kept so that
# commit() still sees them. More than this many means nobody is asking.
MAX_EARLY_ANSWERS = 64

# Timed-out commits kept for a late answer. One more means the Router has
# stopped answering: that timeout resets the session instead.
MAX_ABANDONED_COMMITS = 3


class _PendingCommit:
    """An input.commit sent and not yet answered by a transcript.final."""

    def __init__(self, commit_id: str, context: Any) -> None:
        self.answered: asyncio.Future[None] = (
            asyncio.get_running_loop().create_future()
        )
        # An abandoned commit's failure has nobody awaiting it.
        self.answered.add_done_callback(
            lambda future: future.cancelled() or future.exception()
        )
        self.commit_id = commit_id
        self.context = context
        self.abandoned = False


def _upgrade_error(error: InvalidStatus) -> SpekoRouterError:
    """A refused WebSocket upgrade as a SpekoRouterError."""
    try:
        event = json.loads(error.response.body)
    except (ValueError, TypeError):
        event = {}
    if isinstance(event, dict) and isinstance(event.get("error"), dict):
        return SpekoRouterError.from_event(event)
    status = error.response.status_code
    code = {
        400: "invalid_request",
        401: "authentication_failed",
        403: "authentication_failed",
        402: "insufficient_credit",
        404: "route_not_found",
        429: "rate_limited",
    }.get(status, "relay_error")
    return SpekoRouterError(
        code,
        f"Speko Router WebSocket upgrade failed ({status})",
        retryable=status >= 500 or status == 429,
    )


# Refusals the continuing session answers by dialing again (continuation.py),
# so they never end the recovery as a refusal.
_SESSION_RETRIES = frozenset(
    {"request_in_progress", "request_already_started", "concurrency_exhausted"}
)


def _gives_up(code: str, retryable: bool) -> bool:
    """The continuing session ends its recovery on this refusal: the Router
    answered, so the fresh session that follows keeps its own attempts."""
    return code not in _SESSION_RETRIES and (
        not retryable or code in _NEVER_RETRY
    )


def _unanswered() -> "SpekoCommitTimeout":
    return SpekoCommitTimeout(
        "commit_unanswered",
        "Speko ASR stream ended before answering the commit",
        retryable=True,
    )


def _session_error(error: GatewayError) -> SpekoRouterError:
    """A continuing session's failure: it could not continue the stream (its
    outage budget ran out or the Router refused), or it refused input."""
    code = error.code or "relay_error"
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", code):
        code = "relay_error"
    if code == "retry_exhausted" or code in ACCOUNT_REFUSAL_CODES:
        # The owner's own reconnect ceiling, raised from before_redial, or
        # the account refused: no new session can help.
        return SpekoRouterError(
            code,
            f"Speko ASR stream could not be continued ({code})",
            retryable=False,
        )
    # Not str(error): the session's message can quote a Router error code.
    return SpekoContinuationError(
        code,
        f"Speko ASR stream could not be continued ({code})",
        retryable=code not in NEVER_RETRY_CODES,
        request_id=error.request_id,
    )


def websocket_url(base_url: str, path: str) -> str:
    parsed = urlparse(base_url)
    scheme = {"https": "wss", "http": "ws"}.get(parsed.scheme, parsed.scheme)
    base_path = parsed.path.rstrip("/")
    return urlunparse((scheme, parsed.netloc, f"{base_path}{path}", "", "", ""))


class SpekoASRClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        configure: dict[str, Any],
        ready_timeout_sec: float,
        finalize_timeout_sec: float,
        on_event: EventHandler,
        on_disconnect: DisconnectHandler,
        continuation: bool = False,
        before_redial: Callable[[], Awaitable[None]] | None = None,
        on_delivered: Callable[[int], None] | None = None,
        sample_rate: int = 16000,
        channels: int = 1,
    ) -> None:
        self.api_key = api_key
        self.url = websocket_url(base_url, "/v1/stt/stream")
        self.configure = configure
        self.ready_timeout_sec = ready_timeout_sec
        self.finalize_timeout_sec = finalize_timeout_sec
        self.on_event = on_event
        self.on_disconnect = on_disconnect
        # Ask the Router to continue a dropped stream in a new session; used
        # only when its session.ready confirms continuation.
        self.continuation = continuation
        # Awaited before every dial a continuing session makes: the owner's
        # reconnect policy (backoff, attempt ceiling). Raising GatewayError
        # with code retry_exhausted ends the stream.
        self.before_redial = before_redial
        # Called with the bytes a socket of the continuing session got for the
        # first time, as soon as it got them.
        self.on_delivered = on_delivered
        self.sample_rate = sample_rate
        self.channels = channels

        self.request_id = ""
        self.route: dict[str, Any] = {}
        self.usage: dict[str, Any] = {}
        self._ws: ClientConnection | None = None
        self._listener_task: asyncio.Task[None] | None = None
        # Sent commits by commit_id, oldest first. The Router answers each
        # input.commit with exactly one transcript.final.
        self._pending_commits: dict[str, _PendingCommit] = {}
        # Set from session.ready "commit_ids": the Router stamps each answer
        # with its commit's commit_id, so only that final answers it and a
        # final without one is the provider's own. Without it the Router
        # answers commits in order.
        self._correlated = False
        self._audio_since_commit = False
        self._ready = False
        self._closing = False
        # Set while a continuing session owns the stream: it replays its
        # audio log into a new session when the socket drops.
        self._session: ContinuingSpeechSession | None = None
        # Why the continuing session's reader ended, once it has.
        self._failure: SpekoRouterError | None = None
        # The furthest stream position any socket of the session received.
        self._delivered_high = 0
        self._undelivered_at_close = 0
        # Where the write on the wire ends on the stream, when it is past
        # what any socket got.
        self._in_flight: int | None = None
        # Where the continuing session's finals have closed the stream
        # (covered_ms, or a timed final's end), and whether the Router ended
        # it with session.closed (all audio answered).
        self._finalized_ms = 0
        self._covered_seen = False
        self._closed_cleanly = False
        # Set by the owner: where this client's stream starts on its timeline
        # and the report metadata of the TEN session it carries.
        self.origin_ms = 0
        self.report_metadata: dict[str, Any] | None = None
        self._lost_at_close = (0, 0)
        # A continuation dial was refused outright (not an outage).
        self._refused = False
        self._early_answers: dict[str, bool] = {}

    def stop_redials(self) -> None:
        """Called when the owner stops or replaces this client, before it
        waits for anything: from here no redial opens a socket."""
        self._closing = True

    async def _session_failure(self, error: GatewayError) -> SpekoRouterError:
        """The error for a send or commit the continuing session refused.

        A session that failed closes itself before its reader reports why;
        a write that meets it closed in between waits for that report, so
        the stream ends with its real cause (an account refusal is fatal)
        rather than with a plain closed session."""
        session, task = self._session, self._listener_task
        closed = session is not None and (
            session._closed  # pylint: disable=protected-access
            or session._ended  # pylint: disable=protected-access
        )
        if (
            closed
            and not self._closing
            and task is not None
            and task is not asyncio.current_task()
        ):
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=3.0)
            except (asyncio.TimeoutError, Exception):
                pass
        return self._failure or _session_error(error)

    @property
    def recovering(self) -> bool:
        """The continuing session is between a drop and catching up."""
        return self._session is not None and self._session.recovering

    def undelivered_bytes(self) -> int:
        """Once closed: audio the continuing session accepted that no socket
        ever got. Read after close, when no write is still in flight."""
        return self._undelivered_at_close

    def delivered_bytes(self) -> int:
        """Where the current socket of the continuing session has got to: a
        replay's position while it runs, the live edge after."""
        session = self._session
        # pylint: disable-next=protected-access
        return session._delivered if session is not None else 0

    def accepted_bytes(self) -> int:
        """Audio the continuing session has accepted: the stream position
        the next chunk starts at."""
        session = self._session
        # pylint: disable-next=protected-access
        return session._appended if session is not None else 0

    def in_flight_bytes(self) -> int:
        """New audio of the write on the wire now: a result can arrive for it
        before the write returns, but it is not delivered yet."""
        if self._in_flight is None:
            return 0
        return max(0, self._in_flight - self._delivered_high)

    def lost_span_ms(self) -> tuple[int, int]:
        """Once closed: (from, to) on the stream timeline, the audio no final
        covered when the stream ended without the Router's session.closed
        (a drop, or a recovery abandoned). (0, 0) when nothing was lost."""
        return self._lost_at_close

    def _note_final(self, data: dict[str, Any]) -> None:
        covered = data.get("covered_ms")
        if type(covered) is int and covered >= 0:
            # Once a session sends covered_ms, it alone says how far the
            # audio is finalized: a segment past it, earlier or later,
            # proves nothing.
            self._finalized_ms = (
                max(self._finalized_ms, covered)
                if self._covered_seen
                else covered
            )
            self._covered_seen = True
            return
        if self._covered_seen:
            return
        for segment in data.get("segments") or []:
            end = segment.get("end_ms") if isinstance(segment, dict) else None
            if type(end) is int:
                self._finalized_ms = max(self._finalized_ms, end)

    def _sent(self, size: int) -> None:
        """A write of size bytes started on a socket of the continuing
        session: note where it ends, if past what any socket got."""
        session = self._session
        self._in_flight = None
        if session is None:
            return
        # pylint: disable-next=protected-access
        end = session._delivered + size
        if end > self._delivered_high:
            self._in_flight = end

    def _written(self, _size: int) -> None:
        """The write completed: its audio is delivered and counts."""
        end, self._in_flight = self._in_flight, None
        if end is not None:
            self._deliver_to(end)

    def _unsent(self, _size: int) -> None:
        """The write failed. Audio of it a final already covered was
        received all the same; the rest stays in the replay log and counts
        when a socket does get it."""
        self._in_flight = None
        self._deliver_finalized()

    def _deliver_finalized(self) -> None:
        """Audio a final's covered_ms acknowledged was received, whatever its
        write returned. A segment's end acknowledges nothing."""
        session = self._session
        if session is not None and self._covered_seen:
            # pylint: disable=protected-access
            self._deliver_to(
                min(session._position(self._finalized_ms), session._appended)
            )

    def _deliver_to(self, position: int) -> None:
        if position > self._delivered_high:
            new = position - self._delivered_high
            self._delivered_high = position
            if self.on_delivered is not None:
                self.on_delivered(new)

    def _adapter(self, connection: ClientConnection) -> ClientWebSocketResponse:
        adapter = ClientWebSocketResponse(connection)
        adapter.on_sent = self._sent
        adapter.on_written = self._written
        adapter.on_unsent = self._unsent
        return adapter

    @property
    def continuing(self) -> bool:
        """A continuing session owns the stream: its times are on one stream
        timeline across drops and commits."""
        return self._session is not None

    @property
    def is_ready(self) -> bool:
        return self._ready and not self._closing and self._ws is not None

    async def connect(self) -> None:
        if self.is_ready:
            return

        self._closing = False
        configure = dict(self.configure)
        if self.continuation:
            # An empty continuation asks the Router to confirm it supports
            # continuing this stream later.
            configure["continuation"] = {}
        try:
            self._ws = await self._open_socket(uuid.uuid4().hex)
            configure_frame = json.dumps(configure, separators=(",", ":"))
            await self._ws.send(configure_frame)
            raw = await asyncio.wait_for(
                self._ws.recv(), timeout=self.ready_timeout_sec
            )
            event = self._decode_text_event(raw)
            if event.get("type") == "error":
                raise SpekoRouterError.from_event(event)
            if event.get("type") != "session.ready":
                raise SpekoRouterError(
                    "relay_error",
                    "Expected session.ready from Speko Router",
                    retryable=True,
                )
            self.request_id = str(event.get("request_id", ""))
            self.route = dict(event.get("route", {}))
            self._pending_commits.clear()
            self._early_answers.clear()
            self._correlated = event.get("commit_ids") is True
            self._audio_since_commit = False
            self._session = None
            if (
                self.continuation
                and event.get("continuation") is True
                # Without commit ids a replayed, already answered commit would
                # answer a later finalize: continue only with them.
                and event.get("commit_ids") is True
            ):
                self._session = self._continuing_session(event)
            self._ready = True
            await self.on_event(event)
            if self._session is not None:
                self._listener_task = asyncio.create_task(
                    self._listen_continuing(self._session)
                )
            else:
                self._listener_task = asyncio.create_task(self._listen())
        except InvalidStatus as error:
            await self._close_socket()
            raise _upgrade_error(error) from error
        except (Exception, asyncio.CancelledError):
            await self._close_socket()
            raise

    async def _open_socket(self, idempotency_key: str) -> ClientConnection:
        return await websockets.connect(
            self.url,
            additional_headers={
                "Authorization": f"Bearer {self.api_key}",
                "Idempotency-Key": idempotency_key,
            },
            open_timeout=self.ready_timeout_sec,
            close_timeout=2.0,
        )

    def _continuing_session(
        self, ready: dict[str, Any]
    ) -> ContinuingSpeechSession:
        assert self._ws is not None
        route = ready.get("route")
        return ContinuingSpeechSession(
            dial=self._dial,
            configure=dict(self.configure),
            websocket=self._adapter(self._ws),
            ready=ready,
            metadata={
                "request_id": str(ready.get("request_id", "")),
                "route": dict(route) if isinstance(route, dict) else {},
            },
            sample_rate=self.sample_rate,
            channels=self.channels,
            # The owner's before_redial paces redials; the session's own
            # retry delay would add to its backoff.
            limits=(
                Limits(retry_delay=0.0)
                if self.before_redial is not None
                else None
            ),
        )

    async def _stop_redial(self) -> None:
        """A redial while this client closes: end the session instead."""
        session = self._session
        if session is not None:
            await session.aclose()
        raise DialCancelled()

    async def _dial(
        self, configure: str, key: str, cancelled: Callable[[], bool]
    ) -> tuple[ClientWebSocketResponse, dict[str, Any]]:
        """Open the next session for a continuing stream: DialRefused when
        the Router answered with an error, DialUnknown when it may or may not
        have started the request, DialCancelled when the stream was closed
        before the configure went out."""
        connection: ClientConnection | None = None
        if self._closing:
            await self._stop_redial()
        # Says how the latest dial ended: a refusal earlier in this recovery
        # is no answer now (not even when the budget check below ends it).
        self._refused = False
        if self.before_redial is not None:
            await self.before_redial()
        if self._closing:
            # Stop began during the backoff: no new socket.
            await self._stop_redial()

        async def establish() -> tuple[ClientWebSocketResponse, dict]:
            nonlocal connection
            if self._closing:
                # Stop landed before this task's first step: no handshake.
                raise DialCancelled()
            connection = await self._open_socket(key)
            if cancelled() or self._closing:
                # No configure went out, so no session started.
                raise DialCancelled()
            await connection.send(configure)
            raw = await connection.recv()
            if not isinstance(raw, str):
                raise DialUnknown()
            try:
                event = json.loads(raw)
            except ValueError:
                raise DialUnknown() from None
            if not isinstance(event, dict):
                raise DialUnknown()
            if event.get("type") == "error":
                error = event.get("error")
                error = error if isinstance(error, dict) else {}
                retryable = error.get("retryable") is True
                code = str(error.get("code") or "")
                self._refused = _gives_up(code, retryable)
                raise DialRefused(code, retryable)
            if (
                event.get("type") != "session.ready"
                or not isinstance(event.get("request_id"), str)
                or not event["request_id"]
            ):
                raise GatewayError(
                    "Expected session.ready from Speko Router", retryable=False
                )
            if not isinstance(event.get("route"), dict):
                event["route"] = {}
            return self._adapter(connection), event

        try:
            return await asyncio.wait_for(establish(), self.ready_timeout_sec)
        except BaseException as error:
            if connection is not None:
                try:
                    await connection.close()
                except Exception:
                    pass
            if isinstance(error, InvalidStatus):
                refusal = _upgrade_error(error)
                if refusal.code == "relay_error" and refusal.retryable:
                    # A 5xx without a Router envelope proves nothing about
                    # the request behind it.
                    raise DialUnknown() from None
                # Refused outright (a 404, say): an answer, not an outage.
                self._refused = _gives_up(refusal.code, refusal.retryable)
                raise DialRefused(refusal.code, refusal.retryable) from None
            if isinstance(
                error,
                (
                    OSError,
                    asyncio.TimeoutError,
                    TimeoutError,
                    WebSocketException,
                ),
            ):
                raise DialUnknown() from None
            raise

    async def send_audio(self, audio: bytes) -> None:
        if not self.is_ready or self._ws is None:
            raise SpekoRouterError(
                "relay_error", "Speko ASR session is not ready", retryable=True
            )
        if self._session is not None:
            try:
                await self._session.send_audio(audio)
            except GatewayError as error:
                raise await self._session_failure(error) from error
        else:
            await self._ws.send(audio)
        if audio:
            self._audio_since_commit = True

    async def commit(self, context: Any = None) -> None:
        """Finalize the audio sent since the last commit.

        Returns when the Router answers this commit. A provider final that
        arrives first does not show where its audio ends, so any audio sent
        since the last commit is committed and its own answer awaited.

        Raises SpekoCommitTimeout when no answer came but the session is still
        usable. A Router without commit ids answers in order, so a missing
        answer would shift every later pairing: there the timeout is a plain
        SpekoRouterError, and the session must be reset. So is a timeout that
        leaves more than MAX_ABANDONED_COMMITS commits unanswered.
        """
        if not self.is_ready or self._ws is None:
            raise SpekoRouterError(
                "relay_error", "Speko ASR session is not ready", retryable=True
            )
        if not self._audio_since_commit:
            return
        if self._session is not None:
            pending = await self._commit_continuing(context)
        else:
            pending = _PendingCommit(uuid.uuid4().hex, context)
            self._pending_commits[pending.commit_id] = pending
            try:
                await self._ws.send(
                    json.dumps(
                        {
                            "type": "input.commit",
                            "commit_id": pending.commit_id,
                        },
                        separators=(",", ":"),
                    )
                )
            except BaseException:
                # Never sent, so the Router owes it no answer.
                del self._pending_commits[pending.commit_id]
                raise
        self._audio_since_commit = False
        try:
            await asyncio.wait_for(
                asyncio.shield(pending.answered),
                timeout=self.finalize_timeout_sec,
            )
        except asyncio.TimeoutError as error:
            # Stays outstanding: its late final must answer it, not the next.
            pending.abandoned = True
            abandoned = sum(
                commit.abandoned for commit in self._pending_commits.values()
            )
            if abandoned > MAX_ABANDONED_COMMITS:
                raise SpekoRouterError(
                    "request_timeout",
                    f"Speko Router left {abandoned} commits unanswered",
                    retryable=True,
                ) from error
            if self._correlated:
                raise SpekoCommitTimeout(
                    "request_timeout",
                    "Timed out waiting for a final Speko transcript",
                    retryable=True,
                ) from error
            raise SpekoRouterError(
                "request_timeout",
                "Timed out waiting for a final Speko transcript; in-order "
                "answers can no longer be paired",
                retryable=True,
            ) from error
        except asyncio.CancelledError:
            pending.abandoned = True
            raise

    async def _commit_continuing(self, context: Any) -> _PendingCommit:
        """Send a commit through the continuing session, which keeps it in
        its log so a replay sends it again in its place."""
        assert self._session is not None
        # Registered before the write: without commit ids the answer is the
        # next final, which can arrive while the commit is being written.
        pending = _PendingCommit(uuid.uuid4().hex, context)
        self._pending_commits[pending.commit_id] = pending
        try:
            commit_id = await self._session.commit_audio()
        except BaseException as error:
            self._pending_commits.pop(pending.commit_id, None)
            if isinstance(error, GatewayError):
                raise await self._session_failure(error) from error
            raise
        if commit_id is None or pending.answered.done():
            # Answered in order (or already, by the next final).
            return pending
        # Answers carry the session's id: re-key the placeholder.
        self._pending_commits.pop(pending.commit_id, None)
        pending.commit_id = commit_id
        if commit_id in self._early_answers:
            # Its final was delivered, handler and all, while the commit
            # was being written.
            if self._early_answers.pop(commit_id):
                pending.answered.set_exception(_unanswered())
            else:
                pending.answered.set_result(None)
        else:
            self._pending_commits[commit_id] = pending
        return pending

    async def close(self, *, drain: bool = True) -> None:
        self._closing = True
        if self._session is not None and self._session.recovering:
            # No session to drain: close now rather than let it redial.
            drain = False
        elif self._session is not None:
            try:
                # Once a replay has caught up, so the last audio is answered.
                await self._session.finish()
            except Exception:
                pass
        elif self._ws is not None and self._ready:
            try:
                await self._ws.send('{"type":"session.close"}')
            except Exception:
                pass
        task = self._listener_task
        try:
            if (
                drain
                and task is not None
                and task is not asyncio.current_task()
            ):
                await asyncio.wait_for(asyncio.shield(task), timeout=2.0)
        except asyncio.TimeoutError:
            pass
        finally:
            await self._close_socket()

    async def _listen(self) -> None:
        error: SpekoRouterError | None = None
        try:
            assert self._ws is not None
            async for raw in self._ws:
                if isinstance(raw, bytes):
                    raise SpekoRouterError(
                        "relay_error",
                        "Unexpected binary frame on Speko ASR session",
                        retryable=True,
                    )
                event = self._decode_text_event(raw)
                event_type = event.get("type")
                if event_type == "error":
                    error = SpekoRouterError.from_event(event)
                    break
                if event_type == "usage.updated":
                    self.usage = dict(event.get("usage", {}))
                elif event_type == "session.closed":
                    self.usage = dict(event.get("usage", {}))
                    await self.on_event(event)
                    break

                await self._dispatch(event)
        except SpekoRouterError as caught:
            error = caught
        except Exception as caught:  # pragma: no cover - transport-specific
            error = SpekoRouterError("relay_error", str(caught), retryable=True)
        finally:
            await self._end(error)

    async def _listen_continuing(
        self, session: ContinuingSpeechSession
    ) -> None:
        """Read a continuing session. Its drops never reach here: it opens
        the next session itself and says so with session.reconnecting,
        session.continued or session.restarted, and session.gap."""
        error: SpekoRouterError | None = None
        try:
            async for item in session.events():
                kind, data = item.type, dict(item.data)
                if kind == "usage.progress":
                    self.usage = data
                    await self._dispatch(
                        {"type": "usage.updated", "usage": data}
                    )
                elif kind == "usage.reported":
                    self.usage = data
                elif kind == "session.closed":
                    self._closed_cleanly = True
                    await self.on_event({"type": kind, "usage": self.usage})
                    break
                else:
                    if kind == "transcript.final":
                        # Read as it arrives: a final can cover audio whose
                        # write has not returned yet (or never will).
                        self._note_final(data)
                        self._deliver_finalized()
                    if kind == "session.reconnecting":
                        # Before the next session's replay resets it.
                        self._delivered_high = max(
                            self._delivered_high,
                            session._delivered,  # pylint: disable=protected-access
                        )
                        # The dropped socket is still the session's own here.
                        # pylint: disable-next=protected-access
                        dropped = session._ws
                        data["clean"] = (
                            data.get("cause") == "socket_closed"
                            and getattr(dropped, "clean_close", False) is True
                        )
                    if kind in {"session.continued", "session.restarted"}:
                        self.request_id = str(data.get("request_id", ""))
                        self.route = dict(data.get("route") or {})
                        # pylint: disable-next=protected-access
                        self._correlated = session._commit_ids
                        if not self._correlated:
                            # Later commits would go without ids, and their
                            # replays could answer later finalizes.
                            refusal = SpekoContinuationError(
                                "commit_ids_not_echoed",
                                "Speko ASR continued session does not echo "
                                "commit ids",
                                retryable=True,
                            )
                            # An answer, not an outage: the fresh session
                            # that follows keeps its own attempt.
                            refusal.refused = True
                            raise refusal
                    await self._dispatch({"type": kind, **data})
        except GatewayError as caught:
            error = _session_error(caught)
            if isinstance(error, SpekoContinuationError) and self._refused:
                # The Router refused to continue: an answer, not an outage.
                error.refused = True
        except SpekoRouterError as caught:
            error = caught
        except Exception as caught:  # pragma: no cover - transport-specific
            error = SpekoRouterError("relay_error", str(caught), retryable=True)
        finally:
            self._failure = error
            await self._end(error)

    async def _dispatch(self, event: dict[str, Any]) -> None:
        pending = None
        final = event.get("type") == "transcript.final"
        if final:
            pending = self._answered_commit(event)
            if pending is not None and pending.abandoned:
                event = {**event, LATE_COMMIT_CONTEXT: pending.context}
        # Deliver before answering: the finalize must not complete
        # ahead of the final that answers it.
        await self.on_event(event)
        commit_id = event.get("commit_id")
        if (
            final
            and pending is None
            and self._session is not None
            and self._correlated
            and commit_id is not None
        ):
            # Its commit() may have been writing it until now: answer it, or
            # leave the answer for commit() to find, only once delivered.
            pending = self._pending_commits.pop(str(commit_id), None)
            if pending is None:
                # Remembered with whether it failed: the commit() that finds
                # it must not take a failure for an answer.
                self._early_answers[str(commit_id)] = bool(
                    event.get("commit_failed")
                )
                while len(self._early_answers) > MAX_EARLY_ANSWERS:
                    del self._early_answers[next(iter(self._early_answers))]
        if pending is not None and not pending.answered.done():
            if event.get("commit_failed") and not pending.abandoned:
                # The stream ended without answering it: no final for the
                # turn came, so it is no acknowledgement.
                pending.answered.set_exception(_unanswered())
            else:
                pending.answered.set_result(None)

    async def _end(self, error: "SpekoRouterError | None") -> None:
        self._ready = False
        pending_commits = list(self._pending_commits.values())
        self._pending_commits.clear()
        for pending in pending_commits:
            if not pending.answered.done():
                pending.answered.set_exception(
                    error
                    or SpekoRouterError(
                        "relay_error",
                        "Speko ASR session closed before final transcript",
                        retryable=True,
                    )
                )
        if not self._closing or error is not None:
            await self.on_disconnect(error)

    def _answered_commit(self, event: dict[str, Any]) -> _PendingCommit | None:
        """The commit this final answers, or None for the provider's own."""
        if self._correlated:
            commit_id = event.get("commit_id")
            if commit_id is None:
                return None
            # An id that is not pending answers nothing here.
            return self._pending_commits.pop(str(commit_id), None)
        if not self._pending_commits:
            return None
        return self._pending_commits.pop(next(iter(self._pending_commits)))

    async def _close_socket(self) -> None:
        self._ready = False
        task = self._listener_task
        self._listener_task = None
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        session, self._session = self._session, None
        if session is not None:
            # pylint: disable=protected-access
            if not self._closed_cleanly:
                self._lost_at_close = (
                    (
                        self._finalized_ms
                        if self._covered_seen
                        else max(session._ms(session._trim), self._finalized_ms)
                    ),
                    session._ms(session._appended),
                )
            # pylint: enable=protected-access
            self._undelivered_at_close = max(
                0,
                session._appended  # pylint: disable=protected-access
                - self._delivered_high,
            )
            drainer = session._drainer  # pylint: disable=protected-access
            # Closes whichever socket the session holds now, and stops its
            # replay; wait for that so no replay task outlives the client.
            await session.aclose()
            if drainer is not None:
                await asyncio.gather(drainer, return_exceptions=True)
        websocket, self._ws = self._ws, None
        if websocket is not None:
            try:
                await websocket.close()
            except Exception:
                pass

    @staticmethod
    def _decode_text_event(raw: str | bytes) -> dict[str, Any]:
        if not isinstance(raw, str):
            raise SpekoRouterError(
                "relay_error",
                "Expected a JSON text frame from Speko Router",
                retryable=True,
            )
        try:
            event = json.loads(raw)
        except json.JSONDecodeError as error:
            raise SpekoRouterError(
                "relay_error",
                "Speko Router returned invalid JSON",
                retryable=True,
            ) from error
        if not isinstance(event, dict):
            raise SpekoRouterError(
                "relay_error",
                "Speko Router event must be a JSON object",
                retryable=True,
            )
        return event
