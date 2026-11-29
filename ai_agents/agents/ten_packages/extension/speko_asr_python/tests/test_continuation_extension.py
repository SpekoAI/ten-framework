"""The extension continues a dropped Router stream end to end: real
SpekoASRClient, real TEN reporting, and the fake relay of test_continuation."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from ten_ai_base.message import ModuleErrorCode
from ten_runtime import Data

from speko_asr_python.config import SpekoASRConfig
from speko_asr_python.extension import SpekoASRExtension
import test_continuation
from test_continuation import BLOCK, BLOCK_MS, FakeRelay, block, relay

VALUES = list(range(1, 41))  # 4 s, 40 distinct words


def extension(origin, **params):
    ext = SpekoASRExtension("speko")
    ext.config = SpekoASRConfig(
        api_key="test-secret-key-long", base_url=origin, **params
    )
    ext.ten_env = MagicMock()
    events = []

    async def send(data):
        raw, _ = data.get_property_to_json("")
        events.append((data.get_name(), json.loads(raw)))

    ext.ten_env.send_data = AsyncMock(side_effect=send)
    return ext, events


def frame(audio):
    item = MagicMock()
    item.get_buf.return_value = audio
    item.lock_buf.return_value = audio
    item.get_property_to_json.return_value = (
        json.dumps({"session_id": "s"}),
        None,
    )
    return item


def finalize_data(finalize_id):
    data = Data.create("asr_finalize")
    data.set_property_string("finalize_id", finalize_id)
    data.set_property_from_json("metadata", json.dumps({"session_id": "s"}))
    return data


def payloads(events, name):
    return [payload for kind, payload in events if kind == name]


async def stream(ext, values):
    for value in values:
        assert await ext.send_audio(frame(block(value)), "s")
        await asyncio.sleep(0.005)
    await ext.on_data(ext.ten_env, finalize_data("end"))


def final_words(events):
    return [
        word
        for result in payloads(events, "asr_result")
        if result["final"]
        for word in result["text"].split()
    ]


@pytest.mark.asyncio
async def test_a_dropped_stream_continues_without_losing_or_repeating_words():
    fake = FakeRelay(
        drop=lambda conn, event, info: conn == 0
        and event == "bytes"
        and info == 15 * BLOCK
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await stream(ext, VALUES)
        await ext.stop_connection()
    first, second = (json.loads(dial.configure) for dial in fake.dials[:2])
    assert first["continuation"] == {}
    # Continues the first session from where its audio was finalized.
    assert second["continuation"]["of"] == "req_0"
    assert second["continuation"]["audio_offset_ms"] == 12 * BLOCK_MS
    assert final_words(events) == [f"w{value}" for value in VALUES]
    # Each word sits at its own block's place on TEN's audio timeline.
    starts = [
        (word["word"], word["start_ms"])
        for result in payloads(events, "asr_result")
        if result["final"]
        for word in result["words"]
    ]
    assert starts == [
        (f"w{value}", index * BLOCK_MS) for index, value in enumerate(VALUES)
    ]
    # The stream never stopped for TEN: no error, no disconnect.
    assert not payloads(events, "error")
    assert [
        status["current"]
        for status in payloads(events, "connection_status_changed")
    ] == ["connecting", "connected"]
    assert len(payloads(events, "asr_finalize_end")) == 1


@pytest.mark.asyncio
async def test_an_unsure_seam_is_one_non_fatal_error_and_the_stream_goes_on():
    # Untimed finals, no covered_ms, and every word the same: the overlap
    # cannot be matched, so the seam is reported instead of guessed.
    fake = FakeRelay(
        covered=False,
        timed=False,
        drop=lambda conn, event, info: conn == 0
        and event == "bytes"
        and info == 23 * BLOCK,
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await stream(ext, [7] * 40)
        await ext.stop_connection()
    errors = payloads(events, "error")
    assert errors and all(
        error["code"] == int(ModuleErrorCode.NON_FATAL_ERROR.value)
        and error["vendor_info"]["code"] == "session_gap"
        for error in errors
    )
    assert ext._permanent_error is None
    assert len(payloads(events, "asr_finalize_end")) == 1


@pytest.mark.asyncio
async def test_continuation_off_starts_a_plain_session_as_before():
    fake = FakeRelay(
        drop=lambda conn, event, info: conn == 0
        and event == "bytes"
        and info == 15 * BLOCK
    )
    async with relay(fake) as origin:
        ext, events = extension(origin, continuation=False)
        await ext.start_connection()
        for value in VALUES[:16]:
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        for _ in range(100):
            if len(fake.dials) >= 2:
                break
            await asyncio.sleep(0.05)
        await ext.stop_connection()
    assert all(
        "continuation" not in json.loads(dial.configure) for dial in fake.dials
    )
    # The drop is reported and recovered the old way: a new session.
    assert len(fake.dials) == 2
    assert "disconnected" in [
        status["current"]
        for status in payloads(events, "connection_status_changed")
    ]


async def wait_until(predicate, seconds=10.0):
    for _ in range(int(seconds / 0.02)):
        if predicate():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("condition not reached")


def drop_at_15(conn, event, info):
    return conn == 0 and event == "bytes" and info == 15 * BLOCK


@pytest.mark.asyncio
@pytest.mark.parametrize("continuing", [True, False])
async def test_the_clock_restart_check_is_for_plain_sessions_only(continuing):
    ext, events = extension("https://router.speko.dev")

    async def send_audio(audio):
        if continuing:
            # The continuing session's socket got it: the hook counts it.
            ext._count_delivered(len(audio))

    ext.client = MagicMock(
        is_ready=True,
        continuing=continuing,
        send_audio=AsyncMock(side_effect=send_audio),
        accepted_bytes=MagicMock(return_value=0),
        delivered_bytes=MagicMock(return_value=0),
        commit=AsyncMock(),
        close=AsyncMock(),
    )
    assert await ext.send_audio(frame(bytes(32000)), "s")
    await ext.finalize("s")
    # A replayed segment from before the commit (200-300 ms). On a plain
    # session it means the provider clock restarted at the commit (1000 ms);
    # a continuing session's times are on one stream timeline.
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "w",
            "segments": [{"text": "w", "start_ms": 200, "end_ms": 300}],
        }
    )
    (result,) = payloads(events, "asr_result")
    assert result["words"][0]["start_ms"] == (200 if continuing else 1000)


@pytest.mark.asyncio
async def test_redials_share_the_reconnect_ceiling_and_backoff():
    dial_times = []

    def refuse(index):
        dial_times.append(asyncio.get_running_loop().time())
        if index == 0:
            return None
        return {"code": "provider_unavailable", "retryable": True}

    fake = FakeRelay(drop=drop_at_15, refuse=refuse)
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=2)
        ext.RECONNECT_DELAYS = (0.1, 0.3)
        await ext.start_connection()
        for value in VALUES[:20]:
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(lambda: ext._permanent_error is not None)
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    # The first session, then exactly the ceiling's two redials.
    assert len(fake.dials) == 3
    # The backoff schedule, not a fixed retry delay: 0.3 s before the second.
    assert dial_times[2] - dial_times[1] >= 0.3
    # ... and only that: the session's own retry delay does not add to it.
    assert dial_times[2] - dial_times[1] < 0.3 + 0.2
    fatal = [
        error
        for error in payloads(events, "error")
        if error["code"] == int(ModuleErrorCode.FATAL_ERROR.value)
    ]
    assert [error["vendor_info"]["code"] for error in fatal] == [
        "retry_exhausted"
    ]


class AbortingResponse(test_continuation._WebSocketResponse):
    """Drops the TCP connection without a close frame."""

    async def close(self):
        self._connection.transport.abort()


@pytest.mark.asyncio
async def test_an_abnormal_drop_that_recovers_is_one_non_fatal_error(
    monkeypatch,
):
    monkeypatch.setattr(
        test_continuation.web, "WebSocketResponse", AbortingResponse
    )
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await stream(ext, VALUES)
        await ext.stop_connection()
    assert final_words(events) == [f"w{value}" for value in VALUES]
    errors = payloads(events, "error")
    assert [
        (error["code"], error["vendor_info"]["code"]) for error in errors
    ] == [(int(ModuleErrorCode.NON_FATAL_ERROR.value), "socket_closed")]
    assert "disconnected" not in [
        status["current"]
        for status in payloads(events, "connection_status_changed")
    ]


@pytest.mark.asyncio
async def test_a_refused_continuation_leaves_the_fresh_session_to_decide():
    fake = FakeRelay(
        drop=drop_at_15,
        refuse=lambda index: (
            {"code": "route_not_found", "retryable": False}
            if index == 1
            else None
        ),
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in VALUES[:20]:
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(lambda: len(fake.dials) >= 3 and ext.is_connected())
        await ext.stop_connection()
    assert ext._permanent_error is None
    errors = payloads(events, "error")
    assert [error["code"] for error in errors] == [
        int(ModuleErrorCode.NON_FATAL_ERROR.value)
    ]
    assert errors[0]["vendor_info"]["code"] == "route_not_found"
    # A fresh session, not another continuation.
    assert json.loads(fake.dials[2].configure)["continuation"] == {}


@pytest.mark.asyncio
async def test_router_fields_are_sanitized_before_logging():
    ext, events = extension("https://router.speko.dev")
    ext.client = MagicMock(is_ready=True)
    await ext._on_router_event(
        {"type": "session.reconnecting", "cause": "bad\nSECRET-MARK"}
    )
    await ext._on_router_event(
        {
            "type": "session.continued",
            "request_id": "req SECRET-MARK",
            "route": {"provider": "p\nSECRET-MARK", "model": "m"},
            "replayed_ms": 0,
        }
    )
    logged = [
        str(call.args[0])
        for method in (
            ext.ten_env.log_info,
            ext.ten_env.log_warn,
            ext.ten_env.log_error,
        )
        for call in method.call_args_list
    ]
    assert logged and not any("SECRET-MARK" in line for line in logged)
    (error,) = payloads(events, "error")
    assert "SECRET-MARK" not in json.dumps(error)
    assert error["vendor_info"]["code"] == "invalid"


@pytest.mark.asyncio
async def test_a_final_handled_during_the_send_finds_its_audio_on_the_timeline():
    ext, events = extension("https://router.speko.dev")

    async def send_audio(audio):
        # The socket gets it (the delivery hook counts it), and the reader
        # handles the final for this very audio before the send returns.
        ext._count_delivered(len(audio))
        await ext._on_router_event(
            {
                "type": "transcript.final",
                "text": "w",
                "segments": [{"text": "w", "start_ms": 0, "end_ms": 100}],
            }
        )

    ext.client = MagicMock(
        is_ready=True,
        continuing=True,
        send_audio=AsyncMock(side_effect=send_audio),
        accepted_bytes=MagicMock(return_value=0),
        delivered_bytes=MagicMock(return_value=0),
    )
    assert await ext.send_audio(frame(block(1)), "s")
    (result,) = payloads(events, "asr_result")
    assert result["words"][0]["duration_ms"] == 100


@pytest.mark.asyncio
async def test_an_account_refusal_met_by_a_continuation_is_fatal():
    fake = FakeRelay(
        drop=drop_at_15,
        refuse=lambda index: (
            {"code": "authentication_failed", "retryable": False}
            if index == 1
            else None
        ),
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in VALUES[:20]:
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(lambda: ext._permanent_error is not None)
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    assert ext._permanent_error.code == "authentication_failed"
    assert [
        (error["code"], error["vendor_info"]["code"])
        for error in payloads(events, "error")
    ] == [(int(ModuleErrorCode.FATAL_ERROR.value), "authentication_failed")]
    # No fresh session after the account was refused.
    assert len(fake.dials) == 2


@pytest.mark.asyncio
async def test_a_raw_route_never_reaches_error_events_or_logs():
    ext, events = extension("https://router.speko.dev")
    ext.client = MagicMock(is_ready=True)
    ext.ten_env.log_info.reset_mock()
    for kind in ("session.ready", "session.continued"):
        await ext._on_router_event(
            {
                "type": kind,
                "request_id": "req_1",
                "route": {
                    "provider": "p\nSECRET-MARK",
                    "model": "m",
                    "SECRET-MARK key": "x",
                },
                "replayed_ms": 0,
            }
        )
        await ext._on_router_event(
            {"type": "session.gap", "from_ms": 0, "to_ms": 100}
        )
    logged = [
        str(call.args[0])
        for method in (
            ext.ten_env.log_info,
            ext.ten_env.log_warn,
            ext.ten_env.log_error,
        )
        for call in method.call_args_list
    ]
    assert payloads(events, "error")
    assert "SECRET-MARK" not in json.dumps(events)
    assert not any("SECRET-MARK" in line for line in logged)
    assert ext._route == {"provider": "redacted", "model": "m"}


@pytest.mark.asyncio
async def test_stop_wins_over_an_in_flight_send_and_starts_no_dial():
    fake = FakeRelay(
        drop=lambda conn, event, info: conn == 0
        and event == "bytes"
        and info == 5 * BLOCK
    )
    async with relay(fake) as origin:
        ext, _ = extension(origin)
        ext.RECONNECT_DELAYS = (0.2,)
        await ext.start_connection()
        # The fifth block drops the socket: the session backs off 0.2 s
        # before it redials.
        for value in range(1, 6):
            assert await ext.send_audio(frame(block(value)), "s")
        # A send in flight holds the I/O lock while stop begins.
        await ext._io_lock.acquire()
        stopping = asyncio.create_task(ext.on_stop(ext.ten_env))
        await asyncio.sleep(1.0)
        ext._io_lock.release()
        await asyncio.wait_for(stopping, 5)
    assert len(fake.dials) == 1


@pytest.mark.asyncio
async def test_authentication_failed_in_an_active_session_is_fatal_and_final(
    monkeypatch,
):
    from speko_asr_python import continuation_compat

    slow_close = continuation_compat.ClientWebSocketResponse.close

    async def close(self):
        # The session closes its socket before the reader reports the
        # failure: frames sent meanwhile meet a closed session.
        await asyncio.sleep(0.2)
        await slow_close(self)

    monkeypatch.setattr(
        continuation_compat.ClientWebSocketResponse, "close", close
    )
    fake = FakeRelay()
    original = fake.handle

    async def handle(request):
        if fake.connections:
            return await original(request)
        ws = test_continuation.web.WebSocketResponse()
        await ws.prepare(request)
        message = await ws.receive()
        fake.dials.append(
            test_continuation.Dial(
                request.headers["Idempotency-Key"], message.data, 0
            )
        )
        fake.connections += 1
        await ws.send_json(
            {
                "type": "session.ready",
                "request_id": "req_0",
                "commit_ids": True,
                "continuation": True,
                "route": {"provider": "fixture", "model": "fixture-model"},
            }
        )
        await ws.receive()
        await ws.send_json(
            {
                "type": "error",
                "error": {"code": "authentication_failed", "retryable": False},
            }
        )
        await ws.close()
        return ws

    fake.handle = handle
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        # Frames keep coming while the failure lands.
        for value in VALUES[:30]:
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.002)
        await asyncio.sleep(0.5)
        await ext.stop_connection()
    assert ext._permanent_error is not None
    assert ext._permanent_error.code == "authentication_failed"
    assert [
        (error["code"], error["vendor_info"]["code"])
        for error in payloads(events, "error")
    ] == [(int(ModuleErrorCode.FATAL_ERROR.value), "authentication_failed")]
    assert len(fake.dials) == 1


@pytest.mark.asyncio
async def test_a_failed_send_on_a_plain_session_adds_nothing_to_the_timeline():
    ext, _ = extension("https://router.speko.dev")
    ext.client = MagicMock(
        is_ready=True,
        continuing=False,
        send_audio=AsyncMock(side_effect=OSError("closed")),
        close=AsyncMock(),
    )
    assert not await ext.send_audio(frame(block(1)), "s")
    # Nothing was sent (actual_send); the frame is dropped audio instead.
    assert ext.audio_timeline.total_user_audio_duration == 0
    assert ext.audio_timeline.total_dropped_audio_duration == 100
    assert ext._sent_audio_bytes == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "token",
    [
        # Built here, so no key-shaped literal sits in the source.
        "sk_" + "live_" + "Fixture" * 4,
        "ghp_16c7e42f292c6912e7710c838347ae178b4a",
        "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig",
    ],
)
async def test_a_token_shaped_route_value_is_never_logged(token):
    ext, events = extension("https://router.speko.dev")
    ext.client = MagicMock(is_ready=True)
    await ext._on_router_event(
        {
            "type": "session.continued",
            "request_id": "req_1",
            "route": {"provider": "deepgram", "model": token},
            "replayed_ms": 0,
        }
    )
    await ext._on_router_event(
        {"type": "session.gap", "from_ms": 0, "to_ms": 100}
    )
    logged = [
        str(call.args[0])
        for method in (
            ext.ten_env.log_info,
            ext.ten_env.log_warn,
            ext.ten_env.log_error,
        )
        for call in method.call_args_list
    ]
    assert token not in json.dumps(events)
    assert not any(token in line for line in logged)
    assert ext._route["provider"] == "deepgram"
    assert ext._route["model"] == "redacted"


@pytest.mark.asyncio
async def test_a_fast_final_on_a_plain_session_keeps_its_duration():
    ext, events = extension("https://router.speko.dev")

    async def send_audio(_audio):
        await ext._on_router_event(
            {
                "type": "transcript.final",
                "text": "w",
                "segments": [{"text": "w", "start_ms": 0, "end_ms": 100}],
            }
        )

    ext.client = MagicMock(
        is_ready=True,
        continuing=False,
        send_audio=AsyncMock(side_effect=send_audio),
    )
    assert await ext.send_audio(frame(block(1)), "s")
    (result,) = payloads(events, "asr_result")
    assert result["words"][0]["duration_ms"] == 100


@pytest.mark.asyncio
async def test_a_frame_the_continuation_refuses_is_not_counted_as_sent():
    from speko_asr_python.client import SpekoContinuationError

    ext, _ = extension("https://router.speko.dev")
    refusals = [None, None, SpekoContinuationError("relay_error", "full")]

    async def send_audio(audio):
        refusal = refusals.pop(0)
        if refusal is not None:
            raise refusal
        # The session's socket got it: the delivery hook counts it.
        ext._count_delivered(len(audio))

    ext.client = MagicMock(
        is_ready=True,
        continuing=True,
        send_audio=AsyncMock(side_effect=send_audio),
        accepted_bytes=MagicMock(return_value=0),
        delivered_bytes=MagicMock(return_value=0),
        close=AsyncMock(),
    )
    results = [await ext.send_audio(frame(block(1)), "s") for _ in range(3)]
    assert results == [True, True, False]
    # actual_send counts the 200 ms accepted; the refused 100 ms is dropped.
    assert ext.audio_timeline.total_user_audio_duration == 200
    assert ext.audio_timeline.total_dropped_audio_duration == 100
    assert ext._sent_audio_bytes == 2 * BLOCK


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key, value",
    [
        ("model", "sk_speko_agent_fixture"),
        ("attempt_id", "sk_speko_agent_fixture"),
    ],
)
async def test_a_key_shaped_route_value_is_redacted(key, value):
    ext, events = extension("https://router.speko.dev")
    ext.client = MagicMock(is_ready=True)
    route = {"provider": "deepgram", "model": "nova-3", key: value}
    await ext._on_router_event(
        {
            "type": "session.continued",
            "request_id": "req_1",
            "route": route,
            "replayed_ms": 0,
        }
    )
    await ext._on_router_event(
        {"type": "session.gap", "from_ms": 0, "to_ms": 100}
    )
    logged = [
        str(call.args[0])
        for method in (
            ext.ten_env.log_info,
            ext.ten_env.log_warn,
            ext.ten_env.log_error,
        )
        for call in method.call_args_list
    ]
    assert value not in json.dumps(events)
    assert not any(value in line for line in logged)
    assert ext._route[key] == "redacted"


def session_frame(audio, session_id):
    item = frame(audio)
    item.get_property_to_json.return_value = (
        json.dumps({"session_id": session_id}),
        None,
    )
    return item


@pytest.mark.asyncio
async def test_a_new_session_during_recovery_never_gets_the_old_audio():
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.3,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        # The stream is recovering; the caller has moved on to session B.
        for value in range(16, 31):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "B")
            )
            await asyncio.sleep(0.005)
        await asyncio.sleep(1.5)
        await ext.stop_connection()
    for result in payloads(events, "asr_result"):
        session = result["metadata"].get("session_id")
        for word in result["text"].split():
            if int(word[1:]) <= 15:
                assert session == "A", (word, session)


def received_ms(fake, connection):
    record = fake.received.get(connection) or []
    totals = [entry[-1] for entry in record if entry[0] == "bytes"]
    return (totals[-1] if totals else 0) * BLOCK_MS // BLOCK


@pytest.mark.asyncio
async def test_a_new_session_after_the_replay_but_before_its_finals_stays_apart():
    # No final until the stream closes: the replayed A audio is still being
    # finalized when B's frames arrive, though the replay itself is out.
    fake = FakeRelay(final_every=1000, drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        await wait_until(
            lambda: len(fake.dials) == 2
            and ext.client is not None
            and not ext.client.recovering
        )
        for value in range(16, 21):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "B")
            )
            await asyncio.sleep(0.005)
        # B's turn ends while connected: its final carries whatever the
        # stream still had to finalize. (Frames requeued on a new
        # session.ready go through the consumer first, as TEN's would.)
        await wait_until(ext.is_connected)
        while not ext.audio_frames_queue.empty():
            await ext._handle_audio_frame(
                ext.ten_env, ext.audio_frames_queue.get_nowait()
            )
        await ext.on_data(ext.ten_env, finalize_data("b"))
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    assert any(result["final"] for result in payloads(events, "asr_result"))
    for result in payloads(events, "asr_result"):
        session = result["metadata"].get("session_id")
        for word in result["text"].split():
            if int(word[1:]) <= 15:
                assert session == "A", (word, session)


@pytest.mark.asyncio
async def test_audio_a_refused_continuation_never_delivered_is_not_sent():
    fake = FakeRelay(
        drop=drop_at_15,
        refuse=lambda index: (
            {"code": "route_not_found", "retryable": False}
            if index == 1
            else None
        ),
    )
    async with relay(fake) as origin:
        ext, _ = extension(origin)
        ext.RECONNECT_DELAYS = (0.3,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        # The outage: these go to the replay log, then the continuation is
        # refused and they never reach a provider.
        for value in range(16, 21):
            await ext.send_audio(frame(block(value)), "s")
        await wait_until(lambda: len(fake.dials) >= 3 and ext.is_connected())
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    delivered = received_ms(fake, 0) + received_ms(fake, 2)
    assert ext.audio_timeline.total_user_audio_duration == delivered


@pytest.mark.asyncio
async def test_a_session_change_mid_replay_keeps_audio_the_first_socket_got():
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, _ = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        await wait_until(lambda: len(fake.dials) == 2)
        # Mid replay: B's frame joins the same stream, after A's audio.
        await ext._handle_audio_frame(
            ext.ten_env, session_frame(block(16), "B")
        )
        await wait_until(lambda: not ext.client.recovering)
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    # Each 100 ms counted once, however often the replay re-sent it.
    assert ext.audio_timeline.total_user_audio_duration == 1600
    assert ext.audio_timeline.total_dropped_audio_duration == 0


@pytest.mark.asyncio
async def test_a_word_after_a_failed_send_starts_after_the_lost_audio():
    ext, events = extension("https://router.speko.dev")
    failing = MagicMock(
        is_ready=True,
        continuing=False,
        send_audio=AsyncMock(side_effect=[None, OSError("closed")]),
        close=AsyncMock(),
    )
    ext.client = failing
    assert await ext.send_audio(frame(block(1)), "s")
    assert not await ext.send_audio(frame(block(2)), "s")
    # The reconnect, as start_connection sets it up.
    ext.client = MagicMock(
        is_ready=True, continuing=False, send_audio=AsyncMock()
    )
    ext._provider_origin_ms = ext._vendor_audio_duration()
    assert await ext.send_audio(frame(block(3)), "s")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "w3",
            "segments": [{"text": "w3", "start_ms": 0, "end_ms": 100}],
        }
    )
    (result,) = payloads(events, "asr_result")
    word = result["words"][0]
    assert (word["start_ms"], word["duration_ms"]) == (200, 100)


@pytest.mark.asyncio
async def test_a_session_change_during_a_redial_is_no_failure_under_a_ceiling():
    fake = FakeRelay(
        drop=drop_at_15,
        # The continuation's handshake hangs until B arrives.
        ready_delay=lambda index: 3.0 if index == 1 else 0.0,
    )
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=1)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        await wait_until(lambda: ext._reconnect_attempts == 1)
        await ext._handle_audio_frame(
            ext.ten_env, session_frame(block(16), "B")
        )
        # The continuation completes; a new session is no reason to spend
        # another attempt, and the continued stream resets the count.
        await wait_until(lambda: ext._reconnect_attempts == 0, 8.0)
        await ext.stop_connection()
    assert ext._permanent_error is None
    assert not [
        error
        for error in payloads(events, "error")
        if error["code"] == int(ModuleErrorCode.FATAL_ERROR.value)
    ]


@pytest.mark.asyncio
async def test_one_final_over_two_sessions_reports_each_part_under_its_own():
    # No drop at all: the provider finalizes A's and B's words together.
    fake = FakeRelay(final_every=1000)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        for value, session in [(1, "A"), (2, "A"), (3, "B"), (4, "B")]:
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), session)
            )
        await ext.on_data(ext.ten_env, finalize_data("b"))
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    owners = {
        word: result["metadata"].get("session_id")
        for result in payloads(events, "asr_result")
        if result["final"]
        for word in result["text"].split()
    }
    assert owners == {"w1": "A", "w2": "A", "w3": "B", "w4": "B"}


@pytest.mark.asyncio
async def test_actual_send_counts_delivered_audio_only_and_never_goes_back():
    fake = FakeRelay(
        drop=drop_at_15,
        # The continuation answers late: audio queues meanwhile.
        ready_delay=lambda index: 0.6 if index == 1 else 0.0,
    )
    async with relay(fake) as origin:
        ext, _ = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        for value in range(16, 21):
            await ext.send_audio(frame(block(value)), "s")
        samples = []
        for _ in range(60):
            samples.append(ext.audio_timeline.total_user_audio_duration)
            await asyncio.sleep(0.02)
        queued_view = samples[5]
        await ext.stop_connection()
    # While the five frames queue, only what the first socket got counts.
    assert queued_view == received_ms(fake, 0)
    # It only ever grows, and ends at the audio delivered once.
    assert samples == sorted(samples)
    assert samples[-1] == 2000


@pytest.mark.asyncio
async def test_a_stale_backoff_spends_no_attempt():
    from speko_asr_python.continuation import DialCancelled

    ext, _ = extension("https://router.speko.dev")
    ext.RECONNECT_DELAYS = (0.2,)
    backoff = asyncio.create_task(ext._before_redial())
    await asyncio.sleep(0.05)
    # The stream it belonged to is replaced meanwhile.
    ext._detach_client()
    ext._reconnect_attempts = 0
    with pytest.raises(DialCancelled):
        await backoff
    assert ext._reconnect_attempts == 0


@pytest.mark.asyncio
async def test_stop_during_a_write_keeps_the_frame_the_socket_got(monkeypatch):
    from speko_asr_python import continuation_compat

    original = continuation_compat.ClientWebSocketResponse.send_bytes
    in_write, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def send_bytes(self, data):
        await original(self, data)
        calls.append(len(data))
        if len(calls) == 3:
            # Delivered, but the session has not recorded it yet.
            in_write.set()
            await release.wait()

    monkeypatch.setattr(
        continuation_compat.ClientWebSocketResponse, "send_bytes", send_bytes
    )
    fake = FakeRelay()
    async with relay(fake) as origin:
        ext, _ = extension(origin)
        await ext.start_connection()
        await ext.send_audio(frame(block(1)), "s")
        await ext.send_audio(frame(block(2)), "s")
        writing = asyncio.create_task(ext.send_audio(frame(block(3)), "s"))
        await in_write.wait()
        stopping = asyncio.create_task(ext.stop_connection())
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.gather(writing, stopping)
    assert received_ms(fake, 0) == 300
    assert ext.audio_timeline.total_user_audio_duration == 300
    assert ext.audio_timeline.total_dropped_audio_duration == 0


def two_session_extension(continuing):
    """An extension that has sent 100 ms for session A, then 100 ms for B."""
    ext, events = extension("https://router.speko.dev")
    accepted = [0, BLOCK]

    async def send_audio(audio):
        if continuing:
            ext._count_delivered(len(audio))

    ext.client = MagicMock(
        is_ready=True,
        continuing=continuing,
        send_audio=AsyncMock(side_effect=send_audio),
        accepted_bytes=MagicMock(side_effect=lambda: accepted.pop(0)),
        delivered_bytes=MagicMock(return_value=2 * BLOCK),
        close=AsyncMock(),
    )
    return ext, events


async def send_as(ext, session):
    ext.session_id = session
    ext.metadata = {"session_id": session}
    assert await ext.send_audio(frame(block(1)), session)


@pytest.mark.asyncio
async def test_an_untimed_final_goes_by_its_covered_ms_not_the_socket():
    ext, events = two_session_extension(continuing=True)
    await send_as(ext, "A")
    await send_as(ext, "B")
    # The socket is already in B's audio; this final covers A's 100 ms only.
    await ext._on_router_event(
        {"type": "transcript.final", "text": "a", "covered_ms": 100}
    )
    (result,) = payloads(events, "asr_result")
    assert result["metadata"]["session_id"] == "A"


def seg(text, start, end):
    return {"text": text, "start_ms": start, "end_ms": end}


@pytest.mark.asyncio
async def test_a_split_final_keeps_ids_and_ttlw_with_their_sessions():
    ext, events = two_session_extension(continuing=False)
    await send_as(ext, "A")
    await send_as(ext, "B")
    await ext._on_router_event({"type": "transcript.delta", "text": "b"})
    b_interim = payloads(events, "asr_result")[0]
    assert b_interim["metadata"]["session_id"] == "B"
    ext.last_finalize_time = asyncio.get_running_loop().time()
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "a b",
            "segments": [seg("a", 0, 100), seg("b", 100, 200)],
        }
    )
    a_final, b_final = payloads(events, "asr_result")[1:]
    assert a_final["metadata"]["session_id"] == "A"
    assert b_final["metadata"]["session_id"] == "B"
    # B's final continues B's interim; A's part never takes B's id.
    assert b_final["id"] == b_interim["id"]
    assert a_final["id"] != b_interim["id"]
    ttlw = [
        payload
        for kind, payload in events
        if kind == "metrics" and "ttlw" in payload.get("metrics", {})
    ]
    assert [payload["metadata"]["session_id"] for payload in ttlw] == ["B"]


@pytest.mark.asyncio
async def test_a_split_final_keeps_untimed_words_and_places_straddlers():
    ext, events = two_session_extension(continuing=False)
    await send_as(ext, "A")
    await send_as(ext, "B")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "a hmm b c",
            # "hmm" has no segment; "b c" starts in A but lies mostly in B.
            "segments": [seg("a", 0, 60), seg("b c", 90, 200)],
        }
    )
    results = payloads(events, "asr_result")
    assert [
        (result["metadata"]["session_id"], result["text"]) for result in results
    ] == [("A", "a hmm"), ("B", "b c")]


@pytest.mark.asyncio
async def test_a_refused_continuation_leaves_the_fresh_session_its_attempt():
    fake = FakeRelay(
        drop=drop_at_15,
        refuse=lambda index: (
            {"code": "route_not_found", "retryable": False}
            if index == 1
            else None
        ),
    )
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=1)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        first = ext.client
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(
            lambda: ext.is_connected() and ext.client is not first, 5.0
        )
        await ext.stop_connection()
    assert ext._permanent_error is None
    assert json.loads(fake.dials[2].configure)["continuation"] == {}


@pytest.mark.asyncio
async def test_on_stop_counts_the_frame_a_socket_got_during_stop(monkeypatch):
    from speko_asr_python import continuation_compat

    original = continuation_compat.ClientWebSocketResponse.send_bytes
    in_write, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def send_bytes(self, data):
        calls.append(len(data))
        if len(calls) == 3:
            in_write.set()
            await release.wait()
        await original(self, data)

    monkeypatch.setattr(
        continuation_compat.ClientWebSocketResponse, "send_bytes", send_bytes
    )
    fake = FakeRelay()
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext.send_audio(frame(block(1)), "s")
        await ext.send_audio(frame(block(2)), "s")
        writing = asyncio.create_task(ext.send_audio(frame(block(3)), "s"))
        await in_write.wait()
        stopping = asyncio.create_task(ext.on_stop(ext.ten_env))
        await asyncio.sleep(0.05)
        release.set()
        await asyncio.gather(writing, stopping)
    assert received_ms(fake, 0) == 300
    assert ext.audio_timeline.total_user_audio_duration == 300
    sent = [
        payload["metrics"]["actual_send"]
        for kind, payload in events
        if kind == "metrics" and "actual_send" in payload.get("metrics", {})
    ]
    assert sent and sent[-1] == 300


@pytest.mark.asyncio
async def test_a_final_before_the_write_returns_keeps_its_duration(monkeypatch):
    from websockets.asyncio.client import ClientConnection

    original = ClientConnection.send

    async def slow_send(self, message, *args, **kwargs):
        await original(self, message, *args, **kwargs)
        if isinstance(message, bytes):
            # On the wire already; the write returns late.
            await asyncio.sleep(0.1)

    monkeypatch.setattr(ClientConnection, "send", slow_send)
    fake = FakeRelay(final_every=1)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext.send_audio(frame(block(1)), "s")
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    finals = [r for r in payloads(events, "asr_result") if r["final"]]
    assert finals and finals[0]["words"][0]["duration_ms"] == 100
