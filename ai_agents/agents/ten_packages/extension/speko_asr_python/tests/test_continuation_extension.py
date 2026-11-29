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
    # Non-fatal: the refusal, then the audio the refused stream never got
    # finalized, as a gap.
    assert [
        (error["code"], error["vendor_info"]["code"]) for error in errors
    ] == [
        (int(ModuleErrorCode.NON_FATAL_ERROR.value), "route_not_found"),
        (int(ModuleErrorCode.NON_FATAL_ERROR.value), "session_gap"),
    ]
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


def received_ms(fake, connection):
    record = fake.received.get(connection) or []
    totals = [entry[-1] for entry in record if entry[0] == "bytes"]
    return (totals[-1] if totals else 0) * BLOCK_MS // BLOCK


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
        # B abandons A's recovery for a fresh session: a new session is no
        # reason to spend another attempt, and its session.ready resets the
        # count.
        await wait_until(lambda: ext._reconnect_attempts == 0, 8.0)
        await ext.stop_connection()
    assert ext._permanent_error is None
    assert not [
        error
        for error in payloads(events, "error")
        if error["code"] == int(ModuleErrorCode.FATAL_ERROR.value)
    ]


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


def finalize_as(finalize_id, session_id):
    data = Data.create("asr_finalize")
    data.set_property_string("finalize_id", finalize_id)
    data.set_property_from_json(
        "metadata", json.dumps({"session_id": session_id})
    )
    return data


def gap_errors(events):
    return [
        error
        for error in payloads(events, "error")
        if (error.get("vendor_info") or {}).get("code") == "session_gap"
    ]


@pytest.mark.asyncio
async def test_a_session_change_ends_the_relay_session_and_starts_fresh():
    fake = FakeRelay(final_every=1000)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        for value, session in [(v, "A") for v in range(1, 6)] + [
            (v, "B") for v in range(6, 11)
        ]:
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), session)
            )
            await asyncio.sleep(0.005)
        await ext.on_data(ext.ten_env, finalize_as("b", "B"))
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    # Two relay sessions, the second a fresh one with B's audio only.
    assert len(fake.dials) == 2
    assert json.loads(fake.dials[1].configure)["continuation"] == {}
    assert received_ms(fake, 1) == 500
    owners = {
        word: result["metadata"].get("session_id")
        for result in payloads(events, "asr_result")
        if result["final"]
        for word in result["text"].split()
    }
    assert owners == {f"w{v}": "A" if v <= 5 else "B" for v in range(1, 11)}


@pytest.mark.asyncio
async def test_a_session_change_during_recovery_reports_one_gap_and_starts_fresh():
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
        await wait_until(lambda: ext.client.recovering)
        for value in range(16, 21):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "B")
            )
            await asyncio.sleep(0.005)
        await ext.on_data(ext.ten_env, finalize_as("b", "B"))
        await asyncio.sleep(0.5)
        await ext.stop_connection()
    # The recovery is abandoned: no dial continues A's stream.
    assert all(
        json.loads(dial.configure)["continuation"] == {} for dial in fake.dials
    )
    assert len(gap_errors(events)) == 1
    assert received_ms(fake, 1) == 500
    for result in payloads(events, "asr_result"):
        session = result["metadata"].get("session_id")
        for word in result["text"].split():
            assert (session == "A") == (int(word[1:]) <= 15), (word, session)


@pytest.mark.asyncio
async def test_one_result_id_sequence_per_ten_session():
    fake = FakeRelay(final_every=1000)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
        await asyncio.sleep(0.05)
        await ext.on_data(ext.ten_env, finalize_as("a1", "A"))
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(2), "A"))
        await asyncio.sleep(0.05)
        # A's second turn ends with the session: its final drains under A.
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(3), "B"))
        await asyncio.sleep(0.05)
        await ext.on_data(ext.ten_env, finalize_as("b", "B"))
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    results = {
        (result["text"], result["final"]): result
        for result in payloads(events, "asr_result")
    }
    first, second = results[("w1", True)], results[("w2", True)]
    assert second["metadata"]["session_id"] == "A"
    assert second["id"] == results[("w2", False)]["id"] != first["id"]
    b_ids = {
        result["id"]
        for result in payloads(events, "asr_result")
        if result["metadata"].get("session_id") == "B"
    }
    assert b_ids and not b_ids & {first["id"], second["id"]}


@pytest.mark.asyncio
async def test_untimed_finals_end_at_their_covered_ms():
    ext, events = extension("https://router.speko.dev")

    async def send_audio(audio):
        ext._count_delivered(len(audio))

    ext.client = MagicMock(
        is_ready=True,
        continuing=True,
        recovering=False,
        send_audio=AsyncMock(side_effect=send_audio),
        accepted_bytes=MagicMock(return_value=0),
        delivered_bytes=MagicMock(return_value=0),
        in_flight_bytes=MagicMock(return_value=0),
        close=AsyncMock(),
    )
    assert await ext.send_audio(frame(block(1)), "s")
    assert await ext.send_audio(frame(block(2)), "s")
    for text, covered in [("a", 100), ("b", 200)]:
        await ext._on_router_event(
            {"type": "transcript.final", "text": text, "covered_ms": covered}
        )
    assert [
        (result["start_ms"], result["duration_ms"])
        for result in payloads(events, "asr_result")
    ] == [(0, 100), (100, 100)]


@pytest.mark.asyncio
async def test_a_continuation_without_commit_ids_leaves_the_fresh_session_its_attempt():
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=1)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        first = ext.client
        # The continuation's session.ready will not promise commit ids.
        fake.commit_ids = False
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(
            lambda: ext.client is not first and len(fake.dials) >= 3, 5.0
        )
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    assert ext._permanent_error is None
    assert json.loads(fake.dials[2].configure)["continuation"] == {}


@pytest.mark.asyncio
async def test_actual_send_never_counts_a_write_in_flight(monkeypatch):
    from speko_asr_python import continuation_compat

    original = continuation_compat.ClientWebSocketResponse._send
    in_write, release = asyncio.Event(), asyncio.Event()
    calls = []

    async def send(self, data):
        calls.append(len(data))
        if len(calls) == 2:
            in_write.set()
            await release.wait()
            raise ConnectionResetError("Speko ASR socket closed")
        await original(self, data)

    monkeypatch.setattr(
        continuation_compat.ClientWebSocketResponse, "_send", send
    )
    fake = FakeRelay()
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        await ext.send_audio(frame(block(1)), "s")
        await asyncio.sleep(0.05)
        writing = asyncio.create_task(ext.send_audio(frame(block(2)), "s"))
        await in_write.wait()
        # The write hangs: its audio is in flight, not delivered.
        samples = [ext.audio_timeline.total_user_audio_duration]
        release.set()
        for _ in range(20):
            await asyncio.sleep(0.01)
            samples.append(ext.audio_timeline.total_user_audio_duration)
        await writing
        await ext.stop_connection()
    assert samples[0] == 100
    assert samples == sorted(samples)


def status_events(events):
    return [
        payload
        for _, payload in events
        if isinstance(payload, dict)
        and "current" in payload
        and "last" in payload
    ]


@pytest.mark.asyncio
async def test_a_final_waiting_during_the_write_survives_the_session_change(
    monkeypatch,
):
    from websockets.asyncio.client import ClientConnection

    original = ClientConnection.send

    async def slow_send(self, message, *args, **kwargs):
        await original(self, message, *args, **kwargs)
        if isinstance(message, bytes):
            # On the wire; its final arrives before the write returns.
            await asyncio.sleep(0.1)

    monkeypatch.setattr(ClientConnection, "send", slow_send)
    fake = FakeRelay(final_every=1)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
        await asyncio.sleep(0.2)
        # A's next frame is being written (the consumer holds the metadata
        # lock) when its final arrives; B's frame is queued behind it.
        await ext._metadata_lock.acquire()
        await ext.send_audio(session_frame(block(2), "A"), "A")
        await asyncio.sleep(0.05)
        ext._metadata_lock.release()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(3), "B"))
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    results = [
        (result["text"], result["final"], result["metadata"].get("session_id"))
        for result in payloads(events, "asr_result")
    ]
    # The result that waited on the lock (here w2's interim, ahead of its
    # final) is still reported, under A.
    assert ("w2", False, "A") in results
    assert ("w2", True, "A") in results


@pytest.mark.asyncio
async def test_after_a_refused_continuation_b_never_takes_a_result_id_of_a():
    fake = FakeRelay(
        final_every=1000,
        drop=drop_at_15,
        refuse=lambda index: (
            {"code": "route_not_found", "retryable": False}
            if index == 1
            else None
        ),
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.3,)
        await ext.start_connection()
        first = ext.client
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        # A's client is detached after the refusal; B buffers meanwhile.
        await wait_until(lambda: ext.client is not first)
        for value in range(16, 19):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "B")
            )
        await wait_until(ext.is_connected)
        while not ext.audio_frames_queue.empty():
            await ext._handle_audio_frame(
                ext.ten_env, ext.audio_frames_queue.get_nowait()
            )
        await ext.on_data(ext.ten_env, finalize_as("b", "B"))
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    ids = {"A": set(), "B": set()}
    for result in payloads(events, "asr_result"):
        ids[result["metadata"].get("session_id")].add(result["id"])
    assert ids["A"] and ids["B"]
    assert not ids["A"] & ids["B"]


@pytest.mark.asyncio
async def test_the_fresh_stream_for_b_reports_its_connection_under_b():
    fake = FakeRelay(final_every=1000)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
        seen = len(events)
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(2), "B"))
        await asyncio.sleep(0.1)
        await ext.stop_connection()
    later = [payload for _, payload in events[seen:]]
    connection = [p for p in status_events(events[seen:])] + [
        p
        for p in later
        if isinstance(p, dict) and "connect_delay" in p.get("metrics", {})
    ]
    assert connection
    assert {p["metadata"].get("session_id") for p in connection} == {"B"}


@pytest.mark.asyncio
async def test_an_abandoned_recovery_leaves_b_its_own_attempts():
    def drop(conn, event, info):
        # A drops at 15 blocks; B's first handshake fails once.
        return drop_at_15(conn, event, info) or (
            conn == 2 and event == "configure"
        )

    fake = FakeRelay(
        drop=drop,
        # A's continuation hangs until B arrives.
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
        await wait_until(
            lambda: ext.is_connected() or ext._permanent_error is not None,
            5.0,
        )
        await ext.stop_connection()
    assert ext._permanent_error is None


@pytest.mark.asyncio
async def test_a_late_untimed_final_ends_at_its_covered_ms():
    from speko_asr_python.client import LATE_COMMIT_CONTEXT

    ext, events = extension("https://router.speko.dev")

    async def send_audio(audio):
        ext._count_delivered(len(audio))

    ext.client = MagicMock(
        is_ready=True,
        continuing=True,
        recovering=False,
        send_audio=AsyncMock(side_effect=send_audio),
        in_flight_bytes=MagicMock(return_value=0),
        close=AsyncMock(),
    )
    assert await ext.send_audio(frame(block(1)), "s")
    # The commit timed out at 100 ms; its answer covers 100-200 ms.
    context = ext._result_context()
    context["start_ms"] = 100
    assert await ext.send_audio(frame(block(2)), "s")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "b",
            "covered_ms": 200,
            LATE_COMMIT_CONTEXT: context,
        }
    )
    (result,) = payloads(events, "asr_result")
    assert (result["start_ms"], result["duration_ms"]) == (100, 100)


@pytest.mark.asyncio
async def test_a_session_change_before_recovery_starts_reports_the_gap(
    monkeypatch,
):
    from speko_asr_python.continuation import ContinuingSpeechSession

    original = ContinuingSpeechSession._recover
    dropped = asyncio.Event()

    async def late_recover(self, cause):
        # The socket is closed, but recovering is not set yet.
        dropped.set()
        await asyncio.sleep(0.5)
        async for item in original(self, cause):
            yield item

    monkeypatch.setattr(ContinuingSpeechSession, "_recover", late_recover)
    fake = FakeRelay(final_every=1000, drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        await asyncio.wait_for(dropped.wait(), 5.0)
        assert not ext.client.recovering
        await ext._handle_audio_frame(
            ext.ten_env, session_frame(block(16), "B")
        )
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    assert len(gap_errors(events)) == 1


@pytest.mark.asyncio
async def test_audio_a_fast_final_covered_is_no_gap_at_the_session_change(
    monkeypatch,
):
    from websockets.asyncio.client import ClientConnection

    original = ClientConnection.send

    async def slow_send(self, message, *args, **kwargs):
        await original(self, message, *args, **kwargs)
        if isinstance(message, bytes):
            await asyncio.sleep(0.1)

    monkeypatch.setattr(ClientConnection, "send", slow_send)
    fake = FakeRelay(
        final_every=1,
        # Dropped right after the final for the second block.
        drop=lambda conn, event, info: conn == 0
        and event == "final"
        and info == 2,
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (1.0,)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
        # Sent directly: the final for it is read while the write is still
        # in flight, so it covers audio the session has not recorded yet.
        await ext.send_audio(session_frame(block(2), "A"), "A")
        await wait_until(lambda: ext.client.recovering)
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(3), "B"))
        await asyncio.sleep(0.2)
        await ext.stop_connection()
    finals = [r["text"] for r in payloads(events, "asr_result") if r["final"]]
    assert "w2" in finals
    assert gap_errors(events) == []


def ttlw_metrics(events):
    return [
        payload
        for kind, payload in events
        if kind == "metrics" and "ttlw" in payload.get("metrics", {})
    ]


@pytest.mark.asyncio
async def test_a_404_on_the_continuation_leaves_the_fresh_session_its_attempt(
    monkeypatch,
):
    from websockets.exceptions import InvalidStatus

    from speko_asr_python.client import SpekoASRClient

    original = SpekoASRClient._open_socket
    opened = []

    async def open_socket(self, key):
        opened.append(key)
        if len(opened) == 2:
            response = MagicMock(status_code=404, reason_phrase="Not Found")
            response.body = b""
            raise InvalidStatus(response)
        return await original(self, key)

    monkeypatch.setattr(SpekoASRClient, "_open_socket", open_socket)
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=1)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        first = ext.client
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(
            lambda: (ext.is_connected() and ext.client is not first)
            or ext._permanent_error is not None,
            5.0,
        )
        await ext.stop_connection()
    assert ext._permanent_error is None
    assert len(opened) == 3


@pytest.mark.asyncio
async def test_a_final_covering_audio_in_flight_is_not_repeated_after_a_drop(
    monkeypatch,
):
    from websockets.asyncio.client import ClientConnection

    original = ClientConnection.send

    async def slow_send(self, message, *args, **kwargs):
        await original(self, message, *args, **kwargs)
        if isinstance(message, bytes):
            # On the wire; its final arrives before the write returns.
            await asyncio.sleep(0.1)

    monkeypatch.setattr(ClientConnection, "send", slow_send)
    fake = FakeRelay(
        final_every=1,
        drop=lambda conn, event, info: conn == 0
        and event == "final"
        and info == 2,
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        await ext.send_audio(frame(block(1)), "s")
        await asyncio.sleep(0.2)
        await ext.send_audio(frame(block(2)), "s")
        await asyncio.sleep(0.3)
        # Nothing is left to replay; the next audio continues the stream.
        await ext.send_audio(frame(block(3)), "s")
        await wait_until(lambda: len(fake.dials) == 2 and ext.is_connected())
        await asyncio.sleep(0.5)
        await ext.stop_connection()
    # The final covered 200 ms: the continuation starts there, so nothing
    # of w2 is replayed or reported again.
    continuation = json.loads(fake.dials[1].configure)["continuation"]
    assert continuation["audio_offset_ms"] == 200
    results = [(r["text"], r["final"]) for r in payloads(events, "asr_result")]
    assert results.count(("w2", False)) == 1, results
    assert results.count(("w2", True)) == 1, results


@pytest.mark.asyncio
async def test_a_late_finalize_of_a_never_commits_bs_stream():
    fake = FakeRelay(final_every=1000)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(2), "B"))
        await asyncio.sleep(0.05)
        # A's finalize arrives after B's stream has started.
        await ext.on_data(ext.ten_env, finalize_as("a", "A"))
        await asyncio.sleep(0.1)
        early = [
            r["text"] for r in payloads(events, "asr_result") if r["final"]
        ]
        await ext.on_data(ext.ten_env, finalize_as("b", "B"))
        await asyncio.sleep(0.1)
        await ext.stop_connection()
    assert "w2" not in early
    assert [entry for entry in fake.received[1] if entry[0] == "commit"] == [
        ("commit", BLOCK)
    ]
    finals = {
        r["text"]: r["metadata"].get("session_id")
        for r in payloads(events, "asr_result")
        if r["final"]
    }
    assert finals == {"w1": "A", "w2": "B"}


@pytest.mark.asyncio
async def test_a_late_final_of_a_never_hands_its_id_to_b():
    from speko_asr_python.client import LATE_COMMIT_CONTEXT

    ext, events = extension("https://router.speko.dev")
    ext.client = MagicMock(
        is_ready=True,
        continuing=False,
        send_audio=AsyncMock(),
        close=AsyncMock(),
    )
    await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
    a_id = ext.uuid
    send = ext.ten_env.send_data.side_effect
    entered, gate = asyncio.Event(), asyncio.Event()

    async def held_send(data):
        if data.get_name() == "asr_result" and not entered.is_set():
            entered.set()
            await gate.wait()
        await send(data)

    ext.ten_env.send_data.side_effect = held_send
    context = {
        "metadata": {"session_id": "A"},
        "session_id": "A",
        "result_id": "a-late",
        "start_ms": 0,
        "end_ms": 100,
        "provider_origin_ms": 0,
    }
    late = asyncio.create_task(
        ext._on_router_event(
            {
                "type": "transcript.final",
                "text": "x",
                LATE_COMMIT_CONTEXT: context,
            }
        )
    )
    await entered.wait()
    switch = asyncio.create_task(
        ext._handle_audio_frame(ext.ten_env, session_frame(block(2), "B"))
    )
    await asyncio.sleep(0.05)
    gate.set()
    await asyncio.gather(late, switch)
    await ext._on_router_event({"type": "transcript.delta", "text": "b"})
    interim = payloads(events, "asr_result")[-1]
    assert interim["metadata"]["session_id"] == "B"
    assert interim["id"] not in {a_id, "a-late"}


@pytest.mark.asyncio
async def test_a_final_after_a_finalize_starts_where_the_answer_ended():
    ext, events = extension("https://router.speko.dev")

    async def send_audio(audio):
        ext._count_delivered(len(audio))

    async def commit(_context):
        # The answer covers only the first 100 ms of the 200 sent.
        await ext._on_router_event(
            {"type": "transcript.final", "text": "a", "covered_ms": 100}
        )

    ext.client = MagicMock(
        is_ready=True,
        continuing=True,
        recovering=False,
        send_audio=AsyncMock(side_effect=send_audio),
        commit=AsyncMock(side_effect=commit),
        in_flight_bytes=MagicMock(return_value=0),
        close=AsyncMock(),
    )
    assert await ext.send_audio(frame(block(1)), "s")
    assert await ext.send_audio(frame(block(2)), "s")
    await ext.finalize("s")
    await ext._on_router_event(
        {"type": "transcript.final", "text": "b", "covered_ms": 200}
    )
    assert [
        (r["start_ms"], r["duration_ms"])
        for r in payloads(events, "asr_result")
        if r["final"]
    ] == [(0, 100), (100, 100)]


@pytest.mark.asyncio
async def test_a_refused_continuation_reports_the_gap_even_when_b_comes_later():
    fake = FakeRelay(
        final_every=1000,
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
        first = ext.client
        for value in range(1, 16):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
            await asyncio.sleep(0.005)
        await wait_until(lambda: ext.client is not first and ext.is_connected())
        await ext._handle_audio_frame(
            ext.ten_env, session_frame(block(16), "B")
        )
        await asyncio.sleep(0.1)
        await ext.stop_connection()
    gaps = gap_errors(events)
    assert len(gaps) == 1
    assert gaps[0]["metadata"]["session_id"] == "A"


def test_a_segment_past_covered_ms_never_hides_a_gap():
    from speko_asr_python.client import SpekoASRClient

    client = SpekoASRClient(
        api_key="test-secret-key-long",
        base_url="https://router.speko.dev",
        configure={},
        ready_timeout_sec=1.0,
        finalize_timeout_sec=1.0,
        on_event=AsyncMock(),
        on_disconnect=AsyncMock(),
    )
    # covered_ms alone says how far the audio is finalized.
    client._note_final(
        {"covered_ms": 100, "segments": [{"start_ms": 0, "end_ms": 300}]}
    )
    assert client._finalized_ms == 100


@pytest.mark.asyncio
async def test_a_gap_over_queued_audio_starts_where_the_finals_ended():
    fake = FakeRelay(
        final_every=1,
        # Dropped after the final for the first block; the continuation
        # hangs, so later audio only queues.
        drop=lambda conn, event, info: conn == 0
        and event == "final"
        and info == 1,
        ready_delay=lambda index: 3.0 if index == 1 else 0.0,
    )
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "A"))
        await wait_until(lambda: ext.client.recovering)
        for value in range(2, 7):
            await ext._handle_audio_frame(
                ext.ten_env, session_frame(block(value), "A")
            )
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(7), "B"))
        await asyncio.sleep(0.1)
        await ext.stop_connection()
    (gap,) = gap_errors(events)
    assert "100-600 ms" in gap["message"], gap["message"]


@pytest.mark.asyncio
async def test_a_commit_the_router_never_answered_reports_no_ttlw():
    fake = FakeRelay()

    async def handle(request):
        ws = test_continuation.web.WebSocketResponse()
        await ws.prepare(request)
        message = await ws.receive()
        fake.dials.append(
            test_continuation.Dial(
                request.headers["Idempotency-Key"], message.data, 0
            )
        )
        await ws.send_json(
            {
                "type": "session.ready",
                "request_id": "req_0",
                "commit_ids": True,
                "continuation": True,
                "route": {"provider": "fixture", "model": "fixture-model"},
            }
        )
        async for message in ws:
            if message.type is test_continuation.aiohttp.WSMsgType.BINARY:
                continue
            if json.loads(message.data)["type"] == "input.commit":
                # Closed without answering the commit.
                await ws.send_json(
                    {"type": "session.closed", "usage": {"duration_ms": 100}}
                )
                await ws.close()
                break
        return ws

    fake.handle = handle
    async with relay(fake) as origin:
        ext, events = extension(origin)
        await ext.start_connection()
        await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "s"))
        await ext.on_data(ext.ten_env, finalize_as("a", "s"))
        await asyncio.sleep(0.1)
        await ext.stop_connection()
    assert payloads(events, "asr_finalize_end")
    assert ttlw_metrics(events) == []


@pytest.mark.asyncio
async def test_a_new_session_during_the_old_cleanup_keeps_its_attempt():
    ext, events = extension(
        "https://router.speko.dev", max_reconnect_attempts=1
    )
    ext.RECONNECT_DELAYS = (0.05,)
    ext._connection_requested = True
    # A spent its one attempt; its task is still closing a failed client.
    ext._reconnect_attempts = 1

    async def slow_close(*, drain=False):
        await asyncio.sleep(0.3)

    ext._retired_clients.append(
        MagicMock(
            close=AsyncMock(side_effect=slow_close),
            undelivered_bytes=MagicMock(return_value=0),
            lost_span_ms=MagicMock(return_value=(0, 0)),
        )
    )

    async def start_connection():
        ext.client = MagicMock(
            is_ready=True, continuing=False, close=AsyncMock()
        )

    ext.start_connection = AsyncMock(side_effect=start_connection)
    ext._result_session = "A"
    reconnect = asyncio.create_task(ext._reconnect())
    await asyncio.sleep(0.1)
    # B arrives meanwhile: its own budget.
    await ext._handle_audio_frame(ext.ten_env, session_frame(block(1), "B"))
    await reconnect
    assert ext._permanent_error is None
    assert ext.start_connection.await_count == 1


@pytest.mark.asyncio
async def test_a_frame_a_final_confirmed_counts_even_when_its_write_failed(
    monkeypatch,
):
    from speko_asr_python import continuation_compat

    original = continuation_compat.ClientWebSocketResponse._send
    writes = []

    async def send(self, data):
        writes.append(len(data))
        await original(self, data)
        if len(writes) == 3:
            # On the wire and finalized; then the socket dies mid-write.
            await asyncio.sleep(0.1)
            self._abort()
            raise ConnectionResetError("Speko ASR socket closed")

    monkeypatch.setattr(
        continuation_compat.ClientWebSocketResponse, "_send", send
    )
    fake = FakeRelay(final_every=1)
    async with relay(fake) as origin:
        ext, events = extension(origin)
        ext.RECONNECT_DELAYS = (0.05,)
        await ext.start_connection()
        for value in (1, 2, 3):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.15)
        await ext.send_audio(frame(block(4)), "s")
        await wait_until(lambda: len(fake.dials) == 2 and ext.is_connected())
        await asyncio.sleep(0.3)
        await ext.stop_connection()
    assert ext.audio_timeline.total_user_audio_duration == 400
    finals = {
        r["text"]: (r["start_ms"], r["duration_ms"])
        for r in payloads(events, "asr_result")
        if r["final"]
    }
    assert finals.get("w4") == (300, 100), finals


@pytest.mark.asyncio
async def test_a_stale_refusal_never_resets_the_budget_after_transient_failures(
    monkeypatch,
):
    from websockets.exceptions import InvalidStatus

    from speko_asr_python.client import SpekoASRClient

    original = SpekoASRClient._open_socket
    opened = []

    async def open_socket(self, key):
        opened.append(key)
        if len(opened) == 1:
            return await original(self, key)
        if len(opened) == 2:
            response = MagicMock(status_code=409, reason_phrase="Conflict")
            response.body = json.dumps(
                {
                    "error": {
                        "code": "request_already_started",
                        "retryable": False,
                    }
                }
            ).encode()
            raise InvalidStatus(response)
        raise OSError("unreachable")

    monkeypatch.setattr(SpekoASRClient, "_open_socket", open_socket)
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=4)
        ext.RECONNECT_DELAYS = (0.01,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(lambda: ext._permanent_error is not None, 20.0)
        await ext.stop_connection()
    assert ext._permanent_error.code == "retry_exhausted"
    # The first session and four attempts, however they were spent.
    assert len(opened) == 5, len(opened)


def covered_extension():
    ext, events = extension("https://router.speko.dev")

    async def send_audio(audio):
        ext._count_delivered(len(audio))

    ext.client = MagicMock(
        is_ready=True,
        continuing=True,
        recovering=False,
        send_audio=AsyncMock(side_effect=send_audio),
        commit=AsyncMock(),
        in_flight_bytes=MagicMock(return_value=0),
        close=AsyncMock(),
    )
    return ext, events


@pytest.mark.asyncio
async def test_a_final_after_a_late_covered_final_starts_where_it_ended():
    from speko_asr_python.client import LATE_COMMIT_CONTEXT

    ext, events = covered_extension()
    assert await ext.send_audio(frame(block(1)), "s")
    context = ext._result_context()
    for value in (2, 3):
        assert await ext.send_audio(frame(block(value)), "s")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "a",
            "covered_ms": 200,
            LATE_COMMIT_CONTEXT: {**context, "start_ms": 100},
        }
    )
    await ext._on_router_event(
        {"type": "transcript.final", "text": "b", "covered_ms": 300}
    )
    assert [
        (r["start_ms"], r["duration_ms"])
        for r in payloads(events, "asr_result")
        if r["final"]
    ] == [(100, 100), (200, 100)]


@pytest.mark.asyncio
async def test_an_empty_answer_covering_nothing_keeps_the_cursor():
    ext, events = covered_extension()

    async def commit(_context):
        await ext._on_router_event(
            {"type": "transcript.final", "text": "", "covered_ms": 0}
        )

    ext.client.commit.side_effect = commit
    assert await ext.send_audio(frame(block(1)), "s")
    await ext.finalize("s")
    await ext._on_router_event(
        {"type": "transcript.final", "text": "a", "covered_ms": 100}
    )
    assert [
        (r["start_ms"], r["duration_ms"])
        for r in payloads(events, "asr_result")
        if r["final"]
    ] == [(0, 100)]


@pytest.mark.asyncio
async def test_a_commit_failed_before_its_write_returned_is_no_acknowledgement():
    from speko_asr_python.client import SpekoASRClient, SpekoCommitTimeout

    client = SpekoASRClient(
        api_key="test-secret-key-long",
        base_url="https://router.speko.dev",
        configure={},
        ready_timeout_sec=1.0,
        finalize_timeout_sec=1.0,
        on_event=AsyncMock(),
        on_disconnect=AsyncMock(),
    )

    async def commit_audio():
        # The stream ends and fails the commit while it is being written.
        await client._dispatch(
            {
                "type": "transcript.final",
                "text": "",
                "commit_id": "c1",
                "commit_failed": "session_closed",
            }
        )
        return "c1"

    client._session = MagicMock(
        commit_audio=AsyncMock(side_effect=commit_audio)
    )
    client._correlated = True
    client._ready = True
    client._ws = MagicMock()
    client._audio_since_commit = True
    with pytest.raises(SpekoCommitTimeout):
        await client.commit()


@pytest.mark.asyncio
async def test_a_409_on_the_last_continuation_attempt_spends_no_extra_budget(
    monkeypatch,
):
    from websockets.exceptions import InvalidStatus

    from speko_asr_python.client import SpekoASRClient

    original = SpekoASRClient._open_socket
    opened = []

    async def open_socket(self, key):
        opened.append(key)
        if len(opened) == 1:
            return await original(self, key)
        if len(opened) == 4:
            response = MagicMock(status_code=409, reason_phrase="Conflict")
            response.body = json.dumps(
                {
                    "error": {
                        "code": "request_already_started",
                        "retryable": False,
                    }
                }
            ).encode()
            raise InvalidStatus(response)
        raise OSError("unreachable")

    monkeypatch.setattr(SpekoASRClient, "_open_socket", open_socket)
    fake = FakeRelay(drop=drop_at_15)
    async with relay(fake) as origin:
        ext, events = extension(origin, max_reconnect_attempts=3)
        ext.RECONNECT_DELAYS = (0.01,)
        await ext.start_connection()
        for value in range(1, 16):
            await ext.send_audio(frame(block(value)), "s")
            await asyncio.sleep(0.005)
        await wait_until(lambda: ext._permanent_error is not None, 20.0)
        await ext.stop_connection()
    assert ext._permanent_error.code == "retry_exhausted"
    assert len(opened) == 4, len(opened)


@pytest.mark.asyncio
async def test_a_late_answer_after_a_standalone_final_keeps_its_interims_id():
    from speko_asr_python.client import LATE_COMMIT_CONTEXT, SpekoCommitTimeout

    ext, events = extension("https://router.speko.dev")
    contexts = []

    async def commit(context):
        contexts.append(context)
        # The provider finalizes on its own during the finalize, then starts
        # the next words; the commit's answer comes after the timeout.
        await ext._on_router_event({"type": "transcript.final", "text": "a"})
        await ext._on_router_event({"type": "transcript.delta", "text": "b"})
        raise SpekoCommitTimeout("request_timeout", "late", retryable=True)

    ext.client = MagicMock(
        is_ready=True,
        continuing=False,
        send_audio=AsyncMock(),
        commit=AsyncMock(side_effect=commit),
        close=AsyncMock(),
    )
    assert await ext.send_audio(frame(block(1)), "s")
    await ext.finalize("s")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "b",
            LATE_COMMIT_CONTEXT: contexts[0],
        }
    )
    results = {
        (r["text"], r["final"]): r["id"] for r in payloads(events, "asr_result")
    }
    assert results[("b", True)] == results[("b", False)]
    assert results[("b", True)] != results[("a", True)]


@pytest.mark.asyncio
async def test_an_empty_late_answer_with_covered_ms_moves_the_cursor():
    from speko_asr_python.client import LATE_COMMIT_CONTEXT

    ext, events = covered_extension()
    assert await ext.send_audio(frame(block(1)), "s")
    context = ext._result_context()
    for value in (2, 3):
        assert await ext.send_audio(frame(block(value)), "s")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "",
            "covered_ms": 200,
            LATE_COMMIT_CONTEXT: {**context, "start_ms": 100},
        }
    )
    await ext._on_router_event(
        {"type": "transcript.final", "text": "b", "covered_ms": 300}
    )
    assert [
        (r["start_ms"], r["duration_ms"])
        for r in payloads(events, "asr_result")
        if r["final"]
    ] == [(200, 100)]


async def standalone_then_late(ext, events):
    """A finalize during which the provider finalizes the first 100 ms on
    its own; the commit's answer, untimed, comes after the timeout."""
    from speko_asr_python.client import LATE_COMMIT_CONTEXT, SpekoCommitTimeout

    contexts = []

    async def commit(context):
        contexts.append(context)
        await ext._on_router_event(
            {"type": "transcript.final", "text": "a", "covered_ms": 100}
        )
        await ext._on_router_event({"type": "transcript.delta", "text": "b"})
        raise SpekoCommitTimeout("request_timeout", "late", retryable=True)

    ext.client.commit.side_effect = commit
    assert await ext.send_audio(frame(block(1)), "s")
    assert await ext.send_audio(frame(block(2)), "s")
    await ext.finalize("s")
    await ext._on_router_event(
        {
            "type": "transcript.final",
            "text": "b",
            LATE_COMMIT_CONTEXT: contexts[0],
        }
    )


@pytest.mark.asyncio
async def test_the_turn_after_a_late_answer_takes_a_new_id():
    ext, events = covered_extension()
    await standalone_then_late(ext, events)
    await ext._on_router_event({"type": "transcript.delta", "text": "c"})
    ids = {
        (r["text"], r["final"]): r["id"] for r in payloads(events, "asr_result")
    }
    assert ids[("b", True)] == ids[("b", False)]
    assert ids[("c", False)] not in {ids[("a", True)], ids[("b", True)]}


@pytest.mark.asyncio
async def test_a_late_untimed_answer_starts_after_the_standalone_final():
    ext, events = covered_extension()
    await standalone_then_late(ext, events)
    finals = {
        r["text"]: (r["start_ms"], r["duration_ms"])
        for r in payloads(events, "asr_result")
        if r["final"]
    }
    assert finals == {"a": (0, 100), "b": (100, 100)}


def bare_client():
    from speko_asr_python.client import SpekoASRClient

    return SpekoASRClient(
        api_key="test-secret-key-long",
        base_url="https://router.speko.dev",
        configure={},
        ready_timeout_sec=1.0,
        finalize_timeout_sec=1.0,
        on_event=AsyncMock(),
        on_disconnect=AsyncMock(),
    )


def fake_session(trim_ms, appended_ms):
    # 16 kHz mono PCM16: 32 bytes a millisecond.
    return MagicMock(
        _trim=trim_ms * 32,
        _appended=appended_ms * 32,
        _delivered=100 * 32,
        _drainer=None,
        _ms=lambda position: position // 32,
        _position=lambda ms: ms * 32,
        aclose=AsyncMock(),
    )


def test_a_segment_end_alone_never_counts_audio_as_sent():
    client = bare_client()
    delivered = []
    client.on_delivered = delivered.append
    client._delivered_high = 100 * 32
    # A segment ends at 120 ms; only covered_ms acknowledges audio.
    client._session = fake_session(120, 200)
    client._note_final({"segments": [{"start_ms": 0, "end_ms": 120}]})
    client._deliver_finalized()
    assert delivered == []


@pytest.mark.asyncio
async def test_the_first_covered_ms_decides_the_lost_span():
    client = bare_client()
    client._session = fake_session(180, 200)
    client._note_final({"segments": [{"start_ms": 0, "end_ms": 180}]})
    client._note_final({"covered_ms": 100})
    await client._close_socket()
    assert client.lost_span_ms() == (100, 200)
