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
