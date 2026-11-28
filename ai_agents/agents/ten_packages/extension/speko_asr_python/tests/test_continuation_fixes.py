"""Regressions for the continuation review: socket close, commit/final
ordering, Router fields kept out of logs."""

import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from speko_asr_python.client import SpekoASRClient
from speko_asr_python.continuation_compat import (
    ClientWebSocketResponse,
    relay_error,
)


class HangingConnection:
    """A websockets connection whose closing handshake never completes."""

    def __init__(self):
        self.transport = MagicMock()
        self.close_started = asyncio.Event()

    async def close(self):
        self.close_started.set()
        await asyncio.Event().wait()


@pytest.mark.asyncio
async def test_close_aborts_the_transport_inside_the_session_s_one_second():
    connection = HangingConnection()
    adapter = ClientWebSocketResponse(connection)
    loop = asyncio.get_running_loop()
    started = loop.time()
    # The continuation module gives close() 1 s; it must not be cancelled
    # there with the socket still open.
    await asyncio.wait_for(adapter.close(), 1.0)
    assert loop.time() - started < 0.9
    connection.transport.abort.assert_called_once()


@pytest.mark.asyncio
async def test_a_cancelled_close_still_aborts_the_transport():
    connection = HangingConnection()
    adapter = ClientWebSocketResponse(connection)
    task = asyncio.create_task(adapter.close())
    await connection.close_started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    connection.transport.abort.assert_called_once()


def test_relay_errors_never_carry_the_router_message():
    error = relay_error(
        {"error": {"code": "provider_unavailable", "message": "SECRET-MARK"}}
    )
    assert "SECRET-MARK" not in str(error)
    assert error.code == "provider_unavailable"
    assert relay_error({"error": {"code": "bad code\n"}}).code == ""


class WritingSession:
    """A continuing session whose answer to a commit arrives (through the
    reader) while commit_audio is still writing it."""

    def __init__(self, client, final, commit_id, *, return_first):
        self.client = client
        self.final = final
        self.commit_id = commit_id
        self.return_first = return_first
        self.reader = None

    async def commit_audio(self):
        self.reader = asyncio.create_task(self.client._dispatch(self.final))
        await asyncio.sleep(0)
        if not self.return_first:
            await self.reader
        return self.commit_id

    async def aclose(self):
        return None

    _drainer = None


def continuing_client(order, release, *, correlated, timeout=1.0):
    async def on_event(event):
        if event.get("type") == "transcript.final":
            await release.wait()
            order.append("final handled")

    client = SpekoASRClient(
        api_key="key",
        base_url="https://router.speko.dev",
        configure={},
        ready_timeout_sec=1,
        finalize_timeout_sec=timeout,
        on_event=on_event,
        on_disconnect=AsyncMock(),
        continuation=True,
    )
    client._ws = MagicMock()
    client._ready = True
    client._correlated = correlated
    client._audio_since_commit = True
    return client


@pytest.mark.asyncio
@pytest.mark.parametrize("return_first", [True, False])
async def test_a_commit_with_an_id_completes_only_after_its_final_is_handled(
    return_first,
):
    order, release = [], asyncio.Event()
    client = continuing_client(order, release, correlated=True)
    final = {"type": "transcript.final", "text": "hi", "commit_id": "speko-c1"}
    session = WritingSession(
        client, final, "speko-c1", return_first=return_first
    )
    client._session = session
    if not return_first:
        release.set()

    async def commit():
        await client.commit()
        order.append("commit done")

    task = asyncio.create_task(commit())
    for _ in range(10):
        await asyncio.sleep(0)
    if return_first:
        assert not task.done()
        release.set()
    await asyncio.wait_for(task, 1)
    assert order == ["final handled", "commit done"]
    assert not client._pending_commits and not client._early_answers


@pytest.mark.asyncio
async def test_a_commit_without_ids_takes_the_final_that_arrives_while_writing():
    order, release = [], asyncio.Event()
    release.set()
    client = continuing_client(order, release, correlated=False, timeout=0.3)
    final = {"type": "transcript.final", "text": "hi"}
    client._session = WritingSession(client, final, None, return_first=False)
    # No timeout: the final delivered during the write answers the commit.
    await asyncio.wait_for(client.commit(), 1)
    assert order == ["final handled"]
    assert not client._pending_commits
