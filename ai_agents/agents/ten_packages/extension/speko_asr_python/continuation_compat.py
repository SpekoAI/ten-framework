"""What the vendored continuation module needs from its gateway package.

``continuation.py`` is a copy of the Speko gateway's relay continuation client,
which talks to an aiohttp WebSocket and raises the gateway's own error and
event types. This module gives it those names on top of the ``websockets``
connection this extension already uses, so the copy stays as close to its
source as possible:

- ``WSMsgType``, ``WSMessage``, ``ClientError`` and ``ClientWebSocketResponse``
  stand in for the aiohttp names it uses (it imports this module as
  ``aiohttp``).
- ``CanonicalEvent`` and ``GatewayError`` are the gateway client's types.
- ``relay_error`` turns a relay ``error`` event into a ``GatewayError``.
"""

import enum
import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from websockets.asyncio.client import ClientConnection
from websockets.exceptions import ConnectionClosed


class WSMsgType(enum.Enum):
    TEXT = "text"
    BINARY = "binary"
    CLOSE = "close"
    CLOSING = "closing"
    ERROR = "error"


@dataclass(frozen=True)
class WSMessage:
    type: WSMsgType
    data: Any
    extra: Any = None


class ClientError(Exception):
    """Never raised here: the adapter reports a dropped socket as a
    ConnectionError, which the continuation module catches as well."""


class ClientWebSocketResponse:
    """A websockets connection with the aiohttp calls the continuation
    module makes: send_bytes, send_json, close and async iteration."""

    def __init__(self, connection: ClientConnection) -> None:
        self._connection = connection

    async def send_bytes(self, data: bytes) -> None:
        try:
            await self._connection.send(data)
        except ConnectionClosed as error:
            raise ConnectionResetError("Speko ASR socket closed") from error

    async def send_json(self, value: Any) -> None:
        try:
            await self._connection.send(
                json.dumps(value, separators=(",", ":"))
            )
        except ConnectionClosed as error:
            raise ConnectionResetError("Speko ASR socket closed") from error

    async def close(self) -> None:
        await self._connection.close()

    def __aiter__(self) -> AsyncIterator[WSMessage]:
        return self._messages()

    async def _messages(self) -> AsyncIterator[WSMessage]:
        try:
            async for raw in self._connection:
                if isinstance(raw, str):
                    yield WSMessage(WSMsgType.TEXT, raw)
                else:
                    yield WSMessage(WSMsgType.BINARY, raw)
        except ConnectionClosed:
            pass
        # A clean or broken close alike ends the session's socket.
        yield WSMessage(WSMsgType.CLOSE, None)


@dataclass(frozen=True)
class CanonicalEvent:
    type: str
    data: dict[str, Any] = field(default_factory=dict)


class GatewayError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str = "",
        source: str = "",
        retryable: bool = True,
        request_id: str = "",
        status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.source = source
        self.retryable = retryable
        self.request_id = request_id
        self.status = status


def relay_error(payload: dict[str, Any]) -> GatewayError:
    """A relay ``error`` event as a GatewayError (relay_speech._error)."""
    value = payload.get("error", payload)
    value = value if isinstance(value, dict) else {}
    code = value.get("code", "")
    if not isinstance(code, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]{1,128}", code
    ):
        code = ""
    request_id = value.get("request_id", "")
    if not isinstance(request_id, str) or not re.fullmatch(
        r"[!-~]{1,256}", request_id
    ):
        request_id = ""
    error = GatewayError(
        str(value.get("message") or "Relay speech request failed"),
        code=code,
        source="relay",
        request_id=request_id,
        retryable=value.get("retryable") is True,
    )
    return error
