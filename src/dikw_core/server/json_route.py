"""Bound JSON request bytes before FastAPI buffers and decodes the body."""

from fastapi import HTTPException
from fastapi.routing import APIRoute
from starlette.types import Message, Receive, Scope, Send

MAX_JSON_BYTES = 2 * 1024 * 1024


class JsonRoute(APIRoute):
    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if self.body_field is None:
            await super().handle(scope, receive, send)
            return

        received = 0

        async def bounded_receive() -> Message:
            nonlocal received
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > MAX_JSON_BYTES:
                    raise HTTPException(413, "JSON request body exceeds the byte limit")
            return message

        await super().handle(scope, bounded_receive, send)
