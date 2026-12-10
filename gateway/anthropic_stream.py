"""Reconstruct a Cloud trajectory Message while retaining the original Anthropic SSE."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Iterator
from typing import Any


def _events(text: str) -> Iterator[dict[str, Any] | None]:
    """Yield dispatched SSE data objects, or None for an unreadable frame."""
    data: list[str] = []
    name = ""
    for line in io.StringIO(text.removeprefix("\ufeff"), newline=None):
        line = line.removesuffix("\n")
        if line:
            key, _, value = line.partition(":")
            if key == "data":
                data.append(value.removeprefix(" "))
            elif key == "event":
                name = value.removeprefix(" ")
            continue
        if data:
            try:
                event = json.loads("\n".join(data))
            except (ValueError, RecursionError):
                event = None
            if not isinstance(event, dict) or (name and name != event.get("type")):
                event = None
            yield event
        name = ""
        data.clear()
    if data or name:
        yield None  # No blank line dispatched this frame.


# Only deltas with a known Message representation can be folded into a block.
_STRING_DELTAS = {
    "text_delta": ("text", "text"),
    "thinking_delta": ("thinking", "thinking"),
    "signature_delta": ("thinking", "signature"),
}


class _Block:
    def __init__(self, initial: dict[str, Any]):
        self.value = initial
        self.parts: dict[str, list[str]] = {}
        self.closed = False

    def append(self, delta: dict[str, Any]) -> None:
        kind = delta["type"]
        if kind == "citations_delta" and isinstance(delta.get("citation"), dict):
            if delta.keys() != {"type", "citation"}:
                raise ValueError("unknown citation delta fields")
            citations = self.value.get("citations")
            if citations is None:
                citations = self.value["citations"] = []
            if not isinstance(citations, list) or self.value["type"] != "text":
                raise ValueError("invalid citation block")
            citations.append(delta["citation"])
            return
        if kind == "input_json_delta" and self.value["type"] in ("tool_use", "server_tool_use"):
            field = "partial_json"
        else:
            block_type, field = _STRING_DELTAS[kind]
            if self.value["type"] != block_type:
                raise ValueError("delta type does not match block")
        value = delta[field]
        if delta.keys() != {"type", field} or not isinstance(value, str):
            raise ValueError("invalid delta value")
        self.parts.setdefault(field, []).append(value)

    def finish(self) -> None:
        for field, parts in self.parts.items():
            if field == "partial_json":
                arguments = json.loads("".join(parts))
                if not isinstance(arguments, dict) or self.value.get("input") not in ({}, None):
                    raise ValueError("invalid streamed tool input")
                self.value["input"] = arguments
            else:
                self.value[field] = self.value.get(field, "") + "".join(parts)
        self.closed = True
        self.parts.clear()


class _Message:
    def __init__(self) -> None:
        self.value: dict[str, Any] | None = None
        self.blocks: dict[int, _Block] = {}

    def apply(self, event: dict[str, Any]) -> None:
        kind = event["type"]
        if kind == "message_start":
            message = event["message"]
            if self.value is not None or not isinstance(message, dict) or (
                message.get("type") != "message" or message.get("role") != "assistant"
                or not isinstance(message.get("content"), list)
            ):
                raise ValueError("invalid message_start")
            self.value = message
            return
        if self.value is None:
            raise ValueError("missing message_start")
        if kind == "message_delta":
            delta = event["delta"]
            if not isinstance(delta, dict) or "content" in delta or event.keys() - {"type", "delta", "usage"}:
                raise ValueError("invalid message_delta")
            self.value.update(delta)
            if "usage" in event:
                usage = self.value.setdefault("usage", {})
                if not isinstance(usage, dict) or not isinstance(event["usage"], dict):
                    raise ValueError("invalid usage")
                usage.update(event["usage"])
            return
        index = event["index"]
        if type(index) is not int or index < len(self.value["content"]):
            raise ValueError("invalid block index")
        if kind == "content_block_start":
            block = event["content_block"]
            if index in self.blocks or not isinstance(block, dict) or not isinstance(block.get("type"), str):
                raise ValueError("invalid block start")
            self.blocks[index] = _Block(block)
        elif self.blocks[index].closed:
            raise ValueError("block is already closed")
        elif kind == "content_block_stop":
            self.blocks[index].finish()
        elif kind == "content_block_delta" and isinstance(event.get("delta"), dict):
            self.blocks[index].append(event["delta"])
        else:
            raise ValueError("unknown block event")

    def finish(self) -> dict[str, Any] | None:
        if self.value is None:
            return None
        content = self.value["content"]
        for index, block in sorted(self.blocks.items()):
            if not block.closed or index != len(content):
                return None
            content.append(block.value)
        return self.value


def finalize_anthropic_stream(raw: bytes) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return a native Message or error if available, plus a reversible SSE capture."""
    capture: dict[str, Any] = {"stream_complete": False, "message_complete": False}
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        capture.update(raw_sse=base64.b64encode(raw).decode("ascii"), raw_sse_encoding="base64")
        return None, capture
    capture.update(raw_sse=text, raw_sse_encoding="utf-8")
    message = _Message()
    valid = True
    stopped = False
    error = None
    for event in _events(text):
        if event is None:
            valid = False
        elif event.get("type") == "ping":
            continue
        elif event.get("type") == "error":
            error = event
        elif event.get("type") == "message_stop":
            valid = valid and not stopped
            stopped = True
        elif stopped:
            valid = False
        elif valid:
            try:
                message.apply(event)
            except (KeyError, TypeError, ValueError, RecursionError):
                valid = False
    if error is not None:
        return error, capture
    capture["stream_complete"] = stopped
    result = message.finish() if valid and stopped else None
    capture["message_complete"] = result is not None
    return result, capture
