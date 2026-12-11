"""Minimal client for the Ollama HTTP API (standard library only)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    """Ollama could not be reached or refused the request."""


@dataclass(frozen=True)
class ModelInfo:
    name: str
    parameter_size: str
    size_bytes: int
    is_cloud: bool
    is_embedding: bool


@dataclass(frozen=True)
class Chunk:
    """One piece of a streamed reply: ``kind`` is ``content``, ``thinking`` or ``tool_calls``
    (then ``calls`` holds them, in the Ollama format)."""

    kind: str
    text: str
    calls: tuple[dict[str, Any], ...] = ()


@dataclass
class ChatStats:
    eval_count: int = 0
    eval_seconds: float = 0.0
    prompt_eval_count: int = 0
    total_seconds: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return self.eval_count / self.eval_seconds if self.eval_seconds else 0.0


class OllamaClient:
    def __init__(self, host: str = DEFAULT_HOST, timeout: float = 600.0) -> None:
        self.host = host.rstrip("/")
        self.timeout = timeout
        self._capabilities: dict[str, frozenset[str]] = {}

    def _request(self, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.host + path,
            data=data,
            headers={"Content-Type": "application/json"},
            method="GET" if data is None else "POST",
        )
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")
            raise OllamaError(f"Ollama {path}: HTTP {error.code} {detail}") from error
        except urllib.error.URLError as error:
            raise OllamaError(f"Ollama is not reachable at {self.host}: {error.reason}") from error

    def models(self) -> list[ModelInfo]:
        with self._request("/api/tags") as response:
            body = json.load(response)
        result = []
        for model in body.get("models", []):
            name = str(model["name"])
            details = model.get("details") or {}
            families = details.get("families") or [details.get("family", "")]
            result.append(
                ModelInfo(
                    name=name,
                    parameter_size=str(details.get("parameter_size", "")),
                    size_bytes=int(model.get("size", 0)),
                    is_cloud=name.endswith(":cloud") or "-cloud" in name,
                    is_embedding="embed" in name
                    or any("bert" in str(family) for family in families),
                )
            )
        return sorted(result, key=lambda m: m.name)

    def capabilities(self, model: str) -> frozenset[str]:
        if model not in self._capabilities:
            with self._request("/api/show", {"model": model}) as response:
                body = json.load(response)
            self._capabilities[model] = frozenset(body.get("capabilities") or [])
        return self._capabilities[model]

    def chat_stream(
        self,
        model: str,
        messages: list[dict[str, Any]],
        options: dict[str, Any],
        think: bool | None,
        stats: ChatStats,
        should_stop: Callable[[], bool],
        keep_alive: str = "15m",
        tools: list[dict[str, Any]] | None = None,
    ) -> Iterator[Chunk]:
        """Stream one reply. ``think`` is sent only when not None (models without the
        capability refuse the field)."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": True,
            "options": options,
            "keep_alive": keep_alive,
        }
        if think is not None:
            payload["think"] = think
        if tools:
            payload["tools"] = tools
        with self._request("/api/chat", payload) as response:
            for raw in response:
                if should_stop():
                    return
                line = raw.strip()
                if not line:
                    continue
                event = json.loads(line)
                if "error" in event:
                    raise OllamaError(str(event["error"]))
                message = event.get("message") or {}
                if message.get("thinking"):
                    yield Chunk("thinking", str(message["thinking"]))
                if message.get("content"):
                    yield Chunk("content", str(message["content"]))
                if message.get("tool_calls"):
                    yield Chunk("tool_calls", "", tuple(message["tool_calls"]))
                if event.get("done"):  # accumulated: one turn may take several calls
                    stats.eval_count += int(event.get("eval_count", 0))
                    stats.eval_seconds += int(event.get("eval_duration", 0)) / 1e9
                    stats.prompt_eval_count += int(event.get("prompt_eval_count", 0))
                    stats.total_seconds += int(event.get("total_duration", 0)) / 1e9
                    return
