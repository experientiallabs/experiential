"""Authenticated, loopback-only OpenAI chat and request-linked feedback for CLaaS."""

import asyncio
import hashlib
import hmac
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Protocol, cast

import httpx
from aiohttp import web
from pydantic import ValidationError

from exp.common.traces.feedback import FeedbackInput, header_value
from exp.optimize.model.rl.config import RunConfig
from exp.optimize.model.rl.live.capture import Completion
from exp.optimize.model.rl.live.records import ChatRequest, Experience
from exp.optimize.model.rl.live.replay import (
    BufferFull,
    FeedbackUnavailable,
    ReplayStore,
    RetryConflict,
    UnknownRequest,
)


class Endpoint(Protocol):
    """Boundary between the HTTP contract and the inference engine."""

    async def complete(self, body: ChatRequest, origin: int) -> Completion:
        """Run a single OpenAI chat request against the current serving adapter."""
        ...

    def render_teacher(self, capture: Experience, feedback: FeedbackInput) -> list[int]:
        """Tokenize the teacher-only view for the given captured request."""
        ...

    async def close(self) -> None:
        """Close engine transports when service supervision stops."""
        ...


_OWNER = web.RequestKey("owner", str)

_ALLOWED_CHAT = frozenset(
    (
        "model",
        "messages",
        "tools",
        "tool_choice",
        "temperature",
        "top_p",
        "stream",
        "stream_options",
        "max_tokens",
        "max_completion_tokens",
        "parallel_tool_calls",
        "stop",
        "n",
        "user",
        "logprobs",
        "top_logprobs",
        "frequency_penalty",
        "presence_penalty",
        "store",
        "chat_template_kwargs",
    )
)


def chat_body(raw: bytes, config: RunConfig) -> ChatRequest:
    """Validate chat fields and enforce the training sampling distribution."""
    data = json.loads(raw)
    if (
        not isinstance(data, dict)
        or config.live is None
        or data.get("model") != config.live.model_alias
    ):
        raise ValueError("Unknown model")
    if unknown := data.keys() - _ALLOWED_CHAT:
        raise ValueError("Unsupported chat field: " + ", ".join(sorted(unknown)))
    messages = data.get("messages")
    if not isinstance(messages, list) or not messages:
        raise ValueError("Expected a nonempty messages array")
    for message in messages:
        if not isinstance(message, dict) or message.get("role") not in (
            "system",
            "developer",
            "user",
            "tool",
            "assistant",
        ):
            raise ValueError("Unknown message role")
        content = message.get("content")
        if isinstance(content, list):
            if any(
                not isinstance(part, dict)
                or part.get("type") != "text"
                or not isinstance(part.get("text"), str)
                for part in content
            ):
                raise ValueError("Only text message parts and function calls are supported")
        elif content is not None and not isinstance(content, str):
            raise ValueError("Invalid message content")
    if "tools" in data and (
        not isinstance(data["tools"], list)
        or any(
            not isinstance(tool, dict) or tool.get("type") != "function" for tool in data["tools"]
        )
    ):
        raise ValueError("Only function tools are supported")
    for key, expected in (
        ("temperature", config.algorithm.temperature),
        ("top_p", 1),
        ("n", 1),
        ("frequency_penalty", 0),
        ("presence_penalty", 0),
    ):
        if data.get(key, expected) != expected:
            raise ValueError(f"{key} must equal {expected} for this recipe")
    template = {"enable_thinking": config.enable_thinking}
    if "chat_template_kwargs" in data and data["chat_template_kwargs"] != template:
        raise ValueError("The request must use the configured chat template")
    data["chat_template_kwargs"] = template
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise ValueError("Use one completion token limit")
    limit = data.pop("max_completion_tokens", data.get("max_tokens", config.max_output_tokens))
    if type(limit) is not int or not 0 < limit <= config.max_output_tokens:
        raise ValueError("Completion token limit exceeds this model's configured maximum")
    data["max_tokens"] = limit
    data.pop("store", None)
    return cast(ChatRequest, data)


def load_keys(path: Path) -> tuple[bytes, ...]:
    """Read one unique bearer key per line and retain only fixed-size digests in the service."""
    keys = [key.strip() for key in path.read_bytes().splitlines() if key.strip()]
    if not keys or any(
        len(key) < 16 or any(byte < 33 or byte > 126 for byte in key) for key in keys
    ):
        raise ValueError(
            "The mounted auth file must contain visible ASCII keys of at least 16 bytes"
        )
    return tuple(hashlib.sha256(key).digest() for key in dict.fromkeys(keys))


def single_header(request: web.Request, name: str, *, required: bool = True) -> str | None:
    """Read a single bounded header, rejecting duplicates and malformed identifiers."""
    values = request.headers.getall(name, [])
    if not required and not values:
        return None
    if len(values) != 1:
        raise ValueError(f"Expected one {name} header")
    return header_value(values[0])


def error(status: int, message: str) -> web.Response:
    """Return the OpenAI-compatible error envelope without logging request content."""
    return web.json_response(
        {"error": {"message": message, "type": "invalid_request_error"}}, status=status
    )


def application(
    config: RunConfig,
    store: ReplayStore,
    endpoint: Endpoint,
    versions: Callable[[], tuple[int, int]],
    keys: tuple[bytes, ...],
    ready: asyncio.Event,
) -> web.Application:
    """Construct a portable inference and feedback service over an injectable inference endpoint."""
    if config.live is None:
        raise ValueError("A live recipe configuration is required")
    alias = config.live.model_alias

    @web.middleware
    async def authenticate(
        request: web.Request, handler: Callable[[web.Request], Awaitable[web.StreamResponse]]
    ) -> web.StreamResponse:
        """Bind the request to a bearer key before reading user data."""
        auth = request.headers.getall("Authorization", [])
        if len(auth) != 1 or not auth[0].startswith("Bearer "):
            return error(401, "A valid bearer key is required")
        candidate = hashlib.sha256(auth[0][7:].encode()).digest()
        if not any([hmac.compare_digest(candidate, key) for key in keys]):
            return error(401, "A valid bearer key is required")
        request[_OWNER] = candidate.hex()
        try:
            return await handler(request)
        except UnknownRequest:
            return error(404, "Unknown request")
        except (FeedbackUnavailable, RetryConflict) as exc:
            return error(409, str(exc))
        except BufferFull:
            return error(429, "The feedback buffer is full")
        except (ValueError, ValidationError, UnicodeError) as exc:
            # Validation errors may include submitted input; return bounded generic details.
            return error(
                400,
                "Invalid request body or headers"
                if isinstance(exc, ValidationError)
                else str(exc)[:240],
            )
        except httpx.HTTPError:
            return error(502, "The inference backend is unavailable")

    app = web.Application(middlewares=[authenticate], client_max_size=2 * 1024 * 1024)

    async def models(request: web.Request) -> web.Response:
        """Advertise the installed model and the last engine-acknowledged optimizer step."""
        step, version = versions()
        return web.json_response(
            {"object": "list", "data": [{"id": alias, "object": "model", "owned_by": "local"}]},
            headers={"x-policy-step": str(step), "x-engine-version": str(version)},
        )

    async def chat(request: web.Request) -> web.Response:
        """Link the request ID to its behavior trace before acknowledging the client."""
        body = chat_body(await request.read(), config)
        owner = request[_OWNER]
        step, version = versions()
        request_id = await asyncio.to_thread(store.begin, owner)
        result = await endpoint.complete(body, step - version)
        headers = {"content-type": result.content_type, "x-request-id": request_id}
        if result.capture is not None:
            await asyncio.to_thread(store.finish, owner, request_id, result.capture)
            headers.update(
                {
                    "x-policy-step": str(result.capture.policy_step),
                    "x-engine-version": str(result.capture.engine_version),
                }
            )
        return web.Response(body=result.body, status=result.status, headers=headers)

    async def feedback(request: web.Request) -> web.Response:
        """Commit delayed feedback in the same caller scope and wake a waiting optimizer batch."""
        request_id = single_header(request, "request-id")
        assert request_id is not None
        key = single_header(request, "Idempotency-Key", required=False)
        body = FeedbackInput.model_validate_json(await request.read())
        receipt, created = await asyncio.to_thread(
            store.feedback, request[_OWNER], request_id, body, key, endpoint.render_teacher
        )
        ready.set()
        return web.json_response(receipt.model_dump(mode="json"), status=201 if created else 200)

    async def close(app: web.Application) -> None:
        """Close keepalive connections during a graceful shutdown."""
        await endpoint.close()

    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", chat)
    app.router.add_post("/v1/feedback", feedback)
    app.on_cleanup.append(close)
    return app
