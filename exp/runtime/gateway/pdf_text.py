"""Turn inline user PDFs into disclosed text when no route accepts PDF input."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from importlib.metadata import PackageNotFoundError, distribution
from itertools import repeat
from pathlib import Path

from pydantic import TypeAdapter

from exp.common.models.content import MessageContentPart, TextContentPart
from exp.runtime.gateway.class_throttles import fast_request
from exp.runtime.gateway.contracts import GatewayMessage, GatewayRequest
from exp.runtime.gateway.native_admission import prepare_route_requests
from exp.runtime.gateway.native_fallback_rules import eligible_ladder
from exp.runtime.gateway.native_request_policy import select_no_fallback_root
from exp.runtime.gateway.prompt_caching import without_prompt_caching
from exp.runtime.gateway.routing import GatewayRoute
from exp.runtime.gateway.tool_search.plan import plan_tool_search
from exp.runtime.gateway.web_search.plan import strip_search_carriers
from exp.runtime.models.providers.base import GatewayWireProfile
from exp.runtime.models.providers.cache_policy import multimodal_text_cache_blocks
from exp.runtime.models.providers.errors import ProviderCapabilityError, ProviderParameterError
from exp.runtime.models.providers.protocol import NativeWireClient
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

PDF_TEXT_DISCLOSURE = "messages.content.document->text"
_MAX_BYTES = 8 * 1024 * 1024
_MAX_SECONDS = 4.0
# Leave bridge workers available to ordinary requests, even for slow or corrupt files.
_SLOTS = threading.BoundedSemaphore(2)
_TEXTS = TypeAdapter(list[str])
_ResolvedWires = tuple[tuple[GatewayWireProfile, NativeWireClient], ...]


def _unavailable() -> OpenAIProtocolError:
    """Report temporary parser unavailability without exposing worker diagnostics."""
    return OpenAIProtocolError(
        status_code=503,
        error_type="api_error",
        code="pdf_extraction_unavailable",
        message="PDF text extraction is temporarily unavailable. Retry or send the text directly.",
        retry_after_seconds=2,
    )


def _unreadable() -> ProviderCapabilityError:
    """Describe the supported subset without returning any document data."""
    return ProviderCapabilityError(
        capability="pdf_input",
        detail=(
            "This route reads inline PDFs as text only. Send an unencrypted PDF with "
            "selectable text on every page (up to 8 MiB, 100 pages and 512 KiB of text "
            "in total), send the text directly, or choose a model with native PDF support."
        ),
    )


def _extract(documents: list[str], deadline: float) -> list[str]:
    """Run one bounded parser per request, with no inherited credentials or parser logs."""
    if sys.platform != "linux":
        raise ProviderCapabilityError(
            capability="pdf_input",
            detail=(
                "Local PDF text extraction requires a Linux gateway. "
                "Send the text directly or choose a model with native PDF support."
            ),
        )
    size = sum(len(data) // 4 * 3 - data.count("=", -2) for data in documents)
    if size > _MAX_BYTES:
        raise _unreadable()
    timeout = min(_MAX_SECONDS, deadline - time.monotonic())
    if timeout <= 0 or not _SLOTS.acquire(blocking=False):
        raise _unavailable()
    try:
        site = distribution("pypdf").locate_file("")
        worker = Path(__file__).with_name("pdf_text_worker.py")
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", str(worker), str(site)],
            input=b"\n".join(data.encode("ascii") for data in documents),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            env={},
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise _unreadable() from None
    except (OSError, PackageNotFoundError):
        raise _unavailable() from None
    finally:
        _SLOTS.release()
    if result.returncode == 4:
        raise _unreadable()
    if result.returncode != 0:
        raise _unavailable()
    try:
        texts = _TEXTS.validate_json(result.stdout, strict=True)
    except ValueError:
        raise _unavailable() from None
    if len(texts) != len(documents) or not all(text.strip() for text in texts):
        raise _unreadable()
    return texts


def _replace(message: GatewayMessage, texts: Iterator[str]) -> GatewayMessage:
    """Replace each user file in place, keeping the filename, role and cache boundary."""
    if message.role != "user" or not message.documents:
        return message
    parts: list[MessageContentPart] = []
    for part in message.content_parts:
        if part.kind != "document":
            parts.append(part)
            continue
        name = f" {part.name!r}" if part.name else ""
        parts.append(
            TextContentPart(
                text=f"\n[PDF{name}, extracted text only]\n{next(texts)}\n[End PDF]\n",
                cache_control=part.cache_control,
            )
        )
    ordered = tuple(parts)
    return message.model_copy(
        update={
            "content": "".join(part.text for part in ordered if part.kind == "text"),
            "content_parts": () if all(part.kind == "text" for part in ordered) else ordered,
            "provider_text_blocks": multimodal_text_cache_blocks(ordered),
        }
    )


def _needs_text(route: GatewayRoute, wires: _ResolvedWires, request: GatewayRequest) -> bool:
    """Prefer a native first dial that can take the entire request, including other media."""
    routing = None if request.gateway is None else request.gateway.routing
    if routing is not None and not routing.allow_fallbacks and route.snapshot.model_stages:
        root = tuple(
            i
            for i in range(len(route.deployments))
            if route.snapshot.stage_for_depth(i).exact_model_id == route.snapshot.exact_model_id
        )
        if not root:
            return False
        route = select_no_fallback_root(route, root)
        wires = tuple(wires[i] for i in root)
    depths = (0,) if route.resolved_route_id is not None else eligible_ladder(route, None)
    deployments = route.deployments
    native = [deployments[i].gateway.capabilities.supports_pdf_input for i in depths]
    if all(native):
        return False
    if not any(native):
        return True

    # Only mixed routes need a preview. Use the same pure preflight as admission so
    # tools, images, structured output and other hard requirements are considered
    # together. A failed preview with text too leaves the original refusal intact.
    authorization = route.snapshot.authorization
    preview = fast_request(without_prompt_caching(request, authorization), authorization)
    if preview.web_search is not None:
        preview = strip_search_carriers(preview)
    preview = plan_tool_search(preview, [profile.dialect for profile, _ in wires]).request
    try:
        prepare_route_requests(route, wires, preview, authorization.fast)
    except (ProviderCapabilityError, ProviderParameterError):
        messages = tuple(_replace(message, repeat("PDF")) for message in preview.messages)
        try:
            prepare_route_requests(
                route, wires, preview.model_copy(update={"messages": messages}), authorization.fast
            )
        except (ProviderCapabilityError, ProviderParameterError):
            return False
        return True
    return False


def expand_inline_pdfs(
    route: GatewayRoute, wires: _ResolvedWires, request: GatewayRequest, *, deadline: float
) -> GatewayRequest:
    """Supply user PDF text before prompt sizing, inspection and provider payload construction.

    Leave native-capable routes, remote files, provider handles and tool results to
    their normal capability checks. No network or extra provider call is involved.
    An unreadable document refuses the whole request before inference.
    """
    documents: list[str] = []
    for message in request.messages:
        if message.role != "user" or not message.content_parts:
            continue
        for document in message.documents:
            if document.data is None:
                return request
            documents.append(document.data)
    if not documents or not _needs_text(route, wires, request):
        return request

    texts = iter(_extract(documents, deadline))
    return request.model_copy(
        update={
            "messages": tuple(_replace(message, texts) for message in request.messages),
            "ignored_parameters": (*request.ignored_parameters, PDF_TEXT_DISCLOSURE),
        }
    )
