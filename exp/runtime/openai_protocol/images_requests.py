"""Decode the OpenAI Images generation body into the canonical images surface.

Lives beside :mod:`exp.runtime.openai_protocol.requests` (which owns the
line-budgeted chat, Responses, and embeddings decoders) and reuses its
validation helpers, so every public surface decodes through one manifest,
one official-SDK shape check, and one closed wire model.
"""

from __future__ import annotations

from typing import Literal

from openai.types.image_generate_params import ImageGenerateParamsNonStreaming
from pydantic import Field, TypeAdapter, ValidationError

from exp.common.core.artifacts import ContractModel, JsonObject
from exp.runtime.gateway.images_contracts import ImagesRequest
from exp.runtime.openai_protocol.manifest import IMAGES_MANIFEST, validate_manifest
from exp.runtime.openai_protocol.official_schema import validate_official, validate_wire
from exp.runtime.openai_protocol.validation_errors import validation_protocol_error
from exp.runtime.openai_protocol.wire_models import _WireModel


class _ImagesRequest(_WireModel):
    """Closed gateway image-generation request profile (OpenAI Images API).

    Attributes:
        model: Public model alias supplied by the caller, 1 to 256 characters.
        prompt: Text describing the image to generate. Minimum length 1, maximum length 32000.
        n: Number of requested images. At least 1, at most 10.
        size: Dimensions requested for the generated image.
        quality: Requested rendering quality.
        background: Background transparency setting.
        output_format: Image encoding requested for delivery.
        output_compression: Compression setting for the output encoder. At least 0, at most 100.
        moderation: Requested content moderation level.
        response_format: Representation of generated images in the response.
        style: Requested rendering style.
        user: End-user identifier supplied by the caller. Maximum length 1024.
        safety_identifier: Opaque caller identifier for provider safety attribution. Maximum length
            128.
    """

    model: str = Field(min_length=1, max_length=256)
    prompt: str = Field(min_length=1, max_length=32_000)
    n: int | None = Field(default=None, ge=1, le=10)
    size: (
        Literal[
            "auto",
            "256x256",
            "512x512",
            "1024x1024",
            "1536x1024",
            "1024x1536",
            "1792x1024",
            "1024x1792",
        ]
        | None
    ) = None
    quality: Literal["standard", "hd", "low", "medium", "high", "auto"] | None = None
    background: Literal["transparent", "opaque", "auto"] | None = None
    output_format: Literal["png", "jpeg", "webp"] | None = None
    output_compression: int | None = Field(default=None, ge=0, le=100)
    moderation: Literal["low", "auto"] | None = None
    response_format: Literal["url", "b64_json"] | None = None
    style: Literal["vivid", "natural"] | None = None
    user: str | None = Field(default=None, max_length=1024)
    safety_identifier: str | None = Field(default=None, max_length=128)


_IMAGES_OFFICIAL: TypeAdapter[object] = TypeAdapter[object](ImageGenerateParamsNonStreaming)


class DecodedImagesRequest(ContractModel):
    """Public alias plus its canonical image-generation request.

    Attributes:
        alias: Public name used to select the configured model. Minimum length 1, maximum length
            256.
        request: Normalized image prompt and generation settings.
    """

    alias: str = Field(min_length=1, max_length=256)
    request: ImagesRequest


def decode_images(payload: JsonObject) -> DecodedImagesRequest:
    """Decode one Images generation body into the canonical images surface.

    The surface is buffered and never streamed, so ``stream`` / ``partial_images``
    are refused by the manifest rather than silently answered whole.

    Args:
        payload: Parsed JSON request body.

    Returns:
        Public alias and canonical image-generation request.

    Raises:
        OpenAIProtocolError: The body is invalid, unknown, or unsupported.
    """
    validate_manifest(payload, IMAGES_MANIFEST)
    validate_official(_IMAGES_OFFICIAL, payload)
    request = validate_wire(_ImagesRequest, payload)
    try:
        canonical = ImagesRequest(
            prompt=request.prompt,
            n=1 if request.n is None else request.n,
            size=request.size,
            quality=request.quality,
            background=request.background,
            output_format=request.output_format,
            output_compression=request.output_compression,
            moderation=request.moderation,
            response_format=request.response_format,
            style=request.style,
            user=request.user,
            safety_identifier=request.safety_identifier,
        )
    except ValidationError as exc:
        raise validation_protocol_error(exc) from exc
    return DecodedImagesRequest(alias=request.model, request=canonical)
