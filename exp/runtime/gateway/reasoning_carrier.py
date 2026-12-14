"""Authenticated, provider-scoped reasoning carriers bound to exact gateway authority.

One AEAD scheme serves every provider that round-trips gateway-sealed reasoning
(Fireworks, Hunyuan): a ``ReasoningCarrierScheme`` supplies the public prefix and
two DISTINCT domain separators per provider, so a carrier is isolated to the
provider whose credential sealed it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import secrets
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from pydantic import Field, ValidationError

from exp.common.core.artifacts import (
    ContractModel,
    JsonValue,
    Sha256,
    canonical_json_bytes,
    sha256_json,
)
from exp.common.models import ToolCall
from exp.common.models.gateway_catalog import ExactModelDeployment
from exp.runtime.gateway.contracts import (
    AuthorizationSnapshot,
    GatewayMessage,
    OpaqueReasoningContentBlock,
    SealedReasoningContentBlock,
)

if TYPE_CHECKING:
    # Annotation only. Importing the provider package at runtime loads the provider
    # registry, which imports the OpenAI request decoder, which imports this module.
    from exp.runtime.models.providers.base import GatewayWireProfile

MAXIMUM_REASONING_CONTENT_BYTES = 8 * 1024 * 1024
"""Maximum decrypted provider reasoning retained for one tool continuation."""

_MAXIMUM_CLAIMS_BYTES = MAXIMUM_REASONING_CONTENT_BYTES + 32 * 1024
_MAXIMUM_ENVELOPE_BYTES = 12 + _MAXIMUM_CLAIMS_BYTES + 16
MAXIMUM_REASONING_CARRIER_BYTES = 4 * ((_MAXIMUM_ENVELOPE_BYTES + 2) // 3) + 512
"""Maximum caller-supplied carrier size before any base64 or AEAD work."""

_NONCE_BYTES = 12
_EXACT_INTEGER_LIMIT = 2**53
"""First magnitude where a JSON float stops naming exactly one integer."""


@dataclass(frozen=True)
class ReasoningCarrierScheme:
    """Provider-specific identifiers for sealed reasoning history.

    Per-provider carrier identity: a public prefix plus two DISTINCT domain
    separators for the AEAD key and credential fingerprint.

    Two providers must NEVER share a key-derivation or credential-identity
    domain: the domain separation is what makes a carrier sealed under one
    provider's credential unable to authenticate on another provider's route.

    Attributes:
        prefix: Public prefix that identifies the carrier encoding.
        key_derivation_domain: Domain separator used to derive the sealing key.
        credential_identity_domain: Domain separator for the credential identity hash.
        route_sha256_field: Claim field identifying the authorized route.
    """

    prefix: str
    key_derivation_domain: bytes
    credential_identity_domain: bytes
    route_sha256_field: str


FIREWORKS_SCHEME = ReasoningCarrierScheme(
    prefix="x-experiential-fireworks-reasoning-v2:",
    key_derivation_domain=b"experiential/fireworks-reasoning-carrier/aes256gcm/v2\0",
    credential_identity_domain=b"experiential/fireworks-reasoning-credential/v2\0",
    route_sha256_field="fireworks_reasoning_route_sha256",
)

HUNYUAN_SCHEME = ReasoningCarrierScheme(
    prefix="x-experiential-hunyuan-reasoning-v1:",
    # Distinct from every other provider's key-derivation domain: this byte string
    # MUST NOT collide with Fireworks', or a Fireworks-credential carrier could
    # derive the same AEAD key and authenticate on a Hunyuan route (and vice-versa).
    key_derivation_domain=b"experiential/hunyuan-reasoning-carrier/aes256gcm/v1\0",
    # Distinct from every other provider's credential-identity domain, for the same
    # cross-provider isolation reason; MUST NOT collide with Fireworks'.
    credential_identity_domain=b"experiential/hunyuan-reasoning-credential/v1\0",
    route_sha256_field="hunyuan_reasoning_route_sha256",
)

FIREWORKS_REASONING_CONTENT_PREFIX = FIREWORKS_SCHEME.prefix
"""Public marker for a gateway-authenticated, caller-opaque Fireworks carrier."""

REASONING_CARRIER_SCHEMES: tuple[ReasoningCarrierScheme, ...] = (FIREWORKS_SCHEME, HUNYUAN_SCHEME)
"""Every provider carrier scheme, matched against an inbound carrier by prefix."""


def scheme_for_carrier(value: str) -> ReasoningCarrierScheme | None:
    """Return the carrier scheme whose public prefix this string carries, or None.

    The scheme is identified from the caller-opaque prefix alone, before any key
    derivation or route resolution, so the parse/authority/unseal path always
    uses the exact provider scheme the carrier was sealed under: a Fireworks
    carrier never resolves to Hunyuan's key domain, and vice-versa. A string with
    no known prefix (raw client text) matches nothing and is rejected upstream.
    """
    for scheme in REASONING_CARRIER_SCHEMES:
        if value.startswith(scheme.prefix):
            return scheme
    return None


def scheme_for_profile(profile: GatewayWireProfile) -> ReasoningCarrierScheme | None:
    """Return the carrier scheme a rung authorizes, or None if it is not a reasoning-carrier rung.

    At most one per-provider route gate is set on a rung, so this selects the
    exact scheme whose key domain and prefix the rung's carriers use — a Hunyuan
    rung seals/authenticates only Hunyuan carriers, a Fireworks rung only
    Fireworks. A rung with no reasoning-carrier gate returns None (no authority).
    """
    for scheme in REASONING_CARRIER_SCHEMES:
        if getattr(profile, scheme.route_sha256_field) is not None:
            return scheme
    return None


class ReasoningCarrierClaims(ContractModel):
    """Authenticated plaintext held only while issuing or validating a carrier.

    Attributes:
        schema_version: Serialized format version, fixed at 3.
        organization_id: Organization owning the resource. Minimum length 1, maximum length 256.
        identity_id: Identity granted access to the gateway. Minimum length 1, maximum length 256.
        virtual_key_id: Virtual key authorizing the request. Minimum length 1, maximum length 256.
        alias: Public name used to select the configured model. Minimum length 1, maximum length
            256.
        exact_model_id: Exact model identity shared by equivalent deployments. Minimum length 1,
            maximum length 256.
        pool_id: Identifier of the exact-model pool. Minimum length 1, maximum length 256.
        deployment_id: Identifier of a concrete serving deployment. Minimum length 1, maximum
            length 256.
        source_alias: Catalog alias from which this deployment was derived. Minimum length 1,
            maximum length 256.
        provider: Provider identifier selecting the protocol and credentials. Minimum length 1,
            maximum length 128.
        provider_model: Model name sent to the upstream endpoint. Minimum length 1, maximum length
            2048.
        model_revision: Revision of the model that issued the reasoning. Maximum length 256.
        connection_id: Stable identifier of the provider connection. Minimum length 1, maximum
            length 256.
        connection_authority_sha256: Digest of the connection authority used at issue time.
        credential_identity_sha256: Digest binding replay to the issuing credential.
        reasoning_route_sha256: Digest of the reasoning-compatible route.
        issuing_request_id: Request under which the carrier was issued. Minimum length 1, maximum
            length 256.
        issuing_route_depth: Route position of the issuing deployment. At least 0.
        issuing_history_sha256: Digest of the history preceding the issuing turn.
        issuing_turn_sha256: Digest of the turn containing the carrier.
        tool_call_ids: Ordered call identifiers bound to this turn. Minimum length 1.
        content: Reasoning text sealed for the authorized issuer. Minimum length 1.
    """

    schema_version: Literal[3] = 3
    organization_id: str = Field(min_length=1, max_length=256)
    identity_id: str = Field(min_length=1, max_length=256)
    virtual_key_id: str = Field(min_length=1, max_length=256)
    alias: str = Field(min_length=1, max_length=256)
    exact_model_id: str = Field(min_length=1, max_length=256)
    pool_id: str = Field(min_length=1, max_length=256)
    deployment_id: str = Field(min_length=1, max_length=256)
    source_alias: str = Field(min_length=1, max_length=256)
    provider: str = Field(min_length=1, max_length=128)
    provider_model: str = Field(min_length=1, max_length=2_048)
    model_revision: str | None = Field(default=None, max_length=256)
    connection_id: str = Field(min_length=1, max_length=256)
    connection_authority_sha256: Sha256
    credential_identity_sha256: Sha256
    reasoning_route_sha256: Sha256
    issuing_request_id: str = Field(min_length=1, max_length=256)
    issuing_route_depth: int = Field(ge=0)
    issuing_history_sha256: Sha256
    issuing_turn_sha256: Sha256
    tool_call_ids: tuple[str, ...] = Field(min_length=1)
    content: str = Field(min_length=1, max_length=MAXIMUM_REASONING_CONTENT_BYTES)


@dataclass(frozen=True)
class ReasoningCarrierAuthority:
    """Exact route authority and ephemeral AEAD key for one Fireworks rung.

    Attributes:
        organization_id: Organization owning the resource.
        identity_id: Identity granted access to the gateway.
        virtual_key_id: Virtual key authorizing the request.
        alias: Public name used to select the configured model.
        exact_model_id: Exact model identity shared by equivalent deployments.
        pool_id: Identifier of the exact-model pool.
        deployment_id: Identifier of a concrete serving deployment.
        source_alias: Catalog alias from which this deployment was derived.
        provider: Provider identifier selecting the protocol and credentials.
        provider_model: Model name sent to the upstream endpoint.
        model_revision: Revision of the model that issued the reasoning.
        connection_id: Stable identifier of the provider connection.
        connection_authority_sha256: Digest of the connection authority used at issue time.
        credential_identity_sha256: Digest binding replay to the issuing credential.
        reasoning_route_sha256: Digest of the reasoning-compatible route.
        aead_key: Key for authenticated encryption of the carrier.
        scheme: Encoding and cryptographic domain of the issuer. Defaults to FIREWORKS_SCHEME.
    """

    organization_id: str
    identity_id: str
    virtual_key_id: str
    alias: str
    exact_model_id: str
    pool_id: str
    deployment_id: str
    source_alias: str
    provider: str
    provider_model: str
    model_revision: str | None
    connection_id: str
    connection_authority_sha256: str
    credential_identity_sha256: str
    reasoning_route_sha256: str
    aead_key: bytes = field(repr=False)
    # The provider scheme this authority was derived under; carried so seal/unseal
    # use the exact prefix + domains that match the aead_key (never a mismatch).
    scheme: ReasoningCarrierScheme = FIREWORKS_SCHEME


def parse_reasoning_content_carrier(
    value: str, *, scheme: ReasoningCarrierScheme = FIREWORKS_SCHEME
) -> SealedReasoningContentBlock:
    """Validate one carrier's bounded public envelope without decrypting it."""
    raw = _ascii_bytes(value)
    if len(raw) > MAXIMUM_REASONING_CARRIER_BYTES or not value.startswith(scheme.prefix):
        raise ValueError("reasoning_content is not a bounded gateway carrier")
    encoded = value.removeprefix(scheme.prefix)
    deployment_text, separator, envelope_text = encoded.partition(":")
    if not separator or not deployment_text or not envelope_text or ":" in envelope_text:
        raise ValueError("reasoning_content is not a complete gateway carrier")
    deployment_bytes = _decode_urlsafe(deployment_text, maximum_bytes=256)
    try:
        deployment_hint = deployment_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError("reasoning_content has an invalid deployment hint") from exc
    if not deployment_hint or len(deployment_hint) > 256:
        raise ValueError("reasoning_content has an invalid deployment hint")
    _decode_urlsafe(envelope_text, maximum_bytes=_MAXIMUM_ENVELOPE_BYTES)
    return SealedReasoningContentBlock(carrier=value, deployment_hint=deployment_hint)


def reasoning_carrier_authority(
    *,
    authorization: AuthorizationSnapshot,
    exact_model_id: str,
    pool_id: str,
    deployment: ExactModelDeployment,
    profile: GatewayWireProfile,
    scheme: ReasoningCarrierScheme = FIREWORKS_SCHEME,
) -> ReasoningCarrierAuthority | None:
    """Derive one replica-stable carrier authority from resolved credential material."""
    route_sha256 = getattr(profile, scheme.route_sha256_field)
    if route_sha256 is None:
        return None
    credential = _bearer_credential(profile.headers)
    # The carrier binds routing, credential, and tenant identity — NOT the
    # catalog GENERATION. ``alias_revision_id`` and ``catalog_sha256`` bump on
    # every catalog write (a price sync, a capability restamp) and differ across
    # per-worker in-memory catalog generations, so binding them into the AEAD key
    # would make a carrier undecryptable on the very next turn whenever the
    # catalog was republished or the turn landed on another worker — orphaning
    # every multi-turn tool loop. This is the exact hazard the continuation store
    # avoids by keying only on stable identity; a real route change still moves
    # ``deployment_id``/``reasoning_route_sha256`` and still fails authentication.
    key_context = {
        "schema_version": 3,
        "organization_id": authorization.organization_id,
        "identity_id": authorization.identity_id,
        "virtual_key_id": authorization.virtual_key_id,
        "alias": authorization.alias,
        "exact_model_id": exact_model_id,
        "pool_id": pool_id,
        "deployment_id": deployment.deployment_id,
        "source_alias": deployment.source_alias,
        "provider": deployment.provider,
        "provider_model": deployment.provider_model,
        "model_revision": deployment.revision,
        "connection_id": deployment.connection,
        "connection_authority_sha256": deployment.connection_sha256,
        "reasoning_route_sha256": route_sha256,
    }
    aead_key = hmac.new(
        credential,
        scheme.key_derivation_domain + canonical_json_bytes(key_context),
        hashlib.sha256,
    ).digest()
    credential_identity = hmac.new(
        aead_key,
        scheme.credential_identity_domain,
        hashlib.sha256,
    ).hexdigest()
    return ReasoningCarrierAuthority(
        organization_id=authorization.organization_id,
        identity_id=authorization.identity_id,
        virtual_key_id=authorization.virtual_key_id,
        alias=authorization.alias,
        exact_model_id=exact_model_id,
        pool_id=pool_id,
        deployment_id=deployment.deployment_id,
        source_alias=deployment.source_alias,
        provider=deployment.provider,
        provider_model=deployment.provider_model,
        model_revision=deployment.revision,
        connection_id=deployment.connection,
        connection_authority_sha256=deployment.connection_sha256,
        credential_identity_sha256=credential_identity,
        reasoning_route_sha256=route_sha256,
        aead_key=aead_key,
        scheme=scheme,
    )


def seal_reasoning_content(
    authority: ReasoningCarrierAuthority,
    *,
    issuing_request_id: str,
    issuing_route_depth: int,
    issuing_history_sha256: Sha256,
    assistant_content: str | None,
    tool_calls: tuple[ToolCall, ...],
    content: str,
    scheme: ReasoningCarrierScheme = FIREWORKS_SCHEME,
) -> str:
    """Seal provider reasoning for one exact issuing turn and waterfall rung."""
    tool_call_ids = _require_tool_calls(tool_calls)
    if issuing_route_depth < 0 or not issuing_request_id:
        raise ValueError("reasoning carrier issuing identity is invalid")
    if not content or len(content.encode("utf-8")) > MAXIMUM_REASONING_CONTENT_BYTES:
        raise ValueError("reasoning content exceeds the authenticated carrier bound")
    claims = ReasoningCarrierClaims.model_validate(
        {
            **_authority_claims(authority),
            "issuing_request_id": issuing_request_id,
            "issuing_route_depth": issuing_route_depth,
            "issuing_history_sha256": issuing_history_sha256,
            "issuing_turn_sha256": _issuing_turn_sha256(assistant_content, tool_calls),
            "tool_call_ids": tool_call_ids,
            "content": content,
        }
    )
    plaintext = canonical_json_bytes(claims)
    if len(plaintext) > _MAXIMUM_CLAIMS_BYTES:
        raise ValueError("reasoning carrier claims exceed the authenticated bound")
    deployment_text = _encode_urlsafe(authority.deployment_id.encode("utf-8"))
    associated_data = _associated_data(deployment_text, scheme=scheme)
    nonce = secrets.token_bytes(_NONCE_BYTES)
    envelope = nonce + AESGCM(authority.aead_key).encrypt(nonce, plaintext, associated_data)
    carrier = f"{scheme.prefix}{deployment_text}:{_encode_urlsafe(envelope)}"
    if len(carrier.encode("ascii")) > MAXIMUM_REASONING_CARRIER_BYTES:
        raise ValueError("reasoning carrier exceeds the public envelope bound")
    return carrier


class ReasoningCarrierTurnChangedError(ValueError):
    """An authentic carrier no longer matches the assistant turn it arrived on.

    The AEAD tag and every authority claim verified, so the gateway issued this
    carrier under the current route and credential, but the caller's echo of the
    turn (its tool-call ids, names, or arguments, its visible text, or the
    conversation prefix beneath it) differs from what was sealed. Clients edit
    their own history legitimately: OpenCode rewrites a tool call whose arguments
    fail schema validation into a call to its ``invalid`` tool before echoing it.
    Admission drops such a carrier instead of refusing the request; its plaintext
    is never revealed, so nothing unverified reaches the provider.
    """


def unseal_reasoning_content(
    block: SealedReasoningContentBlock,
    authority: ReasoningCarrierAuthority,
    *,
    assistant_content: str | None,
    tool_calls: tuple[ToolCall, ...],
    history_prefix: tuple[GatewayMessage, ...] = (),
    history_sha256: Callable[[], Sha256] | None = None,
    scheme: ReasoningCarrierScheme = FIREWORKS_SCHEME,
) -> tuple[OpaqueReasoningContentBlock, ReasoningCarrierClaims]:
    """Authenticate and decrypt one carrier against current exact authority.

    The conversation prefix is bound either as ``history_prefix`` (hashed
    here) or as ``history_sha256``, its digest computed on demand by the
    caller (a :class:`ReasoningHistoryDigest` over the request's messages).
    """
    tool_call_ids = _require_tool_calls(tool_calls)
    parsed = parse_reasoning_content_carrier(block.carrier, scheme=scheme)
    if (
        parsed.deployment_hint != block.deployment_hint
        or block.deployment_hint != authority.deployment_id
    ):
        raise ValueError("reasoning carrier deployment differs from current authority")
    encoded = block.carrier.removeprefix(scheme.prefix)
    deployment_text, _separator, envelope_text = encoded.partition(":")
    envelope = _decode_urlsafe(envelope_text, maximum_bytes=_MAXIMUM_ENVELOPE_BYTES)
    if len(envelope) <= _NONCE_BYTES + 16:
        raise ValueError("reasoning carrier envelope is incomplete")
    nonce = envelope[:_NONCE_BYTES]
    ciphertext = envelope[_NONCE_BYTES:]
    try:
        plaintext = AESGCM(authority.aead_key).decrypt(
            nonce,
            ciphertext,
            _associated_data(deployment_text, scheme=scheme),
        )
    except InvalidTag as exc:
        raise ValueError("reasoning carrier authentication failed") from exc
    if len(plaintext) > _MAXIMUM_CLAIMS_BYTES:
        raise ValueError("reasoning carrier claims exceed the authenticated bound")
    try:
        claims = ReasoningCarrierClaims.model_validate(json.loads(plaintext))
    except (json.JSONDecodeError, UnicodeDecodeError, ValidationError) as exc:
        raise ValueError("reasoning carrier claims are invalid") from exc
    expected = _authority_claims(authority)
    actual = claims.model_dump(
        mode="json",
        exclude={
            "issuing_request_id",
            "issuing_route_depth",
            "issuing_history_sha256",
            "issuing_turn_sha256",
            "tool_call_ids",
            "content",
        },
    )
    if actual != expected:
        raise ValueError("reasoning carrier authority changed")
    if (
        claims.tool_call_ids != tool_call_ids
        or claims.issuing_turn_sha256 != _issuing_turn_sha256(assistant_content, tool_calls)
        or (
            history_prefix
            and claims.issuing_history_sha256 != reasoning_history_sha256(history_prefix)
        )
        or (history_sha256 is not None and claims.issuing_history_sha256 != history_sha256())
    ):
        raise ReasoningCarrierTurnChangedError(
            "reasoning carrier tool-call identity or conversation prefix changed"
        )
    if len(claims.content.encode("utf-8")) > MAXIMUM_REASONING_CONTENT_BYTES:
        raise ValueError("reasoning content exceeds the authenticated carrier bound")
    return (
        OpaqueReasoningContentBlock(
            route_sha256=claims.reasoning_route_sha256,
            content=claims.content,
            carrier_size_bytes=len(block.carrier.encode("ascii")),
        ),
        claims,
    )


def reasoning_history_sha256(messages: tuple[GatewayMessage, ...]) -> Sha256:
    """Digest visible history plus authenticated provider reasoning state.

    ``GatewayMessage`` excludes provider reasoning from ordinary public request and
    artifact serialization. Carrier chaining is an internal authority boundary, so it
    deliberately adds the normalized blocks back before hashing. A later carrier then
    cannot be transplanted across two visually identical turns with different hidden state.

    The digest covers the conversation a caller can observe, so absent and empty text are
    the same history: a client that echoes the empty string the gateway streamed for a
    tool-only turn continues the same conversation as one that echoes null.
    """
    return sha256_json([_history_item(message) for message in messages])


def _history_item(message: GatewayMessage) -> dict[str, object]:
    """Build the normalized history representation bound to the reasoning carrier."""
    item = message.model_dump(mode="json")
    item["content"] = _normalized_content(message.content)
    item["provider_reasoning"] = [
        block.model_dump(mode="json") for block in message.provider_reasoning
    ]
    return item


class ReasoningHistoryDigest:
    """:func:`reasoning_history_sha256` of growing prefixes of one message list.

    Verifying every carrier of an agent's tool loop hashed the WHOLE prefix
    before each one, so a request with k carriers dumped and hashed the
    conversation k times (12% of a production gateway's GIL, 2026-12-13).
    Canonical JSON of a list is ``[`` + the items joined by ``,`` + ``]``, so
    each message is dumped once into a running hash and a prefix's digest is a
    copy of that hash closed with ``]``: byte-identical to hashing the prefix
    whole. ``messages`` is read live, so a message replaced before its prefix
    is consumed is hashed as replaced, exactly as a fresh tuple would be.
    """

    def __init__(self, messages: list[GatewayMessage]) -> None:
        """Bind the live message list; nothing is hashed until a prefix is asked for."""
        self._messages = messages
        self._hasher = hashlib.sha256(b"[", usedforsecurity=False)
        self._count = 0
        # The exact objects hashed so far (``messages`` is live, so a later
        # replacement must not be mistaken for what the hash covers).
        self._hashed: list[GatewayMessage] = []

    def of_prefix(self, end: int) -> Sha256:
        """The digest of ``messages[:end]``; prefixes must be asked for in increasing order."""
        if end < self._count:
            raise ValueError("reasoning history prefixes must be digested in order")
        for message in self._messages[self._count : end]:
            if self._count:
                self._hasher.update(b",")
            self._hasher.update(canonical_json_bytes(_history_item(message)))
            self._hashed.append(message)
            self._count += 1
        closed = self._hasher.copy()
        closed.update(b"]")
        return closed.hexdigest()

    def prefix(self) -> ReasoningHistoryPrefix:
        """The running hash so far, bound to the message objects it consumed."""
        return ReasoningHistoryPrefix(self._hasher.copy(), tuple(self._hashed))


class ReasoningHistoryPrefix:
    """An open running hash of one conversation prefix, resumable over a longer list.

    Sealing a winning turn binds the WHOLE request conversation, which
    admission's carrier verification already hashed up to its newest carrier.
    The prefix keeps that open hash and the very message objects it consumed;
    :meth:`digest_of` continues from it only when a list starts with those
    same objects (identity, so frozen messages hash to the same bytes), and
    otherwise hashes the list whole. Either way the digest is exactly
    :func:`reasoning_history_sha256` of the list.
    """

    def __init__(self, hasher: hashlib._Hash, messages: tuple[GatewayMessage, ...]) -> None:
        """Keep a private copy of an open ``[``-prefixed hash and the messages it covers."""
        self._hasher = hasher
        self._messages = messages

    def digest_of(self, messages: tuple[GatewayMessage, ...]) -> Sha256:
        """Return :func:`reasoning_history_sha256` of ``messages``, resuming when it can."""
        covered = self._messages
        if len(messages) < len(covered) or any(
            held is not message for held, message in zip(covered, messages, strict=False)
        ):
            return reasoning_history_sha256(messages)
        hasher = self._hasher.copy()
        for index in range(len(covered), len(messages)):
            if index:
                hasher.update(b",")
            hasher.update(canonical_json_bytes(_history_item(messages[index])))
        hasher.update(b"]")
        return hasher.hexdigest()


def parse_reasoning_carrier_tool_calls(value: object) -> tuple[ToolCall, ...]:
    """Parse the native sealer's exact completed tool-call identities."""
    if not isinstance(value, list):
        raise ValueError("reasoning carrier tool calls must be an array")
    tool_calls: list[ToolCall] = []
    for item in value:
        if not isinstance(item, dict):
            raise ValueError("reasoning carrier tool call must be an object")
        call_id = item.get("call_id")
        name = item.get("name")
        raw_arguments = item.get("raw_arguments")
        if (
            not isinstance(call_id, str)
            or not isinstance(name, str)
            or not isinstance(raw_arguments, str)
        ):
            raise ValueError("reasoning carrier tool call has invalid field types")
        arguments = json.loads(raw_arguments)
        if not isinstance(arguments, dict):
            raise ValueError("reasoning carrier tool arguments must be an object")
        tool_calls.append(
            ToolCall(
                call_id=call_id,
                name=name,
                arguments=arguments,
                raw_arguments=raw_arguments,
            )
        )
    return tuple(tool_calls)


def _authority_claims(authority: ReasoningCarrierAuthority) -> dict[str, object]:
    """Return the canonical claim fields shared by issuance and verification."""
    return {
        "schema_version": 3,
        "organization_id": authority.organization_id,
        "identity_id": authority.identity_id,
        "virtual_key_id": authority.virtual_key_id,
        "alias": authority.alias,
        "exact_model_id": authority.exact_model_id,
        "pool_id": authority.pool_id,
        "deployment_id": authority.deployment_id,
        "source_alias": authority.source_alias,
        "provider": authority.provider,
        "provider_model": authority.provider_model,
        "model_revision": authority.model_revision,
        "connection_id": authority.connection_id,
        "connection_authority_sha256": authority.connection_authority_sha256,
        "credential_identity_sha256": authority.credential_identity_sha256,
        "reasoning_route_sha256": authority.reasoning_route_sha256,
    }


def _bearer_credential(headers: Mapping[str, str]) -> bytes:
    """Return one Fireworks bearer value without retaining its public prefix."""
    values = [value for name, value in headers.items() if name.lower() == "authorization"]
    if len(values) != 1 or not isinstance(values[0], str) or not values[0].startswith("Bearer "):
        raise ValueError("Fireworks reasoning authority requires one bearer credential")
    value = values[0].removeprefix("Bearer ").encode("utf-8")
    if not value:
        raise ValueError("Fireworks reasoning authority requires one bearer credential")
    return value


def _require_tool_calls(tool_calls: tuple[ToolCall, ...]) -> tuple[str, ...]:
    """Require one ordered, unique tool-call set and return its IDs."""
    tool_call_ids = tuple(call.call_id for call in tool_calls)
    if not tool_call_ids or len(set(tool_call_ids)) != len(tool_call_ids):
        raise ValueError("reasoning carrier tool-call IDs must be non-empty and unique")
    return tool_call_ids


def _issuing_turn_sha256(
    assistant_content: str | None,
    tool_calls: tuple[ToolCall, ...],
) -> Sha256:
    """Bind visible assistant text and every semantic tool-call field.

    The turn is identified by what the caller can observe, not by one exact byte
    encoding of it. Assistant text is compared with absent text equal to empty text,
    and tool arguments are compared as canonical JSON values, because an
    OpenAI-compatible client parses the streamed arguments and re-encodes them on the
    next turn. Argument values, names, order, and call identity all still bind.
    """
    return sha256_json(
        {
            "assistant_content": _normalized_content(assistant_content),
            "tool_calls": [
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments_sha256": sha256_json(_normalized_arguments(call.arguments)),
                }
                for call in tool_calls
            ],
        }
    )


def _normalized_content(content: str | None) -> str | None:
    """Return absent text for the blank text a tool-only turn may carry.

    A tool-only turn shows the caller no text, whether the provider streamed nothing,
    the empty string, or padding such as a pair of newlines. Any client is free to trim
    or drop that, so every blank form is the same visible turn.
    """
    return content if content and content.strip() else None


def _normalized_arguments(value: JsonValue) -> JsonValue:
    """Return one JSON value whose numbers survive a client parse and re-encode.

    A JSON number carries no type, so a client that parses ``1.0`` and serializes the
    same value as ``1`` sent the same arguments. An integral number therefore digests as
    an integer, leaving strings, booleans, null, and fractional numbers untouched. Above
    the exactly representable integers a float no longer names one integer, so those
    values keep their own encoding and a changed magnitude still fails authentication.
    """
    if isinstance(value, dict):
        return {key: _normalized_arguments(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_normalized_arguments(item) for item in value]
    if isinstance(value, float) and value.is_integer() and abs(value) < _EXACT_INTEGER_LIMIT:
        return int(value)
    return value


def _associated_data(
    deployment_text: str, *, scheme: ReasoningCarrierScheme = FIREWORKS_SCHEME
) -> bytes:
    """Bind the public routing hint and carrier version against retagging."""
    return f"{scheme.prefix}{deployment_text}".encode("ascii")


def _ascii_bytes(value: str) -> bytes:
    """Encode one public envelope without accepting Unicode lookalikes."""
    try:
        return value.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ValueError("reasoning_content carrier must be ASCII") from exc


def _encode_urlsafe(value: bytes) -> str:
    """Return unpadded URL-safe base64."""
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode("ascii")


def _decode_urlsafe(value: str, *, maximum_bytes: int) -> bytes:
    """Decode URL-safe base64 only after bounding its maximum output size."""
    if not value or len(value) > 4 * ((maximum_bytes + 2) // 3):
        raise ValueError("reasoning carrier component exceeds its decode bound")
    padding = "=" * (-len(value) % 4)
    try:
        decoded = base64.b64decode(value + padding, altchars=b"-_", validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("reasoning carrier component is not valid base64") from exc
    if len(decoded) > maximum_bytes or _encode_urlsafe(decoded) != value:
        raise ValueError("reasoning carrier component is non-canonical or exceeds its bound")
    return decoded
