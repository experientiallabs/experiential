"""Resolve the API origin and organization key that ``exp login`` already saved.

``exp traces`` adds no login of its own. It reads the same credential ``exp login`` stores
for the hosted Experiential Cloud connection (the user-data credential file, bound to the
hosted gateway origin), and like every other connection, a non-empty ``EXPLABS_API_KEY``
environment value wins over the stored key. The API origin is the hosted gateway origin
(``EXP_GATEWAY_URL`` for preview or staging) without its ``/v1`` suffix.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from exp.cli.providers.experiential_cloud import (
    HOSTED_GATEWAY_API_KEY_ENV,
    hosted_connection,
    hosted_credential_binding,
    hosted_gateway_base_url,
)
from exp.common.auth import ProviderAuthStore
from exp.common.auth.store import ProviderAuthStoreError


class NotSignedInError(Exception):
    """No usable organization key exists for the hosted API."""


@dataclass(frozen=True)
class PlatformAccess:
    """Where to send API reads and which key to send.

    Attributes:
        api_base_url: API origin without a path, such as ``https://api.experientiallabs.ai``.
        api_key: Organization API key.
        source: ``environment`` or ``stored``, for diagnostics; never the key itself.
    """

    api_base_url: str
    api_key: str
    source: str

    def __repr__(self) -> str:
        """Describe the access without the key."""
        return f"PlatformAccess(api_base_url={self.api_base_url!r}, source={self.source!r})"


def api_base_url(environment: Mapping[str, str]) -> str:
    """Return the API origin: the hosted gateway origin without a trailing ``/v1``.

    Args:
        environment: Process environment, read for ``EXP_GATEWAY_URL``.

    Returns:
        The origin that serves both ``/v1`` and the ``/api`` routes.
    """
    gateway = hosted_gateway_base_url(environment).rstrip("/")
    return gateway.removesuffix("/v1")


def resolve_access(
    environment: Mapping[str, str],
    *,
    store: ProviderAuthStore | None = None,
) -> PlatformAccess:
    """Return the API origin and the ``exp login`` key, or explain how to sign in.

    Args:
        environment: Process environment.
        store: Optional credential store; defaults to the user-data credential file.

    Returns:
        The resolved access.

    Raises:
        NotSignedInError: Neither ``EXPLABS_API_KEY`` nor a saved login is available, or the
            saved login cannot be used for the configured origin.
    """
    origin = api_base_url(environment)
    env_key = environment.get(HOSTED_GATEWAY_API_KEY_ENV, "").strip()
    if env_key:
        return PlatformAccess(api_base_url=origin, api_key=env_key, source="environment")
    connection = hosted_connection(environment)
    auth_store = store if store is not None else ProviderAuthStore()
    try:
        stored = auth_store.get(connection.name, binding=hosted_credential_binding(environment))
    except ProviderAuthStoreError as exc:
        raise NotSignedInError(
            f"Your saved Experiential login cannot be used ({exc}). Run `exp login` again."
        ) from None
    if not stored:
        raise NotSignedInError(
            f"Not signed in to Experiential Cloud at {origin}. Run `exp login`, or set "
            f"{HOSTED_GATEWAY_API_KEY_ENV} to an organization API key."
        )
    return PlatformAccess(api_base_url=origin, api_key=stored, source="stored")
