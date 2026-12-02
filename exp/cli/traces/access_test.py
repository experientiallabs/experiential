"""Tests that ``exp traces`` reuses the ``exp login`` credential and origin exactly."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.cli.providers.experiential_cloud import SETUP_PICKER_NAME, hosted_credential_binding
from exp.cli.traces.access import NotSignedInError, api_base_url, resolve_access
from exp.common.auth import ProviderAuthStore

STAGING = {"EXP_GATEWAY_URL": "https://api.staging.example.test/v1"}


def _store(tmp_path: Path) -> ProviderAuthStore:
    """Return an isolated credential file."""
    return ProviderAuthStore(tmp_path / "auth.json")


def test_api_origin_is_the_gateway_origin_without_v1() -> None:
    """Production by default; ``EXP_GATEWAY_URL`` moves both ``/v1`` and ``/api``."""
    assert api_base_url({}) == "https://api.experientiallabs.ai"
    assert api_base_url(STAGING) == "https://api.staging.example.test"
    assert api_base_url({"EXP_GATEWAY_URL": "https://h.test/"}) == "https://h.test"


def test_the_saved_login_is_read_with_the_login_binding(tmp_path: Path) -> None:
    """The key ``exp login`` stored for this origin is the one used."""
    store = _store(tmp_path)
    store.put(SETUP_PICKER_NAME, "xpl_saved", binding=hosted_credential_binding(STAGING))
    access = resolve_access(STAGING, store=store)
    assert access.api_key == "xpl_saved"
    assert access.source == "stored"
    assert access.api_base_url == "https://api.staging.example.test"
    assert "xpl_saved" not in repr(access)


def test_the_environment_key_wins_like_every_connection(tmp_path: Path) -> None:
    """A non-empty ``EXPLABS_API_KEY`` is preferred over the stored login."""
    store = _store(tmp_path)
    store.put(SETUP_PICKER_NAME, "xpl_saved", binding=hosted_credential_binding({}))
    access = resolve_access({"EXPLABS_API_KEY": " xpl_env "}, store=store)
    assert (access.api_key, access.source) == ("xpl_env", "environment")


def test_no_login_explains_how_to_sign_in(tmp_path: Path) -> None:
    """Without a key the error names ``exp login`` and the environment variable."""
    with pytest.raises(NotSignedInError, match="exp login.*EXPLABS_API_KEY"):
        resolve_access({}, store=_store(tmp_path))


def test_a_login_saved_for_another_origin_is_not_sent(tmp_path: Path) -> None:
    """A production key is never sent to a staging origin."""
    store = _store(tmp_path)
    store.put(SETUP_PICKER_NAME, "xpl_prod", binding=hosted_credential_binding({}))
    with pytest.raises(NotSignedInError, match="exp login"):
        resolve_access(STAGING, store=store)
