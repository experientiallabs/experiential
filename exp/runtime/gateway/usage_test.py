"""Tests for identity-scoped gateway usage reports and loopback HTML."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exp.runtime.gateway.management import GatewayManagement
from exp.runtime.gateway.native_bridge import (
    NativeBridgeError,
)
from exp.runtime.gateway.native_bridge_test import _control_plane, _settle_one_completed_chat


def test_usage_callbacks_scope_reports_to_the_presented_key(tmp_path: Path) -> None:
    """A key sees only its own identity; anonymous callers see the whole organization."""
    control, raw_key = _control_plane(tmp_path)
    manager = GatewayManagement(tmp_path)
    manager.create_identity(identity_id="neighbor", display_name="Neighbor")
    manager.add_grant(identity_id="neighbor", alias_id="coding")
    neighbor_key = manager.issue_key(identity_id="neighbor", key_id="key-neighbor").raw_key
    _settle_one_completed_chat(control, raw_key)

    organization_wide = json.loads(control.usage_json("{}"))
    assert organization_wide["totals"]["requests"] == 1
    assert [item["identity_id"] for item in organization_wide["identities"]] == [
        "default",
        "neighbor",
    ]

    scoped = json.loads(control.usage_json(json.dumps({"raw_key": raw_key})))
    assert scoped["totals"]["requests"] == 1
    assert [item["identity_id"] for item in scoped["identities"]] == ["default"]

    isolated = json.loads(control.usage_json(json.dumps({"raw_key": neighbor_key})))
    assert isolated["totals"]["requests"] == 0
    assert isolated["totals"]["input_tokens"] == 0
    assert [item["identity_id"] for item in isolated["identities"]] == ["neighbor"]
    assert isolated["by_billing_source"] == []

    page = json.loads(control.usage_page(json.dumps({"raw_key": raw_key})))
    assert "Gateway usage" in page["html"]
    assert "default" in page["html"]
    isolated_page = json.loads(control.usage_page(json.dumps({"raw_key": neighbor_key})))
    assert "default" not in isolated_page["html"]


def test_usage_callbacks_reject_an_invalid_key(tmp_path: Path) -> None:
    """A bad key on either usage callback maps to the shared 401 public error."""
    control, _raw_key = _control_plane(tmp_path)
    for callback in (control.usage_json, control.usage_page):
        with pytest.raises(NativeBridgeError) as excinfo:
            callback(json.dumps({"raw_key": "exp_vk_invalid"}))
        payload = json.loads(excinfo.value.public_error_json)
        assert payload["status_code"] == 401
        assert payload["code"] == "invalid_key"
