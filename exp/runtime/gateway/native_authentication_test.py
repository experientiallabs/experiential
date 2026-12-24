"""Tests for the native virtual key authentication callback."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from exp.runtime.gateway.native_bridge import (
    NativeBridgeError,
)
from exp.runtime.gateway.native_bridge_test import _control_plane


def test_authenticate_rejects_an_invalid_key(tmp_path: Path) -> None:
    """A bad virtual key maps to the shared 401 public error."""
    control, _raw_key = _control_plane(tmp_path)
    with pytest.raises(NativeBridgeError) as excinfo:
        control.authenticate(json.dumps({"raw_key": "exp_vk_invalid"}))
    payload = json.loads(excinfo.value.public_error_json)
    assert payload["status_code"] == 401
    assert payload["code"] == "invalid_key"
