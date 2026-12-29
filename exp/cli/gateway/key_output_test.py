"""Tests for one-time key publication and output ownership."""

from __future__ import annotations

from pathlib import Path

import pytest

from exp.cli.gateway import key_output as gateway_key_output
from exp.runtime.gateway.auth import issue_key_material
from exp.runtime.gateway.sqlite import key_delivery


def test_key_output_delivery_failure_preserves_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exception cleanup cannot unlink a path swapped after O_EXCL creation."""
    output = tmp_path / "issued-key"
    prefix, raw_key = issue_key_material()
    evidence = key_delivery.KeyDeliveryEvidence(
        organization_id="local",
        identity_id="default",
        key_id="key-one",
        operation_id="operation-one",
        request_sha256="a" * 64,
        prefix=prefix,
        fingerprint_version=1,
        fingerprint_sha256="b" * 64,
        expires_at=None,
        created_at="2026-08-19T00:00:00Z",
    )
    original_write = gateway_key_output.os.write

    def replace_output(descriptor: int, payload: bytes) -> int:
        """Swap the output after writing through the still-owned descriptor."""
        written = original_write(descriptor, payload)
        if output.exists():
            output.unlink()
            output.write_text("unrelated", encoding="utf-8")
            raise OSError("injected post-swap failure")
        return written

    monkeypatch.setattr(gateway_key_output.os, "write", replace_output)
    with pytest.raises(
        gateway_key_output.KeyOutputRecoveryError,
        match="changed during publication",
    ):
        gateway_key_output.deliver_key_output(output, raw_key, evidence)

    assert output.read_text(encoding="utf-8") == "unrelated"
    assert gateway_key_output.key_output_marker_path(output).exists()
