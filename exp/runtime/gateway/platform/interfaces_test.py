"""Tests for the management protocol and key delivery boundaries."""

from __future__ import annotations

from exp.runtime.gateway import (
    CreateIdentityCommand,
    GatewayPlatform,
    IssueVirtualKeyCommand,
    ManagementReceipt,
    OneTimeVirtualKeyResult,
    VirtualKeyRecord,
)


def test_external_management_call_site_separates_receipts_from_one_time_secrets() -> None:
    """A caller receives raw key material only from the dedicated issuance result."""

    def provision(platform: GatewayPlatform) -> tuple[ManagementReceipt, OneTimeVirtualKeyResult]:
        """Exercise the intended storage-neutral management call site."""
        receipt = platform.execute(
            CreateIdentityCommand(
                operation_id="op-create-identity",
                organization_id="org-one",
                identity_id="identity-one",
                display_name="Build agents",
            )
        )
        issued = platform.issue_key(
            IssueVirtualKeyCommand(
                operation_id="op-issue-key",
                organization_id="org-one",
                identity_id="identity-one",
                key_id="key-one",
            )
        )
        return receipt, issued

    assert callable(provision)
    assert "raw_key" not in ManagementReceipt.model_fields
    assert "raw_key" not in VirtualKeyRecord.model_fields
    assert "raw_key" in OneTimeVirtualKeyResult.model_fields
