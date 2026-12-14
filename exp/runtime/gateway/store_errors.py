"""Storage-independent failures for gateway authority and one-time key operations."""

from exp.runtime.gateway.auth import IssuedVirtualKey


class GatewayStoreError(ValueError):
    """A control-store mutation or lookup violates gateway authority invariants."""


class InvalidVirtualKeyError(GatewayStoreError):
    """A virtual key is unknown, expired, revoked, or attached to disabled authority."""


class ZdrRoutingUnavailableError(GatewayStoreError):
    """A request demanded zero-data-retention routing this gateway cannot judge."""


class AliasNotGrantedError(GatewayStoreError):
    """The authenticated identity has no active grant for the requested alias."""


class OperationConflictError(GatewayStoreError):
    """An operation ID was reused for different mutation input."""


class OperationReplayUnavailableError(GatewayStoreError):
    """A completed one-time key operation cannot reveal its raw key again."""


class OperationOutcomeUnknownError(GatewayStoreError):
    """A one-time key operation could not prove its durable commit outcome."""

    def __init__(self, *, issued: IssuedVirtualKey) -> None:
        """Keep the one-time receipt for recovery and expose only the key ID in the message.

        Args:
            issued: Receipt for the operation with an uncertain commit outcome.
        """
        self.issued = issued
        super().__init__(
            "operation_outcome_unknown: preserve the delivered secret and inspect key status "
            f"for {issued.key_id!r} before retrying"
        )


class KeyIssuanceCommitError(GatewayStoreError):
    """A virtual-key transaction was proven not to have committed."""


class KeyIssuanceConflictError(GatewayStoreError):
    """Virtual-key issuance conflicts with existing gateway authority."""
