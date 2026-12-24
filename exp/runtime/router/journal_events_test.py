"""Contract tests for durable routed interaction identities."""

import pytest
from pydantic import ValidationError

from exp.runtime.router.journal_events import RuntimeInteractionIdentity, _interaction_identity
from exp.runtime.router.journal_test import _request


def test_identity_binds_request_contents_without_serializing_the_caller_key() -> None:
    """Reject an edited request under the hash of a different one."""
    identity = _interaction_identity("project", "private-caller-key", _request(), None)
    assert "private-caller-key" not in identity.model_dump_json()
    changed = identity.model_copy(update={"request": _request("edited")})
    with pytest.raises(ValidationError, match="interaction request digest"):
        RuntimeInteractionIdentity.model_validate_json(changed.model_dump_json())
