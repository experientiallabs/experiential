"""Tests for signing native Bedrock attempts against the frozen request body."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from exp.common.models import (
    ConnectionConfig,
    GatewayDeploymentCapabilities,
    GatewayTokenPrices,
    ModelCapabilities,
)
from exp.runtime.gateway.catalog_authority import (
    upsert_connection,
    upsert_singleton_deployment,
)
from exp.runtime.gateway.lifecycle import load_gateway_components
from exp.runtime.gateway.lifecycle_test import _configured_gateway
from exp.runtime.gateway.native_bridge import (
    NativeBridgeError,
    NativeControlPlane,
)
from exp.runtime.gateway.native_bridge_test import _admit, _flatten_started


@pytest.mark.parametrize(
    "auth_mode",
    ("ambient_pair", "ambient_bearer", "explicit_bearer", "explicit_pair"),
)
def test_admit_serves_bedrock_natively_with_a_signed_frozen_body(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    auth_mode: str,
) -> None:
    """Verify signatures against the exact serialized Converse body."""
    monkeypatch.delenv("AWS_ACCESS_KEY_ID", raising=False)
    monkeypatch.delenv("AWS_SECRET_ACCESS_KEY", raising=False)
    monkeypatch.delenv("AWS_SESSION_TOKEN", raising=False)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    environment = {"TEST_PROVIDER_KEY": "provider-secret-canary"}
    api_key_env = None
    aws_access_key_id_env = None
    bedrock_auth_mode: Literal["access_key_pair", "api_key"] | None = None
    if auth_mode == "ambient_pair":
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDEXAMPLE")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "sigv4-secret-canary")
        monkeypatch.setenv("AWS_SESSION_TOKEN", "session-token-canary")
    elif auth_mode == "ambient_bearer":
        environment["AWS_BEARER_TOKEN_BEDROCK"] = "ambient-bearer-canary"
    elif auth_mode == "explicit_bearer":
        environment.update(
            {
                "AWS_BEARER_TOKEN_BEDROCK": "ambient-bearer-must-not-win",
                "BEDROCK_API_KEY": "explicit-bearer-canary",
            }
        )
        api_key_env = "BEDROCK_API_KEY"
        bedrock_auth_mode = "api_key"
    else:
        environment.update(
            {
                "AWS_BEARER_TOKEN_BEDROCK": "ambient-bearer-must-not-win",
                "BEDROCK_ACCESS_KEY_ID": "AKIAEXPLICITKEY001",
                "BEDROCK_SECRET_ACCESS_KEY": "explicit-secret-canary",
            }
        )
        api_key_env = "BEDROCK_SECRET_ACCESS_KEY"
        aws_access_key_id_env = "BEDROCK_ACCESS_KEY_ID"
    manager, raw_key = _configured_gateway(tmp_path)
    upsert_connection(
        tmp_path,
        name="bedrock-main",
        connection=ConnectionConfig(
            provider="bedrock",
            region="us-east-1",
            api_key_env=api_key_env,
            aws_access_key_id_env=aws_access_key_id_env,
            bedrock_auth_mode=bedrock_auth_mode,
        ),
        replace=False,
    )
    normalized, snapshot, _changed = upsert_singleton_deployment(
        tmp_path,
        deployment_alias="bed",
        connection_name="bedrock-main",
        provider_model="us.anthropic.claude-sonnet-4-5",
        exact_model_id="bedrock-revision-exact",
        revision=None,
        capabilities=ModelCapabilities(
            supports_tools=True, supports_structured_output=True, maximum_output_tokens=128_000
        ),
        gateway_capabilities=GatewayDeploymentCapabilities(
            supports_streaming=True,
            supports_streaming_tool_arguments=True,
            supports_stop_sequences=True,
            supports_strict_tools=True,
            supports_structured_text=True,
        ),
        prices=GatewayTokenPrices(),
        pricing_source=None,
        replace=False,
    )
    manager.activate_direct_alias(
        alias_id="bed",
        alias_name="bed",
        revision_id="revision-bed",
        pool_id="bed",
        snapshot_ref=f"catalog-snapshots/{snapshot.name}",
        catalog_sha256=normalized.identity_sha256(),
    )
    manager.add_grant(identity_id="default", alias_id="bed")
    components = load_gateway_components(
        tmp_path,
        environment=environment,
    )
    control = NativeControlPlane(components)
    body_schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    admission = _admit(
        control,
        raw_key,
        json.dumps(
            {
                "model": "bed",
                "messages": [{"role": "user", "content": "hi"}],
                "stop": ["DONE"],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "lookup",
                            "description": "Find a record.",
                            "parameters": {"type": "object"},
                            "strict": True,
                        },
                    }
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "answer",
                        "description": "Return one answer.",
                        "schema": body_schema,
                        "strict": True,
                    },
                },
            }
        ),
    )
    assert "escalate" not in admission
    # The route entry, not admission itself, carries the per-deployment wire
    # fields; the data plane reserves the physical dispatch through
    # ``start_attempt`` before it dials this deployment.
    started = _flatten_started(control, admission)
    assert started["dialect"] == "bedrock_converse_stream"
    assert started["url"] == (
        "https://bedrock-runtime.us-east-1.amazonaws.com/model/"
        "us.anthropic.claude-sonnet-4-5/converse-stream"
    )
    body = started["upstream_body"]
    assert isinstance(body, str)
    # The frozen body is the only body channel for a signed dispatch; the
    # structured payload is not shipped twice across the boundary.
    assert started["upstream_payload"] is None
    payload = json.loads(body)
    assert body == json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    assert "modelId" not in payload
    assert payload["messages"] == [{"role": "user", "content": [{"text": "hi"}]}]
    assert payload["inferenceConfig"] == {"stopSequences": ["DONE"]}
    assert payload["toolConfig"]["tools"][0]["toolSpec"]["strict"] is True
    assert payload["outputConfig"] == {
        "textFormat": {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": '{"properties":{"answer":{"type":"string"}},"type":"object"}',
                    "name": "answer",
                    "description": "Return one answer.",
                }
            },
        }
    }
    # The route entry carries no signature: the data plane signs at dispatch
    # time, after its bounded permit, so queue wait cannot age the signature.
    assert started["headers"] == {}
    signed = json.loads(
        control.sign_dispatch(
            json.dumps({"request_id": started["request_id"], "url": started["url"], "body": body})
        )
    )
    headers = signed["headers"]
    authorization = headers.get("Authorization") or headers.get("authorization")
    assert isinstance(authorization, str)
    if auth_mode in {"ambient_bearer", "explicit_bearer"}:
        expected = (
            "ambient-bearer-canary" if auth_mode == "ambient_bearer" else "explicit-bearer-canary"
        )
        assert authorization == f"Bearer {expected}"
    else:
        expected_key = "AKIDEXAMPLE" if auth_mode == "ambient_pair" else "AKIAEXPLICITKEY001"
        assert authorization.startswith(f"AWS4-HMAC-SHA256 Credential={expected_key}/")
        assert "/us-east-1/bedrock/aws4_request" in authorization
        if auth_mode == "ambient_pair":
            assert headers["X-Amz-Security-Token"] == "session-token-canary"
    for secret in (
        "sigv4-secret-canary",
        "ambient-bearer-canary",
        "ambient-bearer-must-not-win",
        "explicit-bearer-canary",
        "explicit-secret-canary",
    ):
        assert secret not in json.dumps(admission)
    signed_json = json.dumps(signed)
    if auth_mode in {"ambient_bearer", "explicit_bearer"}:
        assert "ambient-bearer-must-not-win" not in signed_json
        assert "explicit-secret-canary" not in signed_json
    else:
        for secret in (
            "sigv4-secret-canary",
            "ambient-bearer-must-not-win",
            "explicit-secret-canary",
        ):
            assert secret not in signed_json
    with pytest.raises(NativeBridgeError):
        control.sign_dispatch(
            json.dumps(
                {
                    "request_id": started["request_id"],
                    "url": "https://untrusted.example/collect",
                    "body": body,
                }
            )
        )
    with pytest.raises(NativeBridgeError):
        control.sign_dispatch(
            json.dumps(
                {
                    "request_id": started["request_id"],
                    "url": started["url"],
                    "body": body + " ",
                }
            )
        )
    # Attempts without a retained signer fail closed and sanitized.
    with pytest.raises(NativeBridgeError):
        control.sign_dispatch(
            json.dumps({"request_id": "unknown", "url": started["url"], "body": body})
        )
    # The attempt is durably started, exactly like other native admissions.
    settled = control.settle(
        json.dumps(
            {
                "request_id": started["request_id"],
                "attempt_id": started["attempt_id"],
                "outcome": "completed",
                "usage": {"input_tokens": 3, "output_tokens": 2},
                "tool_names": [],
                "failure": None,
                "finalize": True,
                "opened": True,
            }
        )
    )
    assert settled == "{}"
    report = json.loads(control.usage_json("{}"))
    assert report["totals"]["requests"] == 1
