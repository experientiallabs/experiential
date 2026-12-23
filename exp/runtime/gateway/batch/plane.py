"""String-JSON control-plane methods for the batch routes.

The native data plane calls these methods by name through its bridge, one
JSON-string argument in and one JSON-string result out, mirroring the
synchronous lane's control-plane convention. Authentication reuses the host's
gateway control store, so a batch caller holds exactly the same virtual-key
authority as a synchronous caller.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path

from exp.common.core.artifacts import JsonObject
from exp.runtime.gateway.batch.contracts import BatchSubmitError
from exp.runtime.gateway.batch.engine import BatchEngine
from exp.runtime.gateway.interfaces import GatewayControlStore
from exp.runtime.gateway.sqlite.store import InvalidVirtualKeyError
from exp.runtime.openai_protocol.errors import OpenAIProtocolError

_LOGGER = logging.getLogger(__name__)

# The text the gateway boundary answers an unclassified failure with.
_INTERNAL_MESSAGE = (
    "The gateway request failed. Retry the request; if this persists, "
    "ask the gateway operator to inspect the server logs."
)

_ERROR_STATUS: dict[str, int] = {
    "invalid_request_error": 400,
    "invalid_key": 401,
    "insufficient_quota": 402,
    "not_found": 404,
    "cancel_unsupported": 409,
    "internal_error": 500,
    "provider_error": 502,
}


class BatchControlPlane:
    """Bridge-callable batch methods over the engine and the host's identity."""

    def __init__(self, *, engine: BatchEngine, control: GatewayControlStore) -> None:
        """Bind the engine and the identity authority."""
        self._engine = engine
        self._control = control

    def is_batch_model(self, *, alias: str) -> bool:
        """Return whether one alias names an explicit batch-callable model."""
        return self._engine.is_batch_model(model=alias)

    def _identity(self, argument: JsonObject) -> tuple[str, str]:
        """Authenticate the carried bearer key into an owning identity.

        An absent, invalid, expired, or revoked key answers the same 401
        ``invalid_key`` envelope the synchronous routes use, so one key
        failure reads identically on every surface of the gateway and the
        batch routes leak nothing a synchronous route would not. Any other
        failure of the lookup itself (a store outage) is an internal error,
        never a verdict on the key.

        Raises:
            BatchSubmitError: When the key is absent or invalid, or the
                lookup failed.
        """
        raw_key = argument.get("bearer_key")
        if not isinstance(raw_key, str) or not raw_key:
            raise BatchSubmitError("missing bearer key", code="invalid_key")
        try:
            self._control.authenticate_key(raw_key=raw_key)
            return self._control.authenticated_identity(raw_key=raw_key)
        except InvalidVirtualKeyError as exc:
            raise BatchSubmitError("invalid or revoked key", code="invalid_key") from exc
        except OpenAIProtocolError as exc:
            # The host refused this key on this surface with its own public
            # error (a key limited to selected models may not use files or
            # batches: 403): answer it as written, never as the store outage
            # below (production 2026-12-20: those keys read 500 internal_error).
            if exc.status_code < 500:
                raise BatchSubmitError(
                    exc.detail.message, code=exc.detail.code, status=exc.status_code
                ) from exc
            _LOGGER.exception("batch key lookup failed")
            raise BatchSubmitError("the gateway request failed", code="internal_error") from exc
        except Exception as exc:
            _LOGGER.exception("batch key lookup failed")
            raise BatchSubmitError("the gateway request failed", code="internal_error") from exc

    def _granted_aliases(self, raw_key: str) -> frozenset[str]:
        """Resolve the caller's granted model aliases using the same key authority."""
        try:
            return frozenset(self._control.granted_aliases(raw_key=raw_key))
        except InvalidVirtualKeyError as exc:
            raise BatchSubmitError("invalid or revoked key", code="invalid_key") from exc
        except OpenAIProtocolError as exc:
            if exc.status_code < 500:
                raise BatchSubmitError(
                    exc.detail.message, code=exc.detail.code, status=exc.status_code
                ) from exc
            _LOGGER.exception("batch grant lookup failed")
            raise BatchSubmitError("the gateway request failed", code="internal_error") from exc
        except Exception as exc:
            _LOGGER.exception("batch grant lookup failed")
            raise BatchSubmitError("the gateway request failed", code="internal_error") from exc

    @staticmethod
    def _decode(argument: str) -> JsonObject:
        """Parse the bridge's JSON-string argument into an object.

        Raises:
            BatchSubmitError: When the argument is not a JSON object.
        """
        try:
            parsed = json.loads(argument)
        except json.JSONDecodeError as exc:
            raise BatchSubmitError("malformed control payload") from exc
        if not isinstance(parsed, dict):
            raise BatchSubmitError("control payload must be an object")
        return parsed

    @staticmethod
    def _envelope(payload: JsonObject, *, status: int = 200) -> str:
        """Render one route result envelope for the data plane."""
        return json.dumps({"status": status, "body": payload})

    @staticmethod
    def _error(error: BatchSubmitError) -> str:
        """Render one OpenAI-envelope error for the data plane."""
        status = error.status if error.status is not None else _ERROR_STATUS.get(error.code, 400)
        if status == 401:
            error_type = "authentication_error"
        elif status < 500:
            error_type = "invalid_request_error"
        else:
            error_type = "api_error"
        return json.dumps(
            {
                "status": status,
                "body": {
                    "error": {
                        "message": error.message,
                        "type": error_type,
                        "code": error.code,
                    }
                },
            }
        )

    @classmethod
    def _unclassified(cls, operation: str, exc: BaseException) -> str:
        """Log one fault the batch contract cannot classify and answer the lane's 500.

        Every bridge call answers an envelope, so a fault outside the batch
        contract is logged here rather than escaping as an unlogged bare 500.
        Only the type and the raising frame are logged: the message and
        traceback may quote caller content.
        """
        raised_at = _raising_frame(exc)
        _LOGGER.error(
            "batch %s answered an unclassified %s raised at %s as a 500 internal_error",
            operation,
            type(exc).__name__,
            raised_at,
            extra={
                "operation": "batch_plane",
                "batch_operation": operation,
                "exception_type": type(exc).__name__,
                "raised_at": raised_at,
            },
        )
        return cls._error(BatchSubmitError(_INTERNAL_MESSAGE, code="internal_error"))

    def file_create(self, argument: str) -> str:
        """Store one uploaded batch input file: {bearer_key, filename, purpose, content_b64}."""
        try:
            payload = self._decode(argument)
            organization_id, _ = self._identity(payload)
            content_b64 = payload.get("content_b64")
            if not isinstance(content_b64, str):
                raise BatchSubmitError("file content is missing")
            try:
                content = base64.b64decode(content_b64, validate=True)
            except (ValueError, TypeError) as exc:
                raise BatchSubmitError("file content is not valid base64") from exc
            record = self._engine.upload_file(
                organization_id=organization_id,
                filename=str(payload.get("filename") or "batch.jsonl"),
                purpose=str(payload.get("purpose") or ""),
                content=content,
            )
            return self._envelope(record.public_object())
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("file_create", exc)

    def file_retrieve(self, argument: str) -> str:
        """Return one owned file's metadata object: {bearer_key, file_id}."""
        try:
            payload = self._decode(argument)
            organization_id, _ = self._identity(payload)
            record = self._engine.file_metadata(
                organization_id=organization_id, file_id=str(payload.get("file_id") or "")
            )
            if record is None:
                raise BatchSubmitError("file does not exist", code="not_found")
            return self._envelope(record.public_object())
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("file_retrieve", exc)

    def file_content(self, argument: str) -> str:
        """Return one owned file's content as base64: {bearer_key, file_id}."""
        try:
            payload = self._decode(argument)
            organization_id, _ = self._identity(payload)
            content = self._engine.file_content(
                organization_id=organization_id, file_id=str(payload.get("file_id") or "")
            )
            if content is None:
                raise BatchSubmitError("file does not exist", code="not_found")
            return self._envelope({"content_b64": base64.b64encode(content).decode("ascii")})
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("file_content", exc)

    def batch_create(self, argument: str) -> str:
        """Submit one batch: {bearer_key, input_file_id, endpoint, metadata?}."""
        try:
            payload = self._decode(argument)
            organization_id, identity_id = self._identity(payload)
            allowed_models = self._granted_aliases(str(payload["bearer_key"]))
            metadata = payload.get("metadata")
            job = self._engine.submit(
                organization_id=organization_id,
                identity_id=identity_id,
                input_file_id=str(payload.get("input_file_id") or ""),
                endpoint=str(payload.get("endpoint") or ""),
                metadata=(
                    {str(key): str(value) for key, value in metadata.items()}
                    if isinstance(metadata, dict)
                    else None
                ),
                allowed_models=allowed_models,
            )
            return self._envelope(job.public_object())
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("batch_create", exc)

    def batch_retrieve(self, argument: str) -> str:
        """Return one owned batch object: {bearer_key, batch_id}."""
        try:
            payload = self._decode(argument)
            organization_id, _ = self._identity(payload)
            job = self._engine.retrieve(
                organization_id=organization_id, batch_id=str(payload.get("batch_id") or "")
            )
            if job is None:
                raise BatchSubmitError("batch does not exist", code="not_found")
            return self._envelope(job.public_object())
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("batch_retrieve", exc)

    def batch_list(self, argument: str) -> str:
        """Return the caller's batches page: {bearer_key, limit?, after?}."""
        try:
            payload = self._decode(argument)
            organization_id, _ = self._identity(payload)
            limit = payload.get("limit")
            after = payload.get("after")
            page = self._engine.list_jobs(
                organization_id=organization_id,
                limit=limit if isinstance(limit, int) else 20,
                after=after if isinstance(after, str) and after else None,
            )
            data = [job.public_object() for job in page.jobs]
            return self._envelope(
                {
                    "object": "list",
                    "data": data,
                    "first_id": data[0]["id"] if data else None,
                    "last_id": data[-1]["id"] if data else None,
                    "has_more": page.has_more,
                }
            )
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("batch_list", exc)

    def batch_cancel(self, argument: str) -> str:
        """Request cancellation of one owned batch: {bearer_key, batch_id}."""
        try:
            payload = self._decode(argument)
            organization_id, _ = self._identity(payload)
            job = asyncio.run(
                self._engine.cancel(
                    organization_id=organization_id,
                    batch_id=str(payload.get("batch_id") or ""),
                )
            )
            return self._envelope(job.public_object())
        except BatchSubmitError as error:
            return self._error(error)
        except Exception as exc:  # noqa: BLE001 - every bridge call answers an envelope
            return self._unclassified("batch_cancel", exc)
        except asyncio.CancelledError as exc:
            # A provider cancel that cancels its own task ends asyncio.run with
            # CancelledError; this synchronous bridge call has no outer task to
            # cancel, so it is a fault like any other.
            return self._unclassified("batch_cancel", exc)


def _raising_frame(exception: BaseException) -> str:
    """Where an exception was raised, as ``module.py:line in function``; never its message."""
    trace = exception.__traceback__
    if trace is None:
        return "unknown"
    while trace.tb_next is not None:
        trace = trace.tb_next
    code = trace.tb_frame.f_code
    return f"{Path(code.co_filename).name}:{trace.tb_lineno} in {code.co_name}"
