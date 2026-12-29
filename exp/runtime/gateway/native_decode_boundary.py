"""Sanitized request decoding callback shared by native control-plane mixins."""

from __future__ import annotations

from exp.runtime.gateway.boundary import boundary_protocol_error
from exp.runtime.gateway.native_accounting_errors import NativeBridgeError
from exp.runtime.gateway.native_decode import NativeDecodeError, body_text, decode_native_body
from exp.runtime.openai_protocol.requests import DecodedGatewayRequest


class NativeDecodeMixin:
    """Decode one raw request using the protocol owner's typed boundary."""

    def _decode_body(
        self,
        body: str | bytes,
        *,
        surface: str = "chat",
        idempotency_key: str | None = None,
        client_request_id: str | None = None,
        anthropic_beta: str | None = None,
        model: str | None = None,
    ) -> DecodedGatewayRequest:
        """Preserve protocol failures as sanitized native bridge errors.

        ``body`` is the raw body as text, or as the data plane's UTF-8 bytes.

        Any other failure answers the same 500 the native bridge gives an
        unsanitized exception, but through the shared boundary so it is
        logged instead of vanishing into ``PublicError::internal()``.
        """
        try:
            return decode_native_body(
                body_text(body),
                surface=surface,
                idempotency_key=idempotency_key,
                client_request_id=client_request_id,
                anthropic_beta=anthropic_beta,
                model=model,
            )
        except NativeDecodeError as exc:
            raise NativeBridgeError(exc.error) from exc
        except Exception as exc:  # noqa: BLE001 - logged and sanitized by the boundary.
            raise NativeBridgeError(boundary_protocol_error(exc)) from exc
