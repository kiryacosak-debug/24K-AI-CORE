"""Shared cryptographic envelope signing for outbox publishers and dispatch consumers."""
from __future__ import annotations
import hashlib
import hmac
import json
import re
from typing import Protocol


class DispatchMessageSigner(Protocol):
    def sign(
        self, *, message_id: str, tenant_id: str,
        event_type: str, aggregate_id: str,
    ) -> str: ...


class DispatchMessageVerifier(Protocol):
    def verify(
        self, *, message_id: str, tenant_id: str,
        event_type: str, aggregate_id: str, signature: str,
    ) -> bool: ...


class HMACDispatchMessageSigner:
    """HMAC-SHA256 signer/verifier using a deployment-held secret."""

    def __init__(self, secret: bytes) -> None:
        if not isinstance(secret, bytes) or len(secret) < 32:
            raise ValueError("dispatch signing secret must contain at least 32 bytes")
        self._secret = secret

    @staticmethod
    def _payload(
        *, message_id: str, tenant_id: str, event_type: str, aggregate_id: str
    ) -> bytes:
        return json.dumps(
            [message_id, tenant_id, event_type, aggregate_id],
            ensure_ascii=False, separators=(",", ":"),
        ).encode("utf-8")

    def sign(
        self, *, message_id: str, tenant_id: str,
        event_type: str, aggregate_id: str,
    ) -> str:
        return hmac.new(
            self._secret,
            self._payload(
                message_id=message_id, tenant_id=tenant_id,
                event_type=event_type, aggregate_id=aggregate_id,
            ),
            hashlib.sha256,
        ).hexdigest()

    def verify(
        self, *, message_id: str, tenant_id: str,
        event_type: str, aggregate_id: str, signature: str,
    ) -> bool:
        if not isinstance(signature, str) or not re.fullmatch(r"[a-fA-F0-9]{64}", signature):
            return False
        expected = self.sign(
            message_id=message_id, tenant_id=tenant_id,
            event_type=event_type, aggregate_id=aggregate_id,
        )
        return hmac.compare_digest(expected, signature.lower())
