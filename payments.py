"""Razorpay order creation and server-side HMAC-SHA256 payment/webhook verification."""

from __future__ import annotations

import hashlib
import hmac
import logging
from typing import Any

import httpx

try:
    from config import settings as _cfg
except ImportError:
    from .config import settings as _cfg  # type: ignore

logger = logging.getLogger("study_kc_ai.payments")

RAZORPAY_ORDERS_URL = "https://api.razorpay.com/v1/orders"


class PaymentConfigError(RuntimeError):
    """Raised when Razorpay credentials are missing on the backend."""


class PaymentGatewayError(RuntimeError):
    """Raised when Razorpay returns a non-success response."""


def verify_razorpay_signature(order_id: str, payment_id: str, signature: str, secret: str | None = None) -> bool:
    """Strictly verifies Razorpay checkout signature HMAC_SHA256(order_id|payment_id, key_secret)."""
    key_secret = (secret if secret is not None else _cfg.razorpay_key_secret).strip()
    if not key_secret or not order_id or not payment_id or not signature:
        return False
    message = f"{order_id.strip()}|{payment_id.strip()}".encode("utf-8")
    expected = hmac.new(key_secret.encode("utf-8"), message, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.lower(), signature.strip().lower())


def verify_webhook_signature(raw_body: bytes, signature: str, secret: str | None = None) -> bool:
    """Strictly verifies Razorpay webhook X-Razorpay-Signature header."""
    webhook_secret = (secret if secret is not None else _cfg.razorpay_webhook_secret).strip()
    if not webhook_secret or not raw_body or not signature:
        return False
    expected = hmac.new(webhook_secret.encode("utf-8"), raw_body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected.lower(), signature.strip().lower())


async def create_razorpay_order(user_id: int, receipt: str, amount_inr: int | None = None) -> dict[str, Any]:
    """Creates a genuine Razorpay order via REST API using server-side credentials."""
    if not _cfg.razorpay_configured:
        raise PaymentConfigError(
            "Razorpay credentials (RAZORPAY_KEY_ID and RAZORPAY_KEY_SECRET) are not configured on the backend."
        )
    inr = int(amount_inr if amount_inr is not None else _cfg.subscription_price_inr)
    amount_paise = inr * 100
    payload = {
        "amount": amount_paise,
        "currency": "INR",
        "receipt": receipt[:40],
        "notes": {
            "app": "STUDY KC AI",
            "user_id": str(user_id),
            "plan": "monthly_pro",
        },
    }
    async with httpx.AsyncClient(timeout=20.0) as client:
        resp = await client.post(
            RAZORPAY_ORDERS_URL,
            json=payload,
            auth=(_cfg.razorpay_key_id, _cfg.razorpay_key_secret),
        )
    if resp.status_code not in (200, 201):
        logger.error("Razorpay order creation failed: status=%d", resp.status_code)
        raise PaymentGatewayError(f"Razorpay order creation failed (HTTP {resp.status_code}).")
    data = resp.json()
    return {
        "order_id": str(data.get("id", "")),
        "amount_paise": int(data.get("amount", amount_paise)),
        "amount_inr": inr,
        "currency": str(data.get("currency", "INR")),
        "key_id": _cfg.razorpay_key_id,
        "receipt": receipt,
        "status": str(data.get("status", "created")),
    }
