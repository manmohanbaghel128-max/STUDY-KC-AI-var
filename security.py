"""Security helpers: salted PBKDF2 password hashing, HMAC-signed bearer tokens, rate limiting, and upload validation."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Any

try:
    from config import settings as _cfg
except ImportError:
    from .config import settings as _cfg  # type: ignore

PBKDF2_ITERATIONS = 200_000


def hash_password(password: str) -> tuple[str, str]:
    """Returns (salt_b64, hash_b64) using salted PBKDF2-HMAC-SHA256."""
    if not password or len(password) < 6:
        raise ValueError("Password must be at least 6 characters long.")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
    return base64.urlsafe_b64encode(salt).decode("ascii"), base64.urlsafe_b64encode(digest).decode("ascii")


def verify_password(password: str, salt_b64: str, expected_hash_b64: str) -> bool:
    if not password or not salt_b64 or not expected_hash_b64:
        return False
    try:
        salt = base64.urlsafe_b64decode(salt_b64.encode("ascii"))
        expected = base64.urlsafe_b64decode(expected_hash_b64.encode("ascii"))
        computed = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERATIONS)
        return hmac.compare_digest(computed, expected)
    except Exception:
        return False


def _b64u_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    pad = "=" * ((4 - len(data) % 4) % 4)
    return base64.urlsafe_b64decode((data + pad).encode("ascii"))


def create_access_token(user_id: int, email: str = "", ttl_seconds: int | None = None) -> tuple[str, int]:
    """Creates a compact HMAC-SHA256 signed JWT-compatible Bearer token. Returns (token, expires_at_unix)."""
    now = int(time.time())
    ttl = ttl_seconds if ttl_seconds is not None else _cfg.access_token_ttl_seconds
    exp = now + ttl
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {"sub": str(user_id), "email": email, "iat": now, "exp": exp, "jti": secrets.token_hex(12)}
    signing_input = f"{_b64u_encode(json.dumps(header, separators=(',', ':')).encode('utf-8'))}.{_b64u_encode(json.dumps(payload, separators=(',', ':')).encode('utf-8'))}"
    sig = hmac.new(_cfg.jwt_secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
    return f"{signing_input}.{_b64u_encode(sig)}", exp


def verify_access_token(token: str) -> dict[str, Any] | None:
    """Verifies signature and expiration of a Bearer token. Returns payload dict or None."""
    if not token or token.count(".") != 2:
        return None
    parts = token.split(".")
    signing_input = f"{parts[0]}.{parts[1]}"
    try:
        expected_sig = hmac.new(_cfg.jwt_secret.encode("utf-8"), signing_input.encode("ascii"), hashlib.sha256).digest()
        provided_sig = _b64u_decode(parts[2])
        if not hmac.compare_digest(expected_sig, provided_sig):
            return None
        payload = json.loads(_b64u_decode(parts[1]).decode("utf-8"))
        if not isinstance(payload, dict):
            return None
        exp = int(payload.get("exp", 0))
        if exp <= int(time.time()):
            return None
        if not str(payload.get("sub", "")).isdigit():
            return None
        return payload
    except Exception:
        return None


def token_fingerprint(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def detect_image_mime(data: bytes) -> str | None:
    """Validates image magic bytes strictly (no trusting client Content-Type alone)."""
    if len(data) < 12:
        return None
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    if data[4:8] == b"ftyp" and data[8:12] in (b"heic", b"heix", b"hevc", b"mif1", b"msf1"):
        return "image/heic"
    return None


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP/route bucket."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str, limit: int, window_seconds: int = 60) -> tuple[bool, int]:
        """Returns (allowed, retry_after_seconds)."""
        now = time.monotonic()
        cutoff = now - window_seconds
        with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(window_seconds - (now - q[0])))
                return False, retry_after
            q.append(now)
            if len(self._buckets) > 10_000:
                stale = [k for k, v in self._buckets.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    del self._buckets[k]
            return True, 0


rate_limiter = SlidingWindowRateLimiter()
