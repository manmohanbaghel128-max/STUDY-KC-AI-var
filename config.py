"""Centralized environment-driven configuration for STUDY KC AI Backend."""

from __future__ import annotations

import os
import secrets
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BACKEND_DIR = Path(__file__).resolve().parent
DATA_DIR = BACKEND_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
UPLOAD_DIR = BACKEND_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_EPHEMERAL_JWT_SECRET = secrets.token_urlsafe(32)


def get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def get_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = get_env(name)
    try:
        value = int(raw) if raw else default
    except ValueError:
        value = default
    return max(minimum, min(maximum, value))


class Settings:
    """Runtime settings read from environment variables (never hardcoded secrets)."""

    @property
    def database_url(self) -> str:
        url = get_env("DATABASE_URL")
        if url:
            if url.startswith("postgres://"):
                return "postgresql://" + url[len("postgres://") :]
            return url
        return f"sqlite:///{(DATA_DIR / 'study_kc_ai.db').as_posix()}"

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql://") or self.database_url.startswith("postgres://")

    @property
    def sqlite_path(self) -> str:
        url = self.database_url
        if url.startswith("sqlite:///"):
            return url[len("sqlite:///") :]
        return (DATA_DIR / "study_kc_ai.db").as_posix()

    @property
    def jwt_secret(self) -> str:
        return get_env("JWT_SECRET") or _EPHEMERAL_JWT_SECRET

    @property
    def jwt_secret_configured(self) -> bool:
        return bool(get_env("JWT_SECRET"))

    @property
    def access_token_ttl_seconds(self) -> int:
        return get_int_env("ACCESS_TOKEN_TTL_SECONDS", 60 * 60 * 24 * 7, 300, 60 * 60 * 24 * 30)

    @property
    def subscription_price_inr(self) -> int:
        return get_int_env("SUBSCRIPTION_PRICE_INR", 99, 1, 99999)

    @property
    def subscription_duration_days(self) -> int:
        return get_int_env("SUBSCRIPTION_DURATION_DAYS", 30, 1, 365)

    @property
    def free_video_trials_per_24h(self) -> int:
        return get_int_env("FREE_VIDEO_TRIALS_PER_24H", 3, 0, 100)

    @property
    def razorpay_key_id(self) -> str:
        return get_env("RAZORPAY_KEY_ID")

    @property
    def razorpay_key_secret(self) -> str:
        return get_env("RAZORPAY_KEY_SECRET")

    @property
    def razorpay_webhook_secret(self) -> str:
        return get_env("RAZORPAY_WEBHOOK_SECRET")

    @property
    def razorpay_configured(self) -> bool:
        return bool(self.razorpay_key_id and self.razorpay_key_secret)

    @property
    def rate_limit_rpm(self) -> int:
        return get_int_env("RATE_LIMIT_RPM", 120, 10, 10000)

    @property
    def auth_rate_limit_rpm(self) -> int:
        return get_int_env("AUTH_RATE_LIMIT_RPM", 25, 5, 1000)

    @property
    def max_profile_photo_bytes(self) -> int:
        return 5 * 1024 * 1024  # 5 MB

    @property
    def cors_origins(self) -> list[str]:
        raw = get_env("CORS_ORIGINS")
        if not raw:
            return []
        return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip() and origin.strip() != "*"]

    @property
    def app_name(self) -> str:
        return "STUDY KC AI"

    @property
    def teacher_name(self) -> str:
        return "Riya"


settings = Settings()
