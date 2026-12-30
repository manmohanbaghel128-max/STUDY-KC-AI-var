"""Modular FastAPI v3 routes: Auth, Student Profile, 128+ Languages, Trials, Razorpay Payments, History & Subtitles."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

try:
    from config import UPLOAD_DIR, settings
    from languages import LANGUAGE_CATALOGUE, get_language, search_languages
    from payments import (
        PaymentConfigError,
        PaymentGatewayError,
        create_razorpay_order,
        verify_razorpay_signature,
        verify_webhook_signature,
    )
    from security import (
        create_access_token,
        detect_image_mime,
        rate_limiter,
        token_fingerprint,
        verify_access_token,
    )
    from storage import AuthError, DuplicateAccountError, NotFoundError, store
except ImportError:
    from .config import UPLOAD_DIR, settings  # type: ignore
    from .languages import LANGUAGE_CATALOGUE, get_language, search_languages  # type: ignore
    from .payments import (  # type: ignore
        PaymentConfigError,
        PaymentGatewayError,
        create_razorpay_order,
        verify_razorpay_signature,
        verify_webhook_signature,
    )
    from .security import (  # type: ignore
        create_access_token,
        detect_image_mime,
        rate_limiter,
        token_fingerprint,
        verify_access_token,
    )
    from .storage import AuthError, DuplicateAccountError, NotFoundError, store  # type: ignore

router = APIRouter(prefix="/api", tags=["STUDY KC AI v3"])


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(default="", max_length=190)
    mobile_number: str = Field(default="", max_length=24)
    password: str = Field(..., min_length=6, max_length=128)
    college: str = Field(default="", max_length=200)
    course: str = Field(default="B.Tech", max_length=120)
    branch: str = Field(default="Computer Science", max_length=120)
    semester: str = Field(default="Semester 1", max_length=40)


class LoginRequest(BaseModel):
    identifier: str = Field(..., min_length=3, max_length=190)
    password: str = Field(..., min_length=1, max_length=128)


class ProfileUpdateRequest(BaseModel):
    full_name: str | None = Field(default=None, min_length=2, max_length=120)
    college: str | None = Field(default=None, max_length=200)
    course: str | None = Field(default=None, max_length=120)
    branch: str | None = Field(default=None, max_length=120)
    semester: str | None = Field(default=None, max_length=40)
    attendance_percent: float | None = Field(default=None, ge=0.0, le=100.0)


class LanguageSettingsRequest(BaseModel):
    app_language: str | None = Field(default=None, max_length=20)
    ai_response_language: str | None = Field(default=None, max_length=20)
    voice_language: str | None = Field(default=None, max_length=20)
    video_voice_language: str | None = Field(default=None, max_length=20)
    subtitle_language: str | None = Field(default=None, max_length=20)
    auto_detect_language: bool | None = None
    use_one_language_everywhere: bool | None = None
    device_locale_confirmed: bool | None = None


class NoteCreateRequest(BaseModel):
    subject: str = Field(default="General", max_length=120)
    title: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=10000)
    language_code: str = Field(default="en-IN", max_length=20)


class PaymentVerifyRequest(BaseModel):
    razorpay_order_id: str = Field(..., min_length=4, max_length=120)
    razorpay_payment_id: str = Field(..., min_length=4, max_length=120)
    razorpay_signature: str = Field(..., min_length=16, max_length=256)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _enforce_rate_limit(request: Request, bucket: str, limit: int) -> None:
    ip = _client_ip(request)
    allowed, retry_after = rate_limiter.allow(f"{bucket}:{ip}", limit=limit, window_seconds=60)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded. Please retry in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)},
        )


def get_current_user(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Authentication required (Bearer token missing).")
    token = authorization.split(" ", 1)[1].strip()
    payload = verify_access_token(token)
    if payload is None:
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    if store.is_token_revoked(token_fingerprint(token)):
        raise HTTPException(status_code=401, detail="Session token has been logged out.")
    user = store.get_user(int(payload["sub"]))
    if user is None:
        raise HTTPException(status_code=401, detail="Account no longer exists.")
    user["_raw_token"] = token
    user["_token_exp"] = int(payload["exp"])
    return user


# ----------------------------------------------------------------------
# Auth Endpoints
# ----------------------------------------------------------------------
@router.post("/auth/register", status_code=201)
async def register(req: RegisterRequest, request: Request) -> dict[str, Any]:
    _enforce_rate_limit(request, "auth", settings.auth_rate_limit_rpm)
    try:
        user = store.register_user(
            full_name=req.full_name,
            password=req.password,
            email=req.email,
            mobile_number=req.mobile_number,
            college=req.college,
            course=req.course,
            branch=req.branch,
            semester=req.semester,
        )
    except DuplicateAccountError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    token, exp = create_access_token(user["id"], user.get("email", ""))
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": exp,
        "user": user,
        "languages": store.get_language_preferences(user["id"]),
        "trials": store.get_trial_and_subscription_status(user["id"]),
    }


@router.post("/auth/login")
async def login(req: LoginRequest, request: Request) -> dict[str, Any]:
    _enforce_rate_limit(request, "auth", settings.auth_rate_limit_rpm)
    try:
        user = store.authenticate_user(identifier=req.identifier, password=req.password)
    except AuthError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc

    token, exp = create_access_token(user["id"], user.get("email", ""))
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": exp,
        "user": user,
        "languages": store.get_language_preferences(user["id"]),
        "trials": store.get_trial_and_subscription_status(user["id"]),
    }


@router.post("/auth/logout")
async def logout(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    store.revoke_token(token_fingerprint(current["_raw_token"]), current["_token_exp"])
    return {"status": "logged_out"}


@router.get("/auth/me")
async def me(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    uid = int(current["id"])
    clean_user = {k: v for k, v in current.items() if not k.startswith("_")}
    return {
        "user": clean_user,
        "languages": store.get_language_preferences(uid),
        "trials": store.get_trial_and_subscription_status(uid),
    }


# ----------------------------------------------------------------------
# Student Profile, Photo, Notes & History
# ----------------------------------------------------------------------
@router.get("/profile")
async def get_profile(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    uid = int(current["id"])
    clean_user = {k: v for k, v in current.items() if not k.startswith("_")}
    return {
        "profile": clean_user,
        "language_settings": store.get_language_preferences(uid),
        "trials": store.get_trial_and_subscription_status(uid),
        "notes_count": len(store.list_notes(uid)),
        "videos_count": len(store.list_video_history(uid)),
    }


@router.put("/profile")
async def update_profile(req: ProfileUpdateRequest, current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    updated = store.update_profile(int(current["id"]), req.model_dump(exclude_none=True))
    return {"profile": updated}


@router.post("/profile/photo")
async def upload_profile_photo(
    photo: UploadFile = File(...),
    current: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    data = await photo.read(settings.max_profile_photo_bytes + 1)
    if len(data) > settings.max_profile_photo_bytes:
        raise HTTPException(status_code=413, detail="Profile photo exceeds 5 MB limit.")
    mime = detect_image_mime(data)
    if mime not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=400, detail="Unsupported image format. Upload JPEG, PNG, or WebP.")
    ext = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[mime]
    filename = f"avatar_{current['id']}_{uuid.uuid4().hex[:12]}{ext}"
    target = (UPLOAD_DIR / filename).resolve()
    if UPLOAD_DIR.resolve() not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid upload path.")
    target.write_bytes(data)
    url = f"/api/profile/photo/{filename}"
    updated = store.update_profile(int(current["id"]), {"profile_photo_url": url})
    return {"profile_photo_url": url, "profile": updated}


@router.get("/profile/photo/{filename}")
async def get_profile_photo(filename: str) -> FileResponse:
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = (UPLOAD_DIR / filename).resolve()
    if UPLOAD_DIR.resolve() not in target.parents or not target.is_file():
        raise HTTPException(status_code=404, detail="Profile photo not found.")
    return FileResponse(target)


@router.get("/profile/notes")
async def get_notes(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"notes": store.list_notes(int(current["id"]))}


@router.post("/profile/notes", status_code=201)
async def add_note(req: NoteCreateRequest, current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    note = store.create_note(int(current["id"]), req.subject, req.title, req.content, req.language_code)
    return {"note": note}


@router.delete("/profile/notes/{note_id}")
async def remove_note(note_id: int, current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    try:
        store.delete_note(int(current["id"]), note_id)
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"deleted": True, "id": note_id}


@router.get("/profile/history")
async def get_history(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    uid = int(current["id"])
    return {
        "chat_history": store.get_chat_history(uid, limit=100),
        "video_history": store.list_video_history(uid, limit=50),
    }


# ----------------------------------------------------------------------
# 128+ Searchable Language Catalogue & Independent Settings
# ----------------------------------------------------------------------
@router.get("/languages")
async def list_languages(
    q: str = Query(default="", max_length=80),
    limit: int = Query(default=200, ge=1, le=300),
) -> dict[str, Any]:
    items = search_languages(q, limit=limit)
    return {
        "total_catalogue": len(LANGUAGE_CATALOGUE),
        "count": len(items),
        "languages": items,
    }


@router.get("/languages/{code}")
async def language_detail(code: str) -> dict[str, Any]:
    entry = get_language(code)
    if entry is None:
        raise HTTPException(status_code=404, detail="Language code not found in catalogue.")
    return entry.to_dict()


@router.get("/settings/languages")
async def get_language_settings(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return store.get_language_preferences(int(current["id"]))


@router.put("/settings/languages")
async def save_language_settings(req: LanguageSettingsRequest, current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    updated = store.update_language_preferences(int(current["id"]), req.model_dump(exclude_none=True))
    return updated


# ----------------------------------------------------------------------
# Free Video Trials (3/24h rolling) & Video History
# ----------------------------------------------------------------------
@router.get("/trials/status")
async def trials_status(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return store.get_trial_and_subscription_status(int(current["id"]))


@router.get("/videos/history")
async def video_history(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {
        "videos": store.list_video_history(int(current["id"]), limit=50),
        "trials": store.get_trial_and_subscription_status(int(current["id"])),
    }


# ----------------------------------------------------------------------
# Subscription & Razorpay (Server-Side Verified Only!)
# ----------------------------------------------------------------------
@router.get("/subscription/status")
async def subscription_status(current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    data = store.get_trial_and_subscription_status(int(current["id"]))
    data["razorpay_configured"] = settings.razorpay_configured
    data["duration_days"] = settings.subscription_duration_days
    return data


@router.post("/payments/create-order")
async def create_order(request: Request, current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    _enforce_rate_limit(request, "payments", 15)
    uid = int(current["id"])
    receipt = f"skc_{uid}_{uuid.uuid4().hex[:10]}"
    try:
        order = await create_razorpay_order(uid, receipt=receipt, amount_inr=settings.subscription_price_inr)
    except PaymentConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except PaymentGatewayError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    store.create_payment_order_record(
        order_id=order["order_id"],
        user_id=uid,
        receipt=receipt,
        amount_inr=order["amount_inr"],
        amount_paise=order["amount_paise"],
        currency=order["currency"],
    )
    return order


@router.post("/payments/verify")
async def verify_payment(req: PaymentVerifyRequest, current: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    if not settings.razorpay_configured:
        raise HTTPException(status_code=503, detail="Razorpay is not configured on this server.")
    if not verify_razorpay_signature(req.razorpay_order_id, req.razorpay_payment_id, req.razorpay_signature):
        raise HTTPException(status_code=400, detail="Payment signature verification failed. Subscription was NOT activated.")
    try:
        status = store.activate_subscription_from_verified_payment(
            user_id=int(current["id"]),
            order_id=req.razorpay_order_id,
            payment_id=req.razorpay_payment_id,
        )
    except NotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {
        "verified": True,
        "message": "Payment verified and subscription activated.",
        "subscription": status,
    }


@router.post("/payments/webhook")
async def razorpay_webhook(request: Request) -> dict[str, Any]:
    raw_body = await request.body()
    sig = request.headers.get("X-Razorpay-Signature", "")
    if not settings.razorpay_webhook_secret:
        raise HTTPException(status_code=503, detail="RAZORPAY_WEBHOOK_SECRET is not configured.")
    if not verify_webhook_signature(raw_body, sig):
        raise HTTPException(status_code=400, detail="Invalid Razorpay webhook signature.")
    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON webhook body.") from exc

    event = str(payload.get("event", ""))
    if event in {"payment.captured", "order.paid"}:
        entity = payload.get("payload", {}).get("payment", {}).get("entity", {})
        order_id = str(entity.get("order_id", "")).strip()
        payment_id = str(entity.get("id", "")).strip()
        if order_id and payment_id:
            owner_id = store.get_payment_order_user(order_id)
            if owner_id is not None:
                store.activate_subscription_from_verified_payment(
                    user_id=owner_id,
                    order_id=order_id,
                    payment_id=payment_id,
                )
    return {"received": True, "event": event}
