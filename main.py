"""
STUDY KC AI — Python FastAPI Backend

Endpoints:
- GET  /
- GET  /health
- POST /ai-teacher
- POST /ask-photo
- POST /generate-lesson
- POST /generate-teacher-video
- GET  /video-status/{job_id}
- POST /generate-classroom-video
- GET  /classroom-video-status/{job_id}
- GET  /videos/{job_id}
- HEAD /videos/{job_id}

No sample answers or fake video URLs are ever returned. Missing API keys,
missing FFmpeg, or upstream failures return explicit HTTP 503/502/429/404 JSON.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import re
import time
from typing import Any, Literal

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

import uuid
from fastapi import Header

try:
    from classroom_video import (
        check_classroom_video_readiness,
        get_classroom_video_job,
        get_final_video_file,
        get_subtitle_file,
        is_valid_job_id,
        start_classroom_video_job,
    )
    from config import settings as v3_settings
    from languages import LANGUAGE_CATALOGUE
    from routes_v3 import router as v3_router
    from security import rate_limiter, token_fingerprint, verify_access_token
    from storage import store as db_store
except ImportError:
    from .classroom_video import (
        check_classroom_video_readiness,
        get_classroom_video_job,
        get_final_video_file,
        get_subtitle_file,
        is_valid_job_id,
        start_classroom_video_job,
    )
    from .config import settings as v3_settings  # type: ignore
    from .languages import LANGUAGE_CATALOGUE  # type: ignore
    from .routes_v3 import router as v3_router  # type: ignore
    from .security import rate_limiter, token_fingerprint, verify_access_token  # type: ignore
    from .storage import store as db_store  # type: ignore

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s %(name)s - %(message)s",
)
logger = logging.getLogger("study_kc_ai.main")

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
UPLOAD_CHUNK_BYTES = 64 * 1024  # 64 KB streaming read cap
ALLOWED_IMAGE_MIMES = frozenset({"image/jpeg", "image/png", "image/webp", "image/gif", "image/heic", "image/heif"})


def _get_env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _sanitize_error(message: Any, max_len: int = 380) -> str:
    """Prevents leaking API keys, auth tokens, or huge upstream bodies to clients/logs."""
    text = str(message or "").strip()
    if not text:
        return "Unexpected error"
    for env_name in (
        "GEMINI_API_KEY",
        "RUNWAY_API_KEY",
        "ELEVENLABS_API_KEY",
        "OPENAI_API_KEY",
        "DID_API_KEY",
        "HEYGEN_API_KEY",
        "JWT_SECRET",
        "RAZORPAY_KEY_SECRET",
        "RAZORPAY_WEBHOOK_SECRET",
        "DATABASE_URL",
    ):
        val = _get_env(env_name)
        if val and len(val) >= 6:
            text = text.replace(val, "[REDACTED]")
    text = re.sub(r"(?i)(bearer|basic|xi-api-key|x-api-key)\s*[:=]?\s*[A-Za-z0-9._\-+/=]{8,}", r"\1 [REDACTED]", text)
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED]", text)
    text = re.sub(r"\bsk-[0-9A-Za-z_\-]{16,}\b", "[REDACTED]", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def _is_transient_gemini_error(exc: Exception) -> bool:
    """Returns True for retryable overload, quota burst, or transient network/5xx errors."""
    msg = str(exc or "").lower()
    markers = (
        "503",
        "unavailable",
        "overloaded",
        "high demand",
        "try again later",
        "429",
        "resource_exhausted",
        "rate limit",
        "too many requests",
        "500",
        "502",
        "504",
        "deadline_exceeded",
        "timeout",
        "timed out",
        "connection reset",
        "temporarily unavailable",
    )
    return any(m in msg for m in markers)


def _call_gemini_with_retry(
    fn: Any,
    *,
    label: str = "Gemini API",
    max_retries: int = 3,
    base_delay: float = 1.5,
) -> Any:
    """Calls a synchronous Gemini SDK operation with bounded exponential backoff + jitter."""
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_transient_gemini_error(exc):
                raise
            delay = min(12.0, base_delay * (2 ** attempt)) + random.uniform(0.0, 0.5)
            logger.warning(
                "%s transient error (attempt %d/%d); retrying in %.1fs: %s",
                label,
                attempt + 1,
                max_retries + 1,
                delay,
                _sanitize_error(exc),
            )
            time.sleep(delay)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{label} failed unexpectedly after retries.")


def _raise_gemini_error(context_label: str, exc: Exception) -> None:
    safe_msg = _sanitize_error(exc)
    lower = safe_msg.lower()
    if any(m in lower for m in ("api_key_invalid", "invalid api key", "api key not valid", "401", "unauthenticated")):
        logger.error("%s invalid API key: %s", context_label, safe_msg)
        raise HTTPException(
            status_code=401,
            detail="Invalid GEMINI_API_KEY on the server. Update the key in Render environment variables or backend/.env.",
        ) from exc
    if any(m in lower for m in ("403", "permission_denied", "billing", "access denied")):
        logger.error("%s permission/billing error: %s", context_label, safe_msg)
        raise HTTPException(
            status_code=403,
            detail=f"{context_label}: Access denied or billing required for this Gemini API key/model. ({safe_msg})",
        ) from exc
    if any(m in lower for m in ("404", "not_found", "is not found", "not supported for")):
        logger.error("%s model not found: %s", context_label, safe_msg)
        raise HTTPException(
            status_code=404,
            detail=f"{context_label}: Requested AI model was not found or is discontinued on Gemini Developer API. Check GEMINI_MODEL/VEO_MODEL configuration. ({safe_msg})",
        ) from exc
    if any(m in lower for m in ("429", "resource_exhausted", "quota", "rate limit", "too many requests")):
        logger.warning("%s rate limited: %s", context_label, safe_msg)
        raise HTTPException(
            status_code=429,
            detail=f"{context_label}: API quota or rate limit reached. Please wait a moment and retry.",
        ) from exc
    if any(m in lower for m in ("503", "unavailable", "overloaded", "high demand")):
        logger.warning("%s temporarily unavailable: %s", context_label, safe_msg)
        raise HTTPException(
            status_code=503,
            detail=f"{context_label}: The AI model is temporarily experiencing high demand (503 UNAVAILABLE). Please retry in a few seconds.",
        ) from exc
    if any(m in lower for m in ("deadline_exceeded", "timeout", "timed out")):
        logger.warning("%s timed out: %s", context_label, safe_msg)
        raise HTTPException(
            status_code=504,
            detail=f"{context_label}: Request timed out waiting for Gemini AI. Please retry.",
        ) from exc
    logger.error("%s failed: %s", context_label, safe_msg)
    raise HTTPException(status_code=502, detail=f"{context_label}: {safe_msg}") from exc


app = FastAPI(title="STUDY KC AI Backend", version="3.0.0")
_allowed_origins = v3_settings.cors_origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins if _allowed_origins else ["*"],
    allow_credentials=bool(_allowed_origins),
    allow_methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Razorpay-Signature"],
)
app.include_router(v3_router)


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.exception("Unhandled error on %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": f"Internal server error on {request.url.path}: {type(exc).__name__}"},
    )


class HistoryTurn(BaseModel):
    role: str = Field(default="user")
    content: str = Field(default="")


class TeacherRequest(BaseModel):
    question: str = Field(default="")
    message: str = Field(default="")
    subject: str = Field(default="General")
    language: str = Field(default="AUTO")
    mode: str = Field(default="concise_chatbot")
    context: str = Field(default="")
    instruction: str = Field(default="")
    history: list[HistoryTurn] = Field(default_factory=list)


class LessonRequest(BaseModel):
    question: str
    subject: str = Field(default="General")
    language: str = Field(default="AUTO")


class VideoGenerationRequest(BaseModel):
    topic: str = Field(default="Study KC AI Lesson")
    narration: str
    language: str = Field(default="hi-IN")
    voice_gender: Literal["female"] = "female"


class ClassroomVideoRequest(BaseModel):
    question: str
    subject: str = Field(default="General")
    chapter: str = Field(default="")
    instructions: str = Field(default="")
    language: str = Field(default="hi-IN")
    subtitle_language: str = Field(default="")
    max_scenes: int = Field(default=3, ge=1, le=6)


def _get_gemini_client() -> tuple[genai.Client, str]:
    api_key = _get_env("GEMINI_API_KEY")
    model = _get_env("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash"
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is missing on the FastAPI server. Configure it in Render environment variables or backend/.env.",
        )
    return genai.Client(api_key=api_key), model


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise HTTPException(
            status_code=502,
            detail="Gemini did not return valid JSON.",
        )
    try:
        parsed = json.loads(cleaned[start : end + 1])
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Failed to parse Gemini JSON response: {exc.msg}",
        ) from exc
    if not isinstance(parsed, dict):
        raise HTTPException(status_code=502, detail="Gemini JSON payload must be an object.")
    return parsed


def _video_provider_ready() -> tuple[str | None, str]:
    video_provider = _get_env("VIDEO_PROVIDER").lower()
    did_key = _get_env("DID_API_KEY")
    did_image = _get_env("DID_SOURCE_IMAGE_URL")
    heygen_key = _get_env("HEYGEN_API_KEY")
    heygen_avatar = _get_env("HEYGEN_AVATAR_ID")

    provider = video_provider
    if not provider:
        if did_key and did_image:
            provider = "did"
        elif heygen_key and heygen_avatar:
            provider = "heygen"
        else:
            return (
                None,
                "AI avatar video provider is not configured. Set VIDEO_PROVIDER=did with DID_API_KEY & DID_SOURCE_IMAGE_URL, or VIDEO_PROVIDER=heygen with HEYGEN_API_KEY & HEYGEN_AVATAR_ID.",
            )

    if provider == "did":
        if not did_key or not did_image:
            return (None, "D-ID selected, but DID_API_KEY or DID_SOURCE_IMAGE_URL is missing.")
        return ("did", "D-ID configured")

    if provider == "heygen":
        if not heygen_key or not heygen_avatar:
            return (None, "HeyGen selected, but HEYGEN_API_KEY or HEYGEN_AVATAR_ID is missing.")
        return ("heygen", "HeyGen configured")

    return (None, f"Unsupported VIDEO_PROVIDER='{provider}'. Use 'did' or 'heygen'.")


@app.get("/")
async def root() -> dict[str, Any]:
    return {
        "service": "STUDY KC AI Backend",
        "version": app.version,
        "status": "ok",
        "health": "/health",
        "endpoints": [
            "GET /health",
            "POST /ai-teacher",
            "POST /ask-photo",
            "POST /generate-lesson",
            "POST /generate-teacher-video",
            "GET /video-status/{job_id}",
            "POST /generate-classroom-video",
            "GET /classroom-video-status/{job_id}",
            "GET /videos/{job_id}",
            "HEAD /videos/{job_id}",
        ],
    }


@app.get("/health")
async def health() -> dict[str, Any]:
    provider, detail = _video_provider_ready()
    classroom = check_classroom_video_readiness()
    return {
        "status": "ok",
        "service": "STUDY KC AI Backend",
        "version": app.version,
        "gemini_configured": bool(_get_env("GEMINI_API_KEY")),
        "gemini_model": _get_env("GEMINI_MODEL", "gemini-2.5-flash") or "gemini-2.5-flash",
        "video_provider": provider,
        "video_configured": provider is not None,
        "video_status_note": detail,
        "classroom_video_configured": classroom["configured"],
        "classroom_video_provider": classroom["provider"],
        "classroom_video_model": classroom.get("veo_model") or classroom.get("runway_model"),
        "classroom_video_note": classroom["note"],
        "blackboard_overlay_ready": classroom.get("overlay_ready", False),
        "tts_provider": classroom["tts_provider"],
        "tts_ready": classroom["tts_ready"],
        "tts_note": classroom["tts_note"],
        "ffmpeg_available": classroom["ffmpeg_available"],
        "ffprobe_available": classroom["ffprobe_available"],
        "teacher_reference_configured": classroom["teacher_reference_configured"],
        "teacher_name": v3_settings.teacher_name,
        "database_backend": db_store.backend_name,
        "language_catalogue_count": len(LANGUAGE_CATALOGUE),
        "razorpay_configured": v3_settings.razorpay_configured,
        "subscription_price_inr": v3_settings.subscription_price_inr,
        "free_video_trials_per_24h": v3_settings.free_video_trials_per_24h,
        "active_video_jobs": classroom["active_jobs"],
        "max_concurrent_video_jobs": classroom["max_concurrent_jobs"],
        "supported_languages": list(_SUPPORTED_LANGUAGES.keys()),
        "endpoints": [
            "/health",
            "/ai-teacher",
            "/ask-photo",
            "/api/photo/solve",
            "/generate-lesson",
            "/generate-teacher-video",
            "/video-status/{job_id}",
            "/generate-classroom-video",
            "/classroom-video-status/{job_id}",
            "/videos/{job_id}",
            "/videos/{job_id}/subtitles.srt",
            "/api/auth/register",
            "/api/auth/login",
            "/api/profile",
            "/api/languages",
            "/api/settings/languages",
            "/api/trials/status",
            "/api/subscription/status",
            "/api/payments/create-order",
            "/api/payments/verify",
        ],
    }


def _optional_authenticated_user_id(authorization: str | None) -> int | None:
    if not authorization or not authorization.lower().startswith("bearer "):
        return None
    token = authorization.split(" ", 1)[1].strip()
    payload = verify_access_token(token)
    if payload is None or db_store.is_token_revoked(token_fingerprint(token)):
        raise HTTPException(status_code=401, detail="Invalid or expired session token.")
    return int(payload["sub"])


@app.post("/generate-classroom-video")
async def generate_classroom_video(
    req: ClassroomVideoRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    ok, retry_after = rate_limiter.allow(f"video:{client_ip}", limit=20, window_seconds=60)
    if not ok:
        raise HTTPException(status_code=429, detail=f"Too many video requests. Retry in {retry_after}s.")

    user_id = _optional_authenticated_user_id(authorization)
    if user_id is not None:
        entitlement = db_store.get_trial_and_subscription_status(user_id)
        if not entitlement["can_generate_video"]:
            raise HTTPException(
                status_code=402,
                detail=(
                    f"Free 24-hour video limit reached ({entitlement['trial_limit_per_24h']}/24h). "
                    f"Subscribe for ₹{entitlement['subscription_price_inr']}/month to continue generating AI Teacher Riya videos."
                ),
            )

    job_id = uuid.uuid4().hex
    sub_lang = (req.subtitle_language or req.language or "en-IN").strip()

    def _on_completed(jid: str, video_url: str, sub_url: str) -> None:
        if user_id is not None:
            db_store.mark_video_completed(jid, video_url, sub_url)

    def _on_failed(jid: str, err: str) -> None:
        if user_id is not None:
            db_store.mark_video_failed(jid, err)

    job = start_classroom_video_job(
        question=req.question,
        subject=req.subject,
        language=req.language,
        max_scenes=req.max_scenes,
        subtitle_language=sub_lang,
        job_id_override=job_id,
        on_completed=_on_completed if user_id is not None else None,
        on_failed=_on_failed if user_id is not None else None,
    )
    if user_id is not None:
        db_store.record_video_started(
            job_id=job.job_id,
            user_id=user_id,
            subject=req.subject,
            chapter=req.chapter,
            topic=req.question[:250],
            instructions=req.instructions,
            voice_language=req.language,
            subtitle_language=sub_lang,
            provider=job.provider,
        )
    out = job.public_dict()
    out["subtitle_url"] = f"/videos/{job.job_id}/subtitles.srt"
    if user_id is not None:
        out["trials"] = db_store.get_trial_and_subscription_status(user_id)
    return out


@app.get("/classroom-video-status/{job_id}")
async def classroom_video_status(job_id: str) -> dict[str, Any]:
    out = get_classroom_video_job(job_id).public_dict()
    out["subtitle_url"] = f"/videos/{job_id}/subtitles.srt"
    return out


@app.get("/videos/{job_id}")
async def serve_generated_video(job_id: str) -> FileResponse:
    video_path = get_final_video_file(job_id)
    return FileResponse(
        path=video_path,
        media_type="video/mp4",
        filename=f"study_kc_ai_{job_id}.mp4",
        headers={"Accept-Ranges": "bytes"},
    )


@app.get("/videos/{job_id}/subtitles.srt")
async def serve_video_subtitles(job_id: str) -> FileResponse:
    srt_path = get_subtitle_file(job_id)
    return FileResponse(
        path=srt_path,
        media_type="application/x-subrip; charset=utf-8",
        filename=f"study_kc_ai_{job_id}.srt",
    )


@app.head("/videos/{job_id}")
async def head_generated_video(job_id: str) -> Response:
    video_path = get_final_video_file(job_id)
    return Response(
        status_code=200,
        media_type="video/mp4",
        headers={
            "Content-Length": str(video_path.stat().st_size),
            "Accept-Ranges": "bytes",
        },
    )


STUDY_KC_CHATBOT_RULES = """
You are Study KC AI — a friendly, intelligent, multilingual personal AI assistant and tutor.
You MUST answer ANY question the user asks, with NO subject restrictions:
- General knowledge, everyday conversation, advice, writing, summaries, translations, study timetables, revision plans, quizzes, practice questions
- Education & academic subjects: Mathematics, Physics, Chemistry, Biology, English, Hindi, Punjabi, Sanskrit, Urdu, History, Geography, Economics, Electrical Engineering, Computer Science, Programming, Technology, Science, and more.
- NEVER force or redirect users toward Computer Science. Answer the exact topic the user asked about.

Smart assistant & honesty rules:
- Start directly with the helpful answer. No filler like "Sure!", "Great question!", or repeating the entire question.
- Keep answers clear and concise by default. Provide detailed step-by-step explanations whenever the user asks for detail, steps, examples, or deep explanation.
- If a user request is genuinely ambiguous or missing critical values (e.g., an incomplete problem), ask one concise clarifying question instead of guessing.
- Never claim you performed an action you cannot execute (such as opening apps, sending messages, or creating video files directly from text chat). If the user asks to generate a classroom video, explain honestly that they can tap the AI Video Classroom screen in the app.
- For mathematical or numerical problems: show the key formula(s) in `formula`, clean line-by-line calculation steps in `calculations`, and the exact final result in `final_answer`.
- Maintain conversation continuity and preserve the user's selected/requested language throughout the conversation until the user asks to switch languages.
- Do NOT use decorative stars, raw Markdown, or raw LaTeX syntax (no $, $$, ###, **, \\frac, \\times, \\sqrt, \\text{}). Use clean readable Unicode math symbols (×, ÷, ±, √, ≤, ≥, ≠, ≈, π, θ, °, ², ³) and plain readable fractions (a/b or (a + b) / c).
""".strip()

# Canonical code -> (display_name, script_instruction, bcp47_tag)
_SUPPORTED_LANGUAGES: dict[str, tuple[str, str, str]] = {
    "EN": ("English", "clear English", "en-IN"),
    "HI": ("Hindi", "natural Hindi in Devanagari script (हिंदी)", "hi-IN"),
    "HINGLISH": ("Hinglish", "easy Hinglish/Hindi matching the user's conversational style", "hi-IN"),
    "EN_HI": ("English + Hindi", "concise English and natural Hindi (Devanagari)", "en-IN"),
    "PA": ("Punjabi", "natural Punjabi in Gurmukhi script (ਪੰਜਾਬੀ)", "pa-IN"),
    "SA": ("Sanskrit", "clear Sanskrit in Devanagari script (संस्कृतम्) with brief meaning if helpful", "sa-IN"),
    "UR": ("Urdu", "natural Urdu in Perso-Arabic script (اردو)", "ur-PK"),
    "BN": ("Bengali", "natural Bengali in Bengali script (বাংলা)", "bn-IN"),
    "MR": ("Marathi", "natural Marathi in Devanagari script (मराठी)", "mr-IN"),
    "GU": ("Gujarati", "natural Gujarati in Gujarati script (ગુજરાતી)", "gu-IN"),
    "TA": ("Tamil", "natural Tamil in Tamil script (தமிழ்)", "ta-IN"),
    "TE": ("Telugu", "natural Telugu in Telugu script (తెలుగు)", "te-IN"),
    "KN": ("Kannada", "natural Kannada in Kannada script (ಕನ್ನಡ)", "kn-IN"),
    "ML": ("Malayalam", "natural Malayalam in Malayalam script (മലയാളം)", "ml-IN"),
    "OR": ("Odia", "natural Odia in Odia script (ଓଡ଼ିଆ)", "or-IN"),
    "AS": ("Assamese", "natural Assamese in Assamese script (অসমীয়া)", "as-IN"),
    "NE": ("Nepali", "natural Nepali in Devanagari script (नेपाली)", "ne-NP"),
    "FR": ("French", "natural French (français)", "fr-FR"),
    "DE": ("German", "natural German (Deutsch)", "de-DE"),
    "ES": ("Spanish", "natural Spanish (español)", "es-ES"),
    "AR": ("Arabic", "natural Modern Standard Arabic (العربية)", "ar-SA"),
    "ZH": ("Chinese", "natural Simplified Chinese (简体中文)", "zh-CN"),
    "JA": ("Japanese", "natural Japanese (日本語)", "ja-JP"),
}

_LANG_ALIASES: dict[str, str] = {
    "en": "EN", "en-in": "EN", "en_in": "EN", "en-us": "EN", "en_us": "EN", "en-gb": "EN", "english": "EN",
    "hi": "HI", "hi-in": "HI", "hi_in": "HI", "hindi": "HI",
    "hinglish": "HINGLISH",
    "en_hi": "EN_HI", "en-hi": "EN_HI", "bilingual": "EN_HI", "both": "EN_HI",
    "pa": "PA", "pa-in": "PA", "pa_in": "PA", "punjabi": "PA", "panjabi": "PA", "gurmukhi": "PA",
    "sa": "SA", "sa-in": "SA", "sa_in": "SA", "sanskrit": "SA",
    "ur": "UR", "ur-pk": "UR", "ur_pk": "UR", "ur-in": "UR", "ur_in": "UR", "urdu": "UR",
    "bn": "BN", "bn-in": "BN", "bn_in": "BN", "bn-bd": "BN", "bengali": "BN", "bangla": "BN",
    "mr": "MR", "mr-in": "MR", "mr_in": "MR", "marathi": "MR",
    "gu": "GU", "gu-in": "GU", "gu_in": "GU", "gujarati": "GU",
    "ta": "TA", "ta-in": "TA", "ta_in": "TA", "tamil": "TA",
    "te": "TE", "te-in": "TE", "te_in": "TE", "telugu": "TE",
    "kn": "KN", "kn-in": "KN", "kn_in": "KN", "kannada": "KN",
    "ml": "ML", "ml-in": "ML", "ml_in": "ML", "malayalam": "ML",
    "or": "OR", "or-in": "OR", "or_in": "OR", "odia": "OR", "oriya": "OR",
    "as": "AS", "as-in": "AS", "as_in": "AS", "assamese": "AS",
    "ne": "NE", "ne-np": "NE", "ne_np": "NE", "ne-in": "NE", "nepali": "NE",
    "fr": "FR", "fr-fr": "FR", "fr_fr": "FR", "french": "FR", "francais": "FR", "français": "FR",
    "de": "DE", "de-de": "DE", "de_de": "DE", "german": "DE", "deutsch": "DE",
    "es": "ES", "es-es": "ES", "es_es": "ES", "es-mx": "ES", "spanish": "ES", "espanol": "ES", "español": "ES",
    "ar": "AR", "ar-sa": "AR", "ar_sa": "AR", "arabic": "AR",
    "zh": "ZH", "zh-cn": "ZH", "zh_cn": "ZH", "zh-hans": "ZH", "chinese": "ZH", "mandarin": "ZH",
    "ja": "JA", "ja-jp": "JA", "ja_jp": "JA", "japanese": "JA",
}

_HINGLISH_MARKERS = re.compile(
    r"\b(?:kya|hai|hain|kaise|kaisa|kaisi|samjhao|samjha|batao|bata|mein|me|nahi|mujhe|aap|tum|chahiye|kyun|kyu|kaun|kaha|kahan|kitna|kitne|ka|ki|ke|aur|ya|liye|karo|kare|hota|hoti|hote|wala|wali|sawal|jawab|ganit|padhai|hindi|english)\b",
    re.IGNORECASE,
)

# Explicit language request patterns ordered with bilingual first.
_EXPLICIT_BOTH_RE = re.compile(
    r"\b(?:both english and hindi|hindi and english|bilingual|in both languages|en\s*&\s*hi)\b",
    re.IGNORECASE,
)

_EXPLICIT_LANGUAGE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("PA", re.compile(r"\b(?:in|into|to|language)\s+(?:punjabi|panjabi|gurmukhi)\b|\b(?:punjabi|panjabi)\s+(?:mein|me|mai|vich|language|only)\b|ਪੰਜਾਬੀ\s*ਵਿੱਚ|पंजाबी\s*में", re.IGNORECASE)),
    ("SA", re.compile(r"\b(?:in|into|to)\s+sanskrit\b|\bsanskrit\s+(?:mein|me|mai|language|only)\b|संस्कृत\s*में|संस्कृतेन", re.IGNORECASE)),
    ("UR", re.compile(r"\b(?:in|into|to)\s+urdu\b|\burdu\s+(?:mein|me|mai|language|only)\b|اردو\s*میں|उर्दू\s*में", re.IGNORECASE)),
    ("BN", re.compile(r"\b(?:in|into|to)\s+(?:bengali|bangla)\b|\b(?:bengali|bangla)\s+(?:mein|me|mai|language|only)\b|বাংলায়|বাংলায়|বাংলা\s*ভাষায়|बंगाली\s*में", re.IGNORECASE)),
    ("MR", re.compile(r"\b(?:in|into|to)\s+marathi\b|\bmarathi\s+(?:mein|me|mai|language|only)\b|मराठीत|मराठी\s*मध्ये|मराठी\s*में", re.IGNORECASE)),
    ("GU", re.compile(r"\b(?:in|into|to)\s+gujarati\b|\bgujarati\s+(?:mein|me|mai|language|only)\b|ગુજરાતીમાં|गुजराती\s*में", re.IGNORECASE)),
    ("TA", re.compile(r"\b(?:in|into|to)\s+tamil\b|\btamil\s+(?:mein|me|mai|language|only)\b|தமிழில்|तमिल\s*में", re.IGNORECASE)),
    ("TE", re.compile(r"\b(?:in|into|to)\s+telugu\b|\btelugu\s+(?:mein|me|mai|language|only)\b|తెలుగులో|तेलुगु\s*में|तेलुगू\s*में", re.IGNORECASE)),
    ("KN", re.compile(r"\b(?:in|into|to)\s+kannada\b|\bkannada\s+(?:mein|me|mai|language|only)\b|ಕನ್ನಡದಲ್ಲಿ|कन्नड़\s*में", re.IGNORECASE)),
    ("ML", re.compile(r"\b(?:in|into|to)\s+malayalam\b|\bmalayalam\s+(?:mein|me|mai|language|only)\b|മലയാളത്തിൽ|मलयालम\s*में", re.IGNORECASE)),
    ("OR", re.compile(r"\b(?:in|into|to)\s+(?:odia|oriya)\b|\b(?:odia|oriya)\s+(?:mein|me|mai|language|only)\b|ଓଡ଼ିଆରେ|ओडिया\s*में|उड़िया\s*में", re.IGNORECASE)),
    ("AS", re.compile(r"\b(?:in|into|to)\s+assamese\b|\bassamese\s+(?:mein|me|mai|language|only)\b|অসমীয়াত|অসমীয়াত|असमिया\s*में", re.IGNORECASE)),
    ("NE", re.compile(r"\b(?:in|into|to)\s+nepali\b|\bnepali\s+(?:mein|me|mai|language|only)\b|नेपालीमा|नेपाली\s*में", re.IGNORECASE)),
    ("FR", re.compile(r"\b(?:in|into|to)\s+(?:french|français|francais)\b|\bfrench\s+(?:mein|me|mai|language|only)\b|\ben\s+fran[cç]ais\b|फ्रेंच\s*में", re.IGNORECASE)),
    ("DE", re.compile(r"\b(?:in|into|to)\s+(?:german|deutsch)\b|\bgerman\s+(?:mein|me|mai|language|only)\b|\bauf\s+deutsch\b|जर्मन\s*में", re.IGNORECASE)),
    ("ES", re.compile(r"\b(?:in|into|to)\s+(?:spanish|español|espanol)\b|\bspanish\s+(?:mein|me|mai|language|only)\b|\ben\s+espa[nñ]ol\b|स्पेनिश\s*में", re.IGNORECASE)),
    ("AR", re.compile(r"\b(?:in|into|to)\s+arabic\b|\barabic\s+(?:mein|me|mai|language|only)\b|بالعربية|अरबी\s*में", re.IGNORECASE)),
    ("ZH", re.compile(r"\b(?:in|into|to)\s+(?:chinese|mandarin)\b|\bchinese\s+(?:mein|me|mai|language|only)\b|用中文|中文回答|चीनी\s*में", re.IGNORECASE)),
    ("JA", re.compile(r"\b(?:in|into|to)\s+japanese\b|\bjapanese\s+(?:mein|me|mai|language|only)\b|日本語で|जापानी\s*में", re.IGNORECASE)),
    ("HI", re.compile(r"\b(?:answer in hindi|reply in hindi|explain in hindi|in hindi|hindi mein|hindi me|hindi mai|hindi language|hindi only)\b|हिंदी\s*में|हिन्दी\s*में", re.IGNORECASE)),
    ("EN", re.compile(r"\b(?:answer in english|only in english|reply in english|in english only|english only|explain in english|in english|english mein|english me|english mai|english language)\b|english\s*में|अंग्रेजी\s*में|अंग्रेज़ी\s*में", re.IGNORECASE)),
]

_EXPLICIT_DETAIL_RE = re.compile(
    r"\b(?:detail|detailed|in depth|deeply|step by step|step-by-step|elaborate|explain fully|full explanation|complete explanation|with examples|vistar|poora|pura)\b|विस्तार|पूरा\s*समझाइए|चरण\s*दर\s*चरण",
    re.IGNORECASE,
)


def _normalize_language_code(raw: str | None) -> str | None:
    key = (raw or "").strip().lower()
    if not key or key in ("auto", "default"):
        return None
    if key in _LANG_ALIASES:
        return _LANG_ALIASES[key]
    upper = key.upper()
    if upper in _SUPPORTED_LANGUAGES:
        return upper
    prefix = key.split("-")[0].split("_")[0]
    if prefix in _LANG_ALIASES:
        return _LANG_ALIASES[prefix]
    return None


def _detect_script_language(text: str) -> str | None:
    if not text:
        return None
    if re.search(r"[\u0A00-\u0A7F]", text):
        return "PA"
    if re.search(r"[\u0600-\u06FF]", text):
        # Distinguish Urdu-specific characters vs general Arabic
        if re.search(r"[ٹڈڑںےھپچژگک]", text):
            return "UR"
        return "AR"
    if re.search(r"[\u0980-\u09FF]", text):
        if re.search(r"[ৰৱ]", text):
            return "AS"
        return "BN"
    if re.search(r"[\u0A80-\u0AFF]", text):
        return "GU"
    if re.search(r"[\u0B80-\u0BFF]", text):
        return "TA"
    if re.search(r"[\u0C00-\u0C7F]", text):
        return "TE"
    if re.search(r"[\u0C80-\u0CFF]", text):
        return "KN"
    if re.search(r"[\u0D00-\u0D7F]", text):
        return "ML"
    if re.search(r"[\u0B00-\u0B7F]", text):
        return "OR"
    if re.search(r"[\u3040-\u30FF]", text):
        return "JA"
    if re.search(r"[\u4E00-\u9FFF]", text):
        return "ZH"
    if re.search(r"[\u0900-\u097F]", text):
        return "HI"
    return None


def _detect_explicit_language_request(text: str) -> str | None:
    if not text:
        return None
    if _EXPLICIT_BOTH_RE.search(text):
        return "EN_HI"
    for code, pattern in _EXPLICIT_LANGUAGE_PATTERNS:
        if pattern.search(text):
            return code
    return None


def _resolve_response_language(question: str, requested_mode: str = "AUTO", note: str = "") -> str:
    """
    Resolves canonical language code (EN, HI, PA, UR, BN, TA, FR, etc.).
    Priority:
    1. Explicit language request inside the current message/note (e.g. "Answer me in Punjabi").
    2. Persisted/requested conversation language mode (never auto-switches away!).
    3. Unicode script / Hinglish detection when mode is AUTO.
    4. Default EN.
    """
    combined = f"{question} {note}".strip()
    explicit = _detect_explicit_language_request(combined)
    if explicit:
        return explicit

    persisted = _normalize_language_code(requested_mode)
    if persisted:
        return persisted

    by_script = _detect_script_language(combined)
    if by_script:
        return by_script
    if len(_HINGLISH_MARKERS.findall(combined)) >= 2:
        return "HINGLISH"
    return "EN"


def _language_metadata(code: str) -> tuple[str, str, str]:
    return _SUPPORTED_LANGUAGES.get(code, _SUPPORTED_LANGUAGES["EN"])


def _wants_detailed_answer(question: str, note: str = "") -> bool:
    return bool(_EXPLICIT_DETAIL_RE.search(f"{question} {note}"))


def _detect_and_validate_image_mime(image_bytes: bytes, declared_mime: str | None) -> str:
    """Validates image bytes by magic header (never trusting Content-Type alone)."""
    if image_bytes.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if image_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(image_bytes) >= 12 and image_bytes.startswith(b"RIFF") and image_bytes[8:12] == b"WEBP":
        return "image/webp"
    if image_bytes.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(image_bytes) >= 12 and image_bytes[4:8] == b"ftyp":
        brand = image_bytes[8:12].lower()
        if brand in (b"heic", b"heix", b"hevc", b"hevx", b"mif1", b"msf1"):
            return "image/heic"
        if brand in (b"heif", b"heis"):
            return "image/heif"

    clean = (declared_mime or "").split(";")[0].strip().lower()
    if clean == "image/jpg":
        clean = "image/jpeg"
    if clean in ALLOWED_IMAGE_MIMES and not image_bytes.lstrip().startswith((b"{", b"<", b"%PDF")):
        return clean
    raise HTTPException(
        status_code=415,
        detail="Unsupported or invalid image file. Upload a valid JPEG, PNG, WebP, GIF, or HEIC photo.",
    )


async def _read_upload_limited(upload: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Streams uploaded file in chunks to avoid loading oversized payloads into memory."""
    buf = bytearray()
    while True:
        chunk = await upload.read(UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded image exceeds the {max_bytes // (1024 * 1024)} MB limit. Please upload a smaller image.",
            )
    if not buf:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    return bytes(buf)


def _language_instruction(resolved_lang: str) -> str:
    if resolved_lang == "EN":
        return (
            "Respond ONLY in clear English. Put the answer in `english_explanation`, "
            "and set `hindi_explanation` and `localized_explanation` to \"\"."
        )
    if resolved_lang == "HI":
        return (
            "Respond ONLY in natural, clear Hindi (Devanagari script). Put the Hindi answer in "
            "`hindi_explanation`, and set `english_explanation` and `localized_explanation` to \"\"."
        )
    if resolved_lang == "HINGLISH":
        return (
            "Respond naturally in easy Hinglish/Hindi matching the user's style. Put the explanation in "
            "`hindi_explanation`, and set `english_explanation` and `localized_explanation` to \"\"."
        )
    if resolved_lang == "EN_HI":
        return (
            "Provide a bilingual answer: concise English FIRST in `english_explanation`, "
            "followed by a simple natural Hindi explanation BELOW in `hindi_explanation`, "
            "and set `localized_explanation` to \"\"."
        )
    lang_name, script_hint, _ = _language_metadata(resolved_lang)
    return (
        f"Respond ONLY in {script_hint} ({lang_name}). Do NOT switch to English or Hindi unless the user asked "
        f"for translation or math/code symbols require Latin characters. Put the full answer in "
        f"`localized_explanation`, and set `english_explanation` and `hindi_explanation` to \"\"."
    )


def _format_history_block(history: list[HistoryTurn]) -> str:
    if not history:
        return ""
    lines: list[str] = []
    for turn in history[-10:]:
        content = (turn.content or "").strip()
        if not content:
            continue
        role_label = "User" if turn.role.lower() in ("user", "human", "student") else "Assistant"
        lines.append(f"{role_label}: {content[:800]}")
    return "\n".join(lines)


_GREETING_PREFIX_RE = (
    r"^\s*(?:hi|hello|hey|namaste|sure|certainly|of course|great question|good question|"
    r"let's solve this|let us solve this|here is the solution|here's the solution)"
    r"[^.!?\n]*[.!?:]\s*"
)

_LATEX_SYMBOL_MAP: dict[str, str] = {
    "times": "×", "cdot": "·", "div": "÷", "pm": "±", "mp": "∓",
    "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠",
    "approx": "≈", "equiv": "≡", "propto": "∝", "sim": "∼", "infty": "∞",
    "therefore": "∴", "because": "∵", "to": "→", "rightarrow": "→", "leftarrow": "←",
    "Rightarrow": "⇒", "implies": "⇒", "Leftarrow": "⇐", "iff": "⇔", "Leftrightarrow": "⇔",
    "in": "∈", "notin": "∉", "subset": "⊂", "subseteq": "⊆", "cup": "∪", "cap": "∩",
    "emptyset": "∅", "forall": "∀", "exists": "∃", "angle": "∠", "triangle": "△",
    "perp": "⊥", "parallel": "∥", "degree": "°", "circ": "°", "deg": "°",
    "sum": "∑", "prod": "∏", "int": "∫", "oint": "∮", "partial": "∂", "nabla": "∇",
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
    "zeta": "ζ", "eta": "η", "theta": "θ", "vartheta": "θ", "kappa": "κ", "lambda": "λ",
    "mu": "μ", "nu": "ν", "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ",
    "phi": "φ", "varphi": "φ", "chi": "χ", "psi": "ψ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ", "Pi": "Π", "Sigma": "Σ",
    "Phi": "Φ", "Psi": "Ψ", "Omega": "Ω", "dots": "…", "ldots": "…", "cdots": "⋯",
    "lim": "lim", "sin": "sin", "cos": "cos", "tan": "tan", "cot": "cot", "sec": "sec",
    "csc": "csc", "arcsin": "arcsin", "arccos": "arccos", "arctan": "arctan",
    "log": "log", "ln": "ln", "exp": "exp", "max": "max", "min": "min", "mod": "mod",
    "quad": " ", "qquad": "  ",
}

_TEXT_WRAPPERS = (
    "text", "textrm", "mathrm", "operatorname", "mbox",
    "mathbf", "textbf", "boldsymbol", "bm", "mathit", "textit", "emph", "boxed",
)


def _read_balanced_brace(text: str, start: int) -> tuple[str, int]:
    n = len(text)
    i = start
    while i < n and text[i].isspace():
        i += 1
    if i >= n:
        return ("", i)
    if text[i] != "{":
        return (text[i], i + 1)
    i += 1
    depth = 1
    out: list[str] = []
    while i < n and depth > 0:
        ch = text[i]
        i += 1
        if ch == "{":
            depth += 1
            out.append(ch)
        elif ch == "}":
            depth -= 1
            if depth > 0:
                out.append(ch)
        else:
            out.append(ch)
    return ("".join(out), i)


def _is_atomic_math(expr: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z0-9πθ√²³°]+", expr.strip()))


def _replace_frac_and_sqrt(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "\\":
            j = i + 1
            while j < n and text[j].isalpha():
                j += 1
            cmd = text[i + 1 : j]
            if cmd in ("frac", "dfrac", "tfrac", "cfrac"):
                num_raw, after_num = _read_balanced_brace(text, j)
                den_raw, after_den = _read_balanced_brace(text, after_num)
                num = _replace_frac_and_sqrt(num_raw).strip()
                den = _replace_frac_and_sqrt(den_raw).strip()
                if num or den:
                    num_fmt = num if _is_atomic_math(num) else f"({num})"
                    den_fmt = den if _is_atomic_math(den) else f"({den})"
                    out.append(f"{num_fmt} / {den_fmt}" if not (_is_atomic_math(num) and _is_atomic_math(den)) else f"{num}/{den}")
                i = after_den
                continue
            if cmd == "sqrt":
                k = j
                while k < n and text[k].isspace():
                    k += 1
                deg = ""
                if k < n and text[k] == "[":
                    end_b = text.find("]", k + 1)
                    if end_b != -1:
                        deg = _replace_frac_and_sqrt(text[k + 1 : end_b]).strip()
                        k = end_b + 1
                rad_raw, after_rad = _read_balanced_brace(text, k)
                rad = _replace_frac_and_sqrt(rad_raw).strip()
                prefix = f"{deg}√" if deg else "√"
                out.append(f"{prefix}({rad})" if not _is_atomic_math(rad) else f"{prefix}{rad}")
                i = after_rad
                continue
            if cmd in _TEXT_WRAPPERS:
                inner_raw, after_inner = _read_balanced_brace(text, j)
                out.append(_replace_frac_and_sqrt(inner_raw))
                i = after_inner
                continue
        out.append(text[i])
        i += 1
    return "".join(out)


def _clean_math_markdown(text: str) -> str:
    """Converts raw Markdown and LaTeX syntax into clean readable equations/text."""
    if not isinstance(text, str) or not text:
        return ""

    sentinel = "\ue000"
    s = text.replace("\r\n", "\n").replace("\r", "\n")
    s = s.replace("\\$", sentinel)
    s = s.replace("$$", "")
    s = s.replace("\\[", "").replace("\\]", "")
    s = s.replace("\\(", "").replace("\\)", "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\displaystyle", "").replace("\\limits", "")
    s = re.sub(
        r"\\(?:begin|end)\{(?:aligned|align\*?|equation\*?|gather\*?|cases\*?|array|pmatrix|bmatrix|matrix)\}",
        "",
        s,
    )
    s = s.replace("\\\\", "\n").replace("&", " ")

    def _dollar_repl(match: re.Match[str]) -> str:
        inner = match.group(1).strip()
        if not inner:
            return ""
        strong_math = any(c in inner for c in "\\=^_+×÷√πθ°²³{}()")
        if not strong_math and re.match(r"^\d+(?:[.,]\d+)?(?:/[A-Za-z]+)?\s+[A-Za-z]{2,}", inner):
            return match.group(0)
        return inner

    s = re.sub(r"\$([^$\n]+?)\$", _dollar_repl, s)
    s = re.sub(r"\$(?=\\[A-Za-z])", "", s)

    for _ in range(3):
        updated = _replace_frac_and_sqrt(s)
        if updated == s:
            break
        s = updated

    s = re.sub(r"\\([A-Za-z]+)", lambda m: _LATEX_SYMBOL_MAP.get(m.group(1), m.group(1)), s)
    s = re.sub(r"\\([,;:])", " ", s)
    s = s.replace("\\!", "")
    s = s.replace("\\%", "%").replace("\\#", "#").replace("\\&", "&").replace("\\ ", " ")

    s = re.sub(r"\^\{?°\}?", "°", s)
    s = re.sub(r"\^\{2\}", "²", s)
    s = re.sub(r"\^\{3\}", "³", s)
    s = re.sub(r"\^2(?![0-9])", "²", s)
    s = re.sub(r"\^3(?![0-9])", "³", s)

    s = re.sub(r"(?m)^\s*#{1,6}\s*", "", s)
    s = s.replace("**", "").replace("__", "")
    s = re.sub(r"(?m)^\s*[-*_]{3,}\s*$", "", s)
    s = re.sub(r"(?<!\S)\*(?!\s)([^*\n]+?)(?<!\s)\*(?!\S)", r"\1", s)
    s = re.sub(r"\$(?=[A-Za-z\\(√∑∫±×÷])", "", s)
    s = re.sub(r"(?<![\s$])\$(?=(?:[\s.,;:!?)]|$))", "", s)

    s = s.replace("{", "").replace("}", "")
    s = s.replace(sentinel, "$")
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"(?m)[ \t]+$", "", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _format_response_fields(data: dict[str, Any]) -> dict[str, Any]:
    text_keys = (
        "title", "recognized_question", "english_explanation", "hindi_explanation",
        "localized_explanation", "formula", "calculations", "final_answer", "topic",
        "introduction", "english_narration", "hindi_narration", "localized_narration",
    )
    for key in text_keys:
        if isinstance(data.get(key), str):
            data[key] = _clean_math_markdown(data[key])
    for list_key in ("formulas", "examples"):
        val = data.get(list_key)
        if isinstance(val, list):
            data[list_key] = [_clean_math_markdown(item) if isinstance(item, str) else item for item in val]
    steps = data.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            for sk in ("heading", "english_text", "hindi_text", "formula", "key_point"):
                if isinstance(step.get(sk), str):
                    step[sk] = _clean_math_markdown(step[sk])
            if isinstance(step.get("board_lines"), list):
                step["board_lines"] = [
                    _clean_math_markdown(line) if isinstance(line, str) else line
                    for line in step["board_lines"]
                ]
    return data


def _strip_leading_greeting(text: str) -> str:
    cleaned = text.strip()
    for _ in range(2):
        updated = re.sub(_GREETING_PREFIX_RE, "", cleaned, flags=re.IGNORECASE).strip()
        if updated == cleaned:
            break
        cleaned = updated
    return cleaned


def _normalize_teacher_payload(data: dict[str, Any], resolved_lang: str) -> dict[str, Any]:
    for key in (
        "title",
        "recognized_question",
        "english_explanation",
        "hindi_explanation",
        "localized_explanation",
        "formula",
        "calculations",
        "final_answer",
    ):
        val = data.get(key)
        if isinstance(val, list):
            data[key] = "\n".join(str(item).strip() for item in val if str(item).strip())
        elif val is not None:
            data[key] = str(val).strip()
        else:
            data[key] = ""
    _format_response_fields(data)
    for key in ("english_explanation", "hindi_explanation", "localized_explanation"):
        if data.get(key):
            data[key] = _strip_leading_greeting(data[key])

    if resolved_lang == "EN":
        if not data.get("english_explanation"):
            data["english_explanation"] = data.get("localized_explanation") or data.get("hindi_explanation") or ""
        data["hindi_explanation"] = ""
        data["localized_explanation"] = ""
    elif resolved_lang in ("HI", "HINGLISH"):
        if not data.get("hindi_explanation"):
            data["hindi_explanation"] = data.get("localized_explanation") or data.get("english_explanation") or ""
        data["english_explanation"] = ""
        data["localized_explanation"] = ""
    elif resolved_lang == "EN_HI":
        data["localized_explanation"] = ""
    else:
        if not data.get("localized_explanation"):
            data["localized_explanation"] = data.get("english_explanation") or data.get("hindi_explanation") or ""
        data["english_explanation"] = ""
        data["hindi_explanation"] = ""

    lang_name, _, bcp47 = _language_metadata(resolved_lang)
    data["language"] = resolved_lang
    data["language_name"] = lang_name
    data["language_code"] = bcp47
    data["is_placeholder"] = False
    return data


def _generate_chatbot_answer(
    client: genai.Client,
    model: str,
    question: str,
    subject: str,
    *,
    context: str = "",
    note: str = "",
    language: str = "AUTO",
    history: list[HistoryTurn] | None = None,
    instruction: str = "",
) -> dict[str, Any]:
    resolved_lang = _resolve_response_language(question, language, note)
    detailed = _wants_detailed_answer(question, note)
    depth_rule = (
        "Provide a thorough, clear step-by-step explanation with helpful examples."
        if detailed
        else "Keep the answer concise and direct by default (short paragraphs or brief key points)."
    )

    history_block = _format_history_block(history or [])
    extra_sections: list[str] = []
    if subject.strip() and subject.strip().lower() not in ("general", "auto", "all"):
        extra_sections.append(f"Optional topic hint (do NOT restrict yourself to this if the question is about something else): {subject.strip()}")
    if history_block:
        extra_sections.append(f"Recent Conversation History (maintain context):\n{history_block}")
    if context.strip():
        extra_sections.append(f"Additional Context:\n{context.strip()}")
    if note.strip():
        extra_sections.append(f"User Note: {note.strip()}")
    if instruction.strip():
        extra_sections.append(f"Extra Request: {instruction.strip()}")
    extra_text = ("\n\n" + "\n\n".join(extra_sections)) if extra_sections else ""

    prompt = f"""{STUDY_KC_CHATBOT_RULES}

Language Instruction: {_language_instruction(resolved_lang)}
Depth Instruction: {depth_rule}{extra_text}

User Message: {question}

Return ONLY valid JSON with these exact keys:
{{
  "title": "short relevant title (max 6 words)",
  "english_explanation": "answer in English (first when bilingual) or empty string if another language was requested",
  "hindi_explanation": "answer in Hindi/Hinglish (below English when bilingual) or empty string otherwise",
  "localized_explanation": "answer in the requested non-English/non-Hindi language (e.g. Punjabi, Urdu, Bengali, Tamil, French, etc.), or empty string for EN/HI/HINGLISH/EN_HI",
  "formula": "key formula(s) if math/science, otherwise empty string",
  "calculations": "line-by-line calculation steps if numerical/math, otherwise empty string",
  "final_answer": "direct final answer if math/problem, otherwise empty string",
  "is_placeholder": false
}}
"""
    try:
        response = _call_gemini_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            ),
            label="Gemini Chat API",
        )
    except Exception as exc:
        _raise_gemini_error("Gemini API error", exc)

    data = _extract_json(response.text or "")
    return _normalize_teacher_payload(data, resolved_lang)


def _solve_photo_with_gemini(
    client: genai.Client,
    model: str,
    image_bytes: bytes,
    mime_type: str,
    subject: str,
    note: str = "",
    language: str = "AUTO",
) -> dict[str, Any]:
    explicit_note_lang = _detect_explicit_language_request(note)
    persisted_lang = _normalize_language_code(language)
    resolved_lang = explicit_note_lang or persisted_lang or _detect_script_language(note)

    if resolved_lang is None:
        lang_hint = (
            "Match the language of the question written in the image: if English, put the answer in `english_explanation`; "
            "if Hindi (Devanagari), put it in `hindi_explanation`; if another language (Punjabi, Urdu, Bengali, Tamil, etc.), "
            "put it in `localized_explanation` and leave the other two explanation fields as \"\"."
        )
        post_lang = "AUTO_IMAGE"
    else:
        lang_hint = _language_instruction(resolved_lang)
        post_lang = resolved_lang

    detailed = _wants_detailed_answer(note)
    depth_rule = (
        "Give a thorough step-by-step explanation because the user asked for details."
        if detailed
        else "Keep the explanation concise, accurate, and clearly structured: (1) exact question read, (2) formula & step-by-step calculations, (3) final answer, (4) short plain-language explanation."
    )
    note_line = f"\nUser note / focus hint: {note.strip()}" if note.strip() else ""
    subj_line = (
        f"\nOptional subject hint: {subject.strip()}"
        if subject.strip() and subject.strip().lower() not in ("general", "auto")
        else ""
    )

    prompt = f"""{STUDY_KC_CHATBOT_RULES}

Carefully inspect the attached image and solve/answer the actual question, equation, diagram, or problem shown.
If the image is unreadable or contains no discernible question or content, explain that clearly in the requested language.
Language Rule: {lang_hint}
Depth Rule: {depth_rule}{subj_line}{note_line}

Return ONLY valid JSON with these exact keys:
{{
  "title": "short relevant title (max 6 words)",
  "recognized_question": "exact concise text/equation read from the image",
  "english_explanation": "concise English explanation (first when bilingual) or empty string otherwise",
  "hindi_explanation": "concise Hindi explanation (below English when bilingual) or empty string otherwise",
  "localized_explanation": "concise explanation in another requested/detected language (Punjabi, Urdu, Bengali, Tamil, etc.), or empty string for EN/HI/EN_HI",
  "formula": "key formula(s) if applicable, otherwise empty string",
  "calculations": "line-by-line calculation steps if math/numerical, otherwise empty string",
  "final_answer": "direct final answer if applicable, otherwise empty string",
  "is_placeholder": false
}}
"""
    try:
        response = _call_gemini_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=[
                    types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.2,
                ),
            ),
            label="Gemini Vision API",
        )
    except Exception as exc:
        _raise_gemini_error("Gemini Vision API error", exc)

    data = _extract_json(response.text or "")
    detected = post_lang
    if post_lang == "AUTO_IMAGE":
        recognized = str(data.get("recognized_question") or "")
        en_text = str(data.get("english_explanation") or "").strip()
        hi_text = str(data.get("hindi_explanation") or "").strip()
        loc_text = str(data.get("localized_explanation") or "").strip()
        script_lang = _detect_script_language(recognized)
        if script_lang and script_lang not in ("HI", "EN") and loc_text:
            detected = script_lang
        elif script_lang == "HI" and hi_text:
            detected = "HI"
        elif loc_text and not en_text and not hi_text:
            detected = _detect_script_language(loc_text) or "EN"
        elif en_text:
            detected = "EN"
        else:
            detected = "HI" if hi_text else "EN"
    return _normalize_teacher_payload(data, detected)


@app.post("/ai-teacher")
async def ai_teacher(req: TeacherRequest) -> dict[str, Any]:
    question = (req.question or req.message).strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    client, model = _get_gemini_client()
    return await asyncio.to_thread(
        _generate_chatbot_answer,
        client,
        model,
        question,
        req.subject or "General",
        context=req.context,
        language=req.language or "AUTO",
        history=req.history,
        instruction=req.instruction,
    )


@app.post("/ask-photo")
@app.post("/api/photo/solve")
async def ask_photo(
    request: Request,
    file: UploadFile = File(...),
    note: str = Form(default=""),
    subject: str = Form(default="General"),
    language: str = Form(default="AUTO"),
    mode: str = Form(default="concise_chatbot"),
) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    ok, retry_after = rate_limiter.allow(f"photo:{client_ip}", limit=40, window_seconds=60)
    if not ok:
        raise HTTPException(status_code=429, detail=f"Too many photo requests. Retry in {retry_after}s.")
    image_bytes = await _read_upload_limited(file, MAX_UPLOAD_BYTES)
    mime_type = _detect_and_validate_image_mime(image_bytes, file.content_type)
    client, model = _get_gemini_client()

    return await asyncio.to_thread(
        _solve_photo_with_gemini,
        client,
        model,
        image_bytes,
        mime_type,
        subject or "General",
        note=note,
        language=language or "AUTO",
    )


def _generate_lesson_sync(client: genai.Client, model: str, req: LessonRequest) -> dict[str, Any]:
    resolved_lang = _resolve_response_language(req.question, req.language)
    lang_name, script_hint, bcp47 = _language_metadata(resolved_lang)
    prompt = f"""
You are a knowledgeable, friendly Indian female AI teacher standing beside a dark-green chalkboard in STUDY KC AI.
You can teach ANY academic or general subject clearly step by step (Mathematics, Physics, Chemistry, Biology, English, Hindi, Punjabi, Sanskrit, Urdu, History, Geography, Electrical Engineering, Computer Science, Economics, etc.).
Optional Subject: {req.subject or "General"}
Primary Teaching Language: {lang_name} ({script_hint})
Student Question: {req.question.strip()}

Design a structured, animated blackboard lesson written stroke-by-stroke while speaking.
Do NOT emit raw LaTeX/Markdown wrappers ($, $$, ###, **, \\frac, \\times, \\text{{}}); use clean Unicode math symbols (×, ÷, ±, √, ², ³, π, θ, °).
Return ONLY valid JSON with this exact schema:
{{
  "topic": "concise topic title",
  "introduction": "friendly 1-2 sentence opening in {lang_name}",
  "english_narration": "complete natural female teacher narration in simple English",
  "hindi_narration": "complete natural female teacher narration in simple spoken Hindi (Devanagari)",
  "localized_narration": "complete narration in {script_hint} if language is not EN/HI/EN_HI, otherwise empty string",
  "formulas": ["formula 1", "formula 2"],
  "examples": ["short worked example"],
  "final_answer": "concise final answer",
  "steps": [
    {{
      "step_number": 1,
      "heading": "short step title",
      "english_text": "spoken explanation for this step in simple English",
      "hindi_text": "spoken explanation for this step in natural Hindi",
      "formula": "formula for this step or empty string",
      "key_point": "short takeaway",
      "board_lines": ["line 1 written on blackboard", "line 2 written on blackboard"],
      "diagram_type": "PYTHAGORAS_TRIANGLE | OHMS_CIRCUIT | NEURAL_NETWORK | SINE_WAVE | BOHR_ATOM | FLOW_ALGORITHM | GRAMMAR_TREE | NONE",
      "teacher_action": "WRITE | POINT | EXPLAIN",
      "duration_ms": 6500
    }}
  ],
  "is_placeholder": false
}}
Include 4 to 6 clear steps. Keep each line inside board_lines concise for a mobile blackboard.
"""
    try:
        response = _call_gemini_with_retry(
            lambda: client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.3,
                ),
            ),
            label="Gemini Lesson API",
        )
    except Exception as exc:
        _raise_gemini_error("Gemini lesson generation error", exc)

    data = _extract_json(response.text or "")
    for key in ("topic", "introduction", "english_narration", "hindi_narration", "localized_narration", "final_answer"):
        val = data.get(key)
        data[key] = str(val).strip() if val is not None else ""
    if not isinstance(data.get("formulas"), list):
        data["formulas"] = []
    if not isinstance(data.get("examples"), list):
        data["examples"] = []
    if not isinstance(data.get("steps"), list) or not data["steps"]:
        raise HTTPException(status_code=502, detail="Gemini returned a lesson without steps. Please retry.")
    _format_response_fields(data)
    data["language"] = resolved_lang
    data["language_name"] = lang_name
    data["language_code"] = bcp47
    data["is_placeholder"] = False
    return data


@app.post("/generate-lesson")
async def generate_lesson(req: LessonRequest) -> dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    client, model = _get_gemini_client()
    return await asyncio.to_thread(_generate_lesson_sync, client, model, req)


@app.post("/generate-teacher-video")
async def generate_teacher_video(req: VideoGenerationRequest) -> dict[str, Any]:
    narration = req.narration.strip()
    if not narration:
        raise HTTPException(status_code=400, detail="Narration text cannot be empty.")

    provider, detail = _video_provider_ready()
    if provider is None:
        raise HTTPException(status_code=503, detail=detail)

    is_hindi = req.language.lower().startswith("hi")

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=15.0)) as client:
            if provider == "did":
                did_key = _get_env("DID_API_KEY")
                did_image = _get_env("DID_SOURCE_IMAGE_URL")
                did_voice_en = _get_env("DID_VOICE_ID_EN", "en-IN-NeerjaNeural") or "en-IN-NeerjaNeural"
                did_voice_hi = _get_env("DID_VOICE_ID_HI", "hi-IN-SwaraNeural") or "hi-IN-SwaraNeural"
                auth = base64.b64encode(f"{did_key}:".encode("utf-8")).decode("utf-8")
                payload = {
                    "source_url": did_image,
                    "script": {
                        "type": "text",
                        "input": narration[:2500],
                        "provider": {
                            "type": "microsoft",
                            "voice_id": did_voice_hi if is_hindi else did_voice_en,
                        },
                    },
                    "config": {"fluent": True, "pad_audio": 0.3},
                }
                resp = await client.post(
                    "https://api.d-id.com/talks",
                    headers={"Authorization": f"Basic {auth}", "Content-Type": "application/json"},
                    json=payload,
                )
                if resp.status_code == 429:
                    raise HTTPException(status_code=429, detail="D-ID rate limit reached. Please retry shortly.")
                if resp.status_code >= 400:
                    raise HTTPException(
                        status_code=502,
                        detail=f"D-ID video creation failed (HTTP {resp.status_code}): {_sanitize_error(resp.text)}",
                    )
                body = resp.json()
                job_id = str(body.get("id", "")).strip()
                if not job_id:
                    raise HTTPException(status_code=502, detail="D-ID did not return a job ID.")
                return {
                    "job_id": job_id,
                    "provider": "did",
                    "status": "PROCESSING",
                    "video_url": str(body.get("result_url") or ""),
                    "message": "Teacher video generation started with D-ID.",
                }

            # HeyGen v2 video generation
            heygen_key = _get_env("HEYGEN_API_KEY")
            heygen_avatar = _get_env("HEYGEN_AVATAR_ID")
            voice_id = _get_env("HEYGEN_VOICE_ID_HI" if is_hindi else "HEYGEN_VOICE_ID_EN")
            if not voice_id:
                raise HTTPException(
                    status_code=503,
                    detail="HeyGen voice ID missing. Set HEYGEN_VOICE_ID_EN / HEYGEN_VOICE_ID_HI in environment variables.",
                )
            payload = {
                "video_inputs": [
                    {
                        "character": {
                            "type": "avatar",
                            "avatar_id": heygen_avatar,
                            "avatar_style": "normal",
                        },
                        "voice": {
                            "type": "text",
                            "input_text": narration[:2500],
                            "voice_id": voice_id,
                        },
                    }
                ],
                "dimension": {"width": 1280, "height": 720},
            }
            resp = await client.post(
                "https://api.heygen.com/v2/video/generate",
                headers={"X-Api-Key": heygen_key, "Content-Type": "application/json"},
                json=payload,
            )
            if resp.status_code == 429:
                raise HTTPException(status_code=429, detail="HeyGen rate limit reached. Please retry shortly.")
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"HeyGen video creation failed (HTTP {resp.status_code}): {_sanitize_error(resp.text)}",
                )
            raw_json = resp.json()
            data = raw_json.get("data", {}) if isinstance(raw_json, dict) else {}
            video_id = str(data.get("video_id", "")).strip()
            if not video_id:
                raise HTTPException(status_code=502, detail="HeyGen did not return a video_id.")
            return {
                "job_id": video_id,
                "provider": "heygen",
                "status": "PROCESSING",
                "video_url": "",
                "message": "Teacher video generation started with HeyGen.",
            }
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Video provider request failed: {_sanitize_error(exc)}") from exc


@app.get("/video-status/{job_id}")
async def video_status(job_id: str) -> dict[str, Any]:
    clean_id = (job_id or "").strip()
    if not clean_id:
        raise HTTPException(status_code=400, detail="job_id cannot be empty.")

    # Unified lookup: 32-hex job IDs belong to the realistic classroom video pipeline
    if is_valid_job_id(clean_id):
        job = get_classroom_video_job(clean_id).public_dict()
        return {
            "job_id": clean_id,
            "provider": job.get("provider", ""),
            "status": job.get("status", "PROCESSING"),
            "progress_percent": job.get("progress_percent", 0),
            "current_stage": job.get("current_stage", ""),
            "video_url": job.get("final_video_url", ""),
            "message": job.get("message", ""),
            "error": job.get("error"),
        }

    if clean_id in (".", "..") or ".." in clean_id or not re.fullmatch(r"[A-Za-z0-9._:\-]{1,128}", clean_id):
        raise HTTPException(status_code=400, detail="Invalid job_id format.")

    provider, detail = _video_provider_ready()
    if provider is None:
        raise HTTPException(status_code=503, detail=detail)

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=15.0)) as client:
            if provider == "did":
                did_key = _get_env("DID_API_KEY")
                auth = base64.b64encode(f"{did_key}:".encode("utf-8")).decode("utf-8")
                resp = await client.get(
                    f"https://api.d-id.com/talks/{clean_id}",
                    headers={"Authorization": f"Basic {auth}"},
                )
                if resp.status_code == 404:
                    raise HTTPException(status_code=404, detail=f"Video job '{clean_id}' not found on D-ID.")
                if resp.status_code == 429:
                    raise HTTPException(status_code=429, detail="D-ID rate limit reached. Please retry shortly.")
                if resp.status_code >= 400:
                    raise HTTPException(
                        status_code=502,
                        detail=f"D-ID status check failed (HTTP {resp.status_code}): {_sanitize_error(resp.text)}",
                    )
                body = resp.json()
                raw_status = str(body.get("status", "")).lower()
                if raw_status == "done" and body.get("result_url"):
                    return {
                        "job_id": clean_id,
                        "provider": "did",
                        "status": "COMPLETED",
                        "video_url": str(body["result_url"]),
                        "message": "Teacher video is ready.",
                    }
                if raw_status in {"error", "rejected"}:
                    err_obj = body.get("error")
                    err_msg = (
                        err_obj.get("description") if isinstance(err_obj, dict) else str(err_obj)
                    ) or "D-ID failed to render the video."
                    return {
                        "job_id": clean_id,
                        "provider": "did",
                        "status": "FAILED",
                        "video_url": "",
                        "error": _sanitize_error(err_msg),
                    }
                return {
                    "job_id": clean_id,
                    "provider": "did",
                    "status": "PROCESSING",
                    "video_url": "",
                    "message": f"D-ID rendering status: {raw_status or 'processing'}",
                }

            # HeyGen status check
            heygen_key = _get_env("HEYGEN_API_KEY")
            resp = await client.get(
                "https://api.heygen.com/v1/video_status.get",
                headers={"X-Api-Key": heygen_key},
                params={"video_id": clean_id},
            )
            if resp.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Video job '{clean_id}' not found on HeyGen.")
            if resp.status_code == 429:
                raise HTTPException(status_code=429, detail="HeyGen rate limit reached. Please retry shortly.")
            if resp.status_code >= 400:
                raise HTTPException(
                    status_code=502,
                    detail=f"HeyGen status check failed (HTTP {resp.status_code}): {_sanitize_error(resp.text)}",
                )
            raw_json = resp.json()
            data = raw_json.get("data", {}) if isinstance(raw_json, dict) else {}
            raw_status = str(data.get("status", "")).lower()
            if raw_status == "completed" and data.get("video_url"):
                return {
                    "job_id": clean_id,
                    "provider": "heygen",
                    "status": "COMPLETED",
                    "video_url": str(data["video_url"]),
                    "message": "Teacher video is ready.",
                }
            if raw_status == "failed":
                return {
                    "job_id": clean_id,
                    "provider": "heygen",
                    "status": "FAILED",
                    "video_url": "",
                    "error": _sanitize_error(data.get("error") or "HeyGen failed to render the video."),
                }
            return {
                "job_id": clean_id,
                "provider": "heygen",
                "status": "PROCESSING",
                "video_url": "",
                "message": f"HeyGen rendering status: {raw_status or 'processing'}",
            }
    except HTTPException:
        raise
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(status_code=502, detail=f"Video status check failed: {_sanitize_error(exc)}") from exc


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("main:app", host="0.0.0.0", port=port)
