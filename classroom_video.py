"""
Multi-Scene Realistic AI Female Teacher Classroom Video Pipeline for STUDY KC AI.

Pipeline stages:
1. Google Gemini plans a consistent multi-scene 16:9 classroom lesson where a
   photorealistic Indian female teacher in a royal-blue saree holds white chalk
   beside a dark-green blackboard, visibly writes formulas/steps, turns toward
   students, and explains clearly.
2. A genuine generative video provider (Google Veo via the official google-genai
   SDK, or Runway Gen-4 Turbo via the official REST API) renders each scene
   anchored with a consistent teacher reference image when provided.
3. Optional genuine TTS synthesis (ElevenLabs or OpenAI) generates Hindi or
   English female narration per scene; otherwise native video audio is kept.
4. FFmpeg normalizes every clip to 1280x720 24fps H.264/AAC yuv420p, smoothly
   syncs audio/video duration without cutting narration short, concatenates all
   scenes, and verifies the final MP4 with ffprobe before marking COMPLETED.

ZERO FAKE VIDEOS: Missing API keys, missing FFmpeg, or upstream provider errors
always fail honestly with explicit, secret-safe error details.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import random
import re
import shutil
import subprocess
import textwrap
import time
import uuid
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from fastapi import HTTPException
from google import genai
from google.genai import types

logger = logging.getLogger("study_kc_ai.classroom_video")

VIDEO_STORAGE_DIR = (Path(__file__).resolve().parent / "generated_videos").resolve()
VIDEO_STORAGE_DIR.mkdir(parents=True, exist_ok=True)

JOB_ID_PATTERN = re.compile(r"^[a-f0-9]{32}$")
RUNWAY_API_BASE = "https://api.dev.runwayml.com/v1"
RUNWAY_API_VERSION = "2024-11-06"
RUNWAY_SUPPORTED_RATIO = "1280:720"  # 16:9 landscape for gen4_turbo
MAX_REF_IMAGE_BYTES = 15 * 1024 * 1024  # 15 MB
MAX_CLIP_BYTES = 150 * 1024 * 1024  # 150 MB
def _safe_int_env(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name, "").strip()
    try:
        val = int(raw) if raw else default
    except ValueError:
        val = default
    return max(minimum, min(maximum, val))


MAX_CONCURRENT_VIDEO_JOBS = _safe_int_env("MAX_CONCURRENT_VIDEO_JOBS", 2, 1, 10)
FFMPEG_TIMEOUT_SEC = 180
PROVIDER_POLL_TIMEOUT_SEC = 420
ACTIVE_STATUSES = frozenset({"PLANNING", "GENERATING_SCENES", "GENERATING_VOICE", "MERGING_VIDEO"})
TERMINAL_STATUSES = frozenset({"COMPLETED", "FAILED"})

DEFAULT_TEACHER_PROFILE = (
    "AI Teacher Riya: a realistic Indian female teacher in her early 30s wearing a neat royal-blue "
    "cotton saree with subtle silver border, hair tied back neatly, tiny stud earrings, warm confident "
    "expression, natural lip movement and hand gestures, holding a real white chalk stick in her right hand, "
    "standing slightly left of a large dark green classroom slate blackboard in a bright modern Indian classroom "
    "with warm natural window light. Wide 16:9 fixed tripod shot showing both Teacher Riya and the "
    "dark-green blackboard clearly. Keep the exact same face, royal-blue saree, hairstyle, lighting, "
    "camera angle, and dark-green classroom blackboard across every scene."
)


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def write_srt_file(scenes: list[SceneState], language: str, output_path: Path) -> Path:
    """Writes a timed UTF-8 SRT subtitle file matching the selected subtitle language."""
    lang_low = (language or "").strip().lower()
    blocks: list[str] = []
    cursor = 0.0
    for idx, scene in enumerate(scenes, start=1):
        duration = max(2.0, float(scene.duration_sec or 6))
        if lang_low.startswith("hi") and scene.narration_hi.strip():
            text = scene.narration_hi.strip()
        elif lang_low.startswith("en") and scene.narration_en.strip():
            text = scene.narration_en.strip()
        else:
            text = (
                scene.narration_localized.strip()
                or scene.narration_hi.strip()
                or scene.narration_en.strip()
                or scene.board_text.strip()
                or scene.title.strip()
            )
        wrapped = "\n".join(textwrap.wrap(text, width=48)[:3]) or scene.title
        start_ts = _format_srt_timestamp(cursor)
        end_ts = _format_srt_timestamp(cursor + duration)
        blocks.append(f"{idx}\n{start_ts} --> {end_ts}\n{wrapped}\n")
        cursor += duration
    output_path.write_text("\n".join(blocks), encoding="utf-8")
    return output_path


@dataclass
class SceneState:
    scene_index: int
    title: str
    scene_type: str
    board_text: str
    formula: str
    video_prompt: str
    narration_en: str
    narration_hi: str
    narration_localized: str = ""
    duration_sec: int = 6
    status: str = "PENDING"  # PENDING | GENERATING | VOICE | READY | FAILED
    progress_percent: int = 0
    local_video_path: str = ""
    local_audio_path: str = ""
    error: str | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "scene_index": self.scene_index,
            "title": self.title,
            "scene_type": self.scene_type,
            "board_text": self.board_text,
            "formula": self.formula,
            "narration_en": self.narration_en,
            "narration_hi": self.narration_hi,
            "narration_localized": self.narration_localized,
            "duration_sec": self.duration_sec,
            "status": self.status,
            "progress_percent": self.progress_percent,
            "error": self.error,
        }


@dataclass
class ClassroomVideoJobState:
    job_id: str
    question: str
    subject: str
    language: str
    provider: str
    tts_provider: str
    status: str = "PLANNING"  # PLANNING | GENERATING_SCENES | GENERATING_VOICE | MERGING_VIDEO | COMPLETED | FAILED
    current_stage: str = "Planning multi-scene classroom lesson with Gemini..."
    progress_percent: int = 5
    topic: str = ""
    teacher_profile: str = DEFAULT_TEACHER_PROFILE
    script_en: str = ""
    script_hi: str = ""
    final_answer: str = ""
    final_video_path: str = ""
    final_video_url: str = ""
    message: str = "Starting classroom video pipeline..."
    error: str | None = None
    scenes: list[SceneState] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def public_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "provider": self.provider,
            "voice_provider": self.tts_provider,
            "status": self.status,
            "current_stage": self.current_stage,
            "progress_percent": self.progress_percent,
            "topic": self.topic,
            "teacher_profile": self.teacher_profile,
            "script_en": self.script_en,
            "script_hi": self.script_hi,
            "final_answer": self.final_answer,
            "final_video_url": self.final_video_url,
            "message": self.message,
            "error": self.error,
            "is_placeholder": False,
            "scenes": [s.public_dict() for s in self.scenes],
        }


DEFAULT_GEMINI_VIDEO_MODEL = "gemini-omni-1.2-flash"


class ClassroomVideoConfig:
    """Reads live environment variables so Render/local config updates apply cleanly."""

    def __init__(self) -> None:
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "").strip()
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        self.provider = os.getenv("CLASSROOM_VIDEO_PROVIDER", "").strip().lower()
        configured_video_model = (
            os.getenv("GEMINI_VIDEO_MODEL", "").strip()
            or os.getenv("VEO_MODEL", "").strip()
        )
        self.veo_model = configured_video_model or DEFAULT_GEMINI_VIDEO_MODEL
        self.runway_api_key = os.getenv("RUNWAY_API_KEY", "").strip()
        self.runway_model = os.getenv("RUNWAY_MODEL", "gen4_turbo").strip() or "gen4_turbo"
        self.teacher_reference_image_url = os.getenv("TEACHER_REFERENCE_IMAGE_URL", "").strip()
        self.tts_provider = os.getenv("TTS_PROVIDER", "none").strip().lower() or "none"
        self.elevenlabs_api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        self.elevenlabs_voice_en = os.getenv("ELEVENLABS_VOICE_ID_EN", "").strip()
        self.elevenlabs_voice_hi = os.getenv("ELEVENLABS_VOICE_ID_HI", "").strip()
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
        self.openai_tts_model = os.getenv("OPENAI_TTS_MODEL", "gpt-4o-mini-tts").strip() or "gpt-4o-mini-tts"
        self.openai_tts_voice = os.getenv("OPENAI_TTS_VOICE", "nova").strip() or "nova"

    def secret_values(self) -> list[str]:
        return [
            v
            for v in (
                self.gemini_api_key,
                self.runway_api_key,
                self.elevenlabs_api_key,
                self.openai_api_key,
            )
            if v and len(v) >= 6
        ]


JOBS: dict[str, ClassroomVideoJobState] = {}
BACKGROUND_TASKS: dict[str, asyncio.Task[Any]] = {}

_SCENE_FIELD_NAMES = {f.name for f in fields(SceneState)}
_JOB_FIELD_NAMES = {f.name for f in fields(ClassroomVideoJobState)}


def _sanitize_error(message: Any, secrets: list[str] | None = None, max_len: int = 420) -> str:
    """Removes API keys, auth headers, and excessive upstream payload noise from error strings."""
    text = str(message or "").strip()
    if not text:
        return "Unknown error"
    for secret in secrets or []:
        if secret and len(secret) >= 6:
            text = text.replace(secret, "[REDACTED]")
    for env_name in (
        "GEMINI_API_KEY",
        "RUNWAY_API_KEY",
        "ELEVENLABS_API_KEY",
        "OPENAI_API_KEY",
        "DID_API_KEY",
        "HEYGEN_API_KEY",
    ):
        val = os.getenv(env_name, "").strip()
        if val and len(val) >= 6:
            text = text.replace(val, "[REDACTED]")
    text = re.sub(r"(?i)(bearer|basic|xi-api-key|x-api-key)\s*[:=]?\s*[A-Za-z0-9._\-+/=]{8,}", r"\1 [REDACTED]", text)
    text = re.sub(r"AIza[0-9A-Za-z_\-]{20,}", "[REDACTED]", text)
    text = re.sub(r"\bsk-[0-9A-Za-z_\-]{16,}\b", "[REDACTED]", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) > max_len:
        return text[:max_len] + "..."
    return text


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def is_valid_job_id(job_id: str) -> bool:
    return bool(JOB_ID_PATTERN.fullmatch((job_id or "").strip()))


def _safe_job_dir(job_id: str) -> Path:
    if not is_valid_job_id(job_id):
        raise ValueError("Invalid job_id format.")
    resolved = (VIDEO_STORAGE_DIR / job_id).resolve()
    if VIDEO_STORAGE_DIR not in resolved.parents:
        raise ValueError("Resolved job directory escapes storage root.")
    return resolved


def _persist_job(job: ClassroomVideoJobState) -> None:
    """Atomically saves job metadata to disk so status survives process restarts."""
    job.updated_at = time.time()
    try:
        job_dir = _safe_job_dir(job.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)
        meta_path = job_dir / "job.json"
        tmp_path = job_dir / "job.json.tmp"
        tmp_path.write_text(
            json.dumps(asdict(job), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(tmp_path, meta_path)
    except (OSError, ValueError) as exc:
        logger.warning("Failed to persist metadata for job %s: %s", job.job_id, exc)


def _load_job_from_disk(job_id: str) -> ClassroomVideoJobState | None:
    try:
        job_dir = _safe_job_dir(job_id)
    except ValueError:
        return None
    meta_path = (job_dir / "job.json").resolve()
    if VIDEO_STORAGE_DIR not in meta_path.parents or not meta_path.is_file():
        return None
    try:
        raw = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        scenes_raw = raw.get("scenes", [])
        scenes: list[SceneState] = []
        if isinstance(scenes_raw, list):
            for s in scenes_raw:
                if isinstance(s, dict):
                    filtered_s = {k: v for k, v in s.items() if k in _SCENE_FIELD_NAMES}
                    if {"scene_index", "title", "scene_type", "board_text", "formula", "video_prompt", "narration_en", "narration_hi"}.issubset(filtered_s.keys()):
                        scenes.append(SceneState(**filtered_s))
        filtered_job = {k: v for k, v in raw.items() if k in _JOB_FIELD_NAMES}
        filtered_job["scenes"] = scenes
        job = ClassroomVideoJobState(**filtered_job)

        # If a process restarted while this job was active, fail honestly instead of stalling forever.
        if job.status in ACTIVE_STATUSES and job.job_id not in BACKGROUND_TASKS:
            final_mp4 = job_dir / "final_lesson.mp4"
            if final_mp4.is_file() and final_mp4.stat().st_size > 1024:
                job.status = "COMPLETED"
                job.final_video_path = str(final_mp4)
                job.final_video_url = f"/videos/{job.job_id}"
                job.progress_percent = 100
                job.current_stage = "Realistic classroom lesson video ready"
            else:
                job.status = "FAILED"
                job.current_stage = "Interrupted by server restart"
                job.error = "Server restarted before this video job finished. Please submit a new request."
                job.message = job.error
            _persist_job(job)

        # Guard against stale COMPLETED metadata pointing at a deleted MP4.
        if job.status == "COMPLETED":
            final_mp4 = job_dir / "final_lesson.mp4"
            if not final_mp4.is_file() or final_mp4.stat().st_size == 0:
                job.status = "FAILED"
                job.current_stage = "Video file unavailable"
                job.final_video_url = ""
                job.error = "Completed video file is missing from server storage (ephemeral disk may have reset). Please regenerate."
                job.message = job.error

        JOBS[job_id] = job
        return job
    except Exception as exc:
        logger.warning("Failed to load job %s from disk: %s", job_id, exc)
        return None


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def ffprobe_available() -> bool:
    return shutil.which("ffprobe") is not None


def _validate_video_model_id(model_id: str) -> str | None:
    """Returns an actionable error message if the configured video model is retired or Vertex-only."""
    clean = (model_id or "").strip().lower()
    if clean.startswith(("veo-2.0", "veo-3.0")):
        return (
            f"Video model '{model_id}' has been shut down on the Gemini Developer API. "
            f"Set VEO_MODEL={DEFAULT_GEMINI_VIDEO_MODEL} (or GEMINI_VIDEO_MODEL={DEFAULT_GEMINI_VIDEO_MODEL}) "
            f"in Render environment variables / backend/.env."
        )
    if clean.startswith("veo-3.1-") and clean.endswith("-preview"):
        return (
            f"Preview model '{model_id}' was retired on October 22, 2026 on the Gemini Developer API. "
            f"Switch to VEO_MODEL={DEFAULT_GEMINI_VIDEO_MODEL}."
        )
    if clean == "veo-3.1-generate-001":
        return (
            "Model 'veo-3.1-generate-001' is a Vertex AI / Enterprise endpoint, not available on standard "
            f"Gemini Developer API keys (causes 404 NOT_FOUND). Set VEO_MODEL={DEFAULT_GEMINI_VIDEO_MODEL} "
            "or switch CLASSROOM_VIDEO_PROVIDER=runway."
        )
    return None


def _is_transient_provider_error(exc: Exception) -> bool:
    msg = str(exc or "").lower()
    return any(
        m in msg
        for m in (
            "503",
            "unavailable",
            "overloaded",
            "high demand",
            "try again later",
            "429",
            "resource_exhausted",
            "rate limit",
            "500",
            "502",
            "504",
            "deadline_exceeded",
            "timeout",
            "timed out",
            "connection reset",
        )
    )


def _format_video_provider_error(provider_label: str, exc: Exception, secrets: list[str] | None = None) -> str:
    raw = _sanitize_error(exc, secrets)
    lower = raw.lower()
    if any(m in lower for m in ("404", "not_found", "is not found")):
        return (
            f"{provider_label} model not found (404). Verify VEO_MODEL={DEFAULT_GEMINI_VIDEO_MODEL} "
            f"with v1beta Interactions API (Veo 2.0 / 3.1 preview models are retired on Gemini Developer API). Details: {raw}"
        )
    if any(m in lower for m in ("503", "unavailable", "overloaded", "high demand")):
        return (
            f"{provider_label} is temporarily unavailable (503 high demand). Retries were exhausted; "
            f"please try again shortly. Details: {raw}"
        )
    if any(m in lower for m in ("429", "resource_exhausted", "quota", "rate limit")):
        return (
            f"{provider_label} quota or rate limit reached (429). Check Gemini API paid-tier billing "
            f"and retry shortly. Details: {raw}"
        )
    if any(m in lower for m in ("401", "403", "api_key_invalid", "invalid api key", "billing", "permission_denied")):
        return (
            f"{provider_label} authentication/billing error. Verify GEMINI_API_KEY and paid-tier video access. Details: {raw}"
        )
    return f"{provider_label}: {raw}"


def _call_with_backoff_sync(fn: Any, *, label: str, max_retries: int = 3, base_delay: float = 2.0) -> Any:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_transient_provider_error(exc):
                raise
            wait_sec = min(20.0, base_delay * (2 ** attempt)) + random.uniform(0.0, 0.7)
            logger.warning("%s transient failure (attempt %d/%d); retrying in %.1fs: %s", label, attempt + 1, max_retries + 1, wait_sec, _sanitize_error(exc))
            time.sleep(wait_sec)
    if last_exc is not None:
        raise last_exc
    raise RuntimeError(f"{label} failed after retries.")


def _ffmpeg_has_filter(filter_name: str) -> bool:
    if not ffmpeg_available():
        return False
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-filters"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return re.search(rf"\b{re.escape(filter_name)}\b", proc.stdout or "") is not None
    except Exception:
        return False


def _find_overlay_font(sample_text: str = "") -> Path | None:
    """Finds a usable TrueType/OpenType font for crisp FFmpeg drawtext chalk overlays."""
    needs_devanagari = bool(re.search(r"[\u0900-\u097F]", sample_text))
    needs_gurmukhi = bool(re.search(r"[\u0A00-\u0A7F]", sample_text))
    needs_arabic = bool(re.search(r"[\u0600-\u06FF]", sample_text))
    needs_bengali = bool(re.search(r"[\u0980-\u09FF]", sample_text))
    needs_tamil = bool(re.search(r"[\u0B80-\u0BFF]", sample_text))

    candidates: list[str] = []
    if needs_devanagari:
        candidates += [
            "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-devanagari/Lohit-Devanagari.ttf",
        ]
    if needs_gurmukhi:
        candidates += [
            "/usr/share/fonts/truetype/noto/NotoSansGurmukhi-Regular.ttf",
            "/usr/share/fonts/truetype/lohit-punjabi/Lohit-Gurmukhi.ttf",
        ]
    if needs_arabic:
        candidates += [
            "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf",
            "/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf",
        ]
    if needs_bengali:
        candidates += ["/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf"]
    if needs_tamil:
        candidates += ["/usr/share/fonts/truetype/noto/NotoSansTamil-Regular.ttf"]

    candidates += [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    for path_str in candidates:
        p = Path(path_str)
        if p.is_file():
            return p
    if shutil.which("fc-match"):
        try:
            proc = subprocess.run(
                ["fc-match", "-f", "%{file}", "sans"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            matched = Path((proc.stdout or "").strip())
            if matched.is_file():
                return matched
        except Exception:
            pass
    return None


def _check_blackboard_overlay_ready() -> bool:
    return _ffmpeg_has_filter("drawtext") and _ffmpeg_has_filter("drawbox") and _find_overlay_font("") is not None


def check_classroom_video_readiness() -> dict[str, Any]:
    cfg = ClassroomVideoConfig()
    resolved_provider: str | None = None
    note = ""
    model_warning: str | None = None

    candidate = cfg.provider
    if not candidate:
        if cfg.gemini_api_key and (os.getenv("GEMINI_VIDEO_MODEL", "").strip() or os.getenv("VEO_MODEL", "").strip()):
            candidate = "veo"
        elif cfg.runway_api_key:
            candidate = "runway"

    if candidate in ("veo", "gemini", "gemini_omni", "omni"):
        candidate = "veo"
        model_warning = _validate_video_model_id(cfg.veo_model)
        if not cfg.gemini_api_key:
            note = "CLASSROOM_VIDEO_PROVIDER=veo requires GEMINI_API_KEY."
        elif model_warning:
            note = model_warning
        elif cfg.teacher_reference_image_url and not _is_valid_http_url(cfg.teacher_reference_image_url):
            note = "TEACHER_REFERENCE_IMAGE_URL must be a valid http:// or https:// URL."
        else:
            resolved_provider = "veo"
            note = f"Gemini Video ({cfg.veo_model}, v1beta Interactions API) configured."
    elif candidate == "runway":
        if not cfg.runway_api_key:
            note = "CLASSROOM_VIDEO_PROVIDER=runway requires RUNWAY_API_KEY."
        elif not cfg.teacher_reference_image_url:
            note = "Runway image-to-video requires TEACHER_REFERENCE_IMAGE_URL (HTTPS image of the female teacher beside a dark-green blackboard)."
        elif not _is_valid_http_url(cfg.teacher_reference_image_url):
            note = "TEACHER_REFERENCE_IMAGE_URL must be a valid http:// or https:// URL."
        else:
            resolved_provider = "runway"
            note = f"Runway ({cfg.runway_model}) configured with teacher reference image."
    elif candidate:
        note = f"Unsupported CLASSROOM_VIDEO_PROVIDER='{candidate}'. Use 'veo' (Gemini Omni) or 'runway'."
    else:
        note = (
            "Realistic chalk-writing video provider is not configured. "
            f"Set CLASSROOM_VIDEO_PROVIDER=veo (with GEMINI_API_KEY & VEO_MODEL={DEFAULT_GEMINI_VIDEO_MODEL}) or "
            "CLASSROOM_VIDEO_PROVIDER=runway (with RUNWAY_API_KEY & TEACHER_REFERENCE_IMAGE_URL)."
        )

    tts_note = "Native video audio (no separate TTS)"
    tts_ready = True
    if cfg.tts_provider == "elevenlabs":
        if not cfg.elevenlabs_api_key or not (cfg.elevenlabs_voice_en or cfg.elevenlabs_voice_hi):
            tts_ready = False
            tts_note = "TTS_PROVIDER=elevenlabs requires ELEVENLABS_API_KEY and ELEVENLABS_VOICE_ID_EN or ELEVENLABS_VOICE_ID_HI."
        else:
            tts_note = "ElevenLabs multilingual TTS configured."
    elif cfg.tts_provider == "openai":
        if not cfg.openai_api_key:
            tts_ready = False
            tts_note = "TTS_PROVIDER=openai requires OPENAI_API_KEY."
        else:
            tts_note = f"OpenAI TTS ({cfg.openai_tts_model}, voice={cfg.openai_tts_voice}) configured."
    elif cfg.tts_provider != "none":
        tts_ready = False
        tts_note = f"Unsupported TTS_PROVIDER='{cfg.tts_provider}'. Use 'elevenlabs', 'openai', or 'none'."

    has_ffmpeg = ffmpeg_available()
    overlay_ready = _check_blackboard_overlay_ready() if has_ffmpeg else False
    active_jobs = sum(1 for j in JOBS.values() if j.status in ACTIVE_STATUSES)

    return {
        "configured": resolved_provider is not None and bool(cfg.gemini_api_key) and tts_ready and has_ffmpeg,
        "provider": resolved_provider,
        "veo_model": cfg.veo_model if candidate == "veo" else None,
        "model_warning": model_warning,
        "runway_model": cfg.runway_model if resolved_provider == "runway" else None,
        "tts_provider": cfg.tts_provider,
        "tts_ready": tts_ready,
        "tts_note": tts_note,
        "ffmpeg_available": has_ffmpeg,
        "ffprobe_available": ffprobe_available(),
        "overlay_ready": overlay_ready,
        "teacher_reference_configured": bool(cfg.teacher_reference_image_url) and _is_valid_http_url(cfg.teacher_reference_image_url),
        "active_jobs": active_jobs,
        "max_concurrent_jobs": MAX_CONCURRENT_VIDEO_JOBS,
        "note": note if has_ffmpeg else f"{note} FFmpeg is missing on the server (deploy with backend/Dockerfile).",
    }


def _extract_json_block(text: str) -> dict[str, Any]:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Gemini did not return valid JSON for the multi-scene lesson plan.")
    parsed = json.loads(cleaned[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Gemini lesson plan JSON must be an object.")
    return parsed


def _safe_duration(raw: Any, provider: str) -> int:
    try:
        val = int(raw)
    except (TypeError, ValueError):
        val = 6
    if provider == "runway":
        return 10 if val >= 8 else 5
    return max(5, min(8, val))


_VIDEO_LANGUAGE_LABELS: dict[str, str] = {
    "en": "English (natural Indian teacher tone)",
    "hi": "Hindi (Devanagari script)",
    "pa": "Punjabi (Gurmukhi script)",
    "sa": "Sanskrit (Devanagari script)",
    "ur": "Urdu (Perso-Arabic script)",
    "bn": "Bengali (Bengali script)",
    "mr": "Marathi (Devanagari script)",
    "gu": "Gujarati (Gujarati script)",
    "ta": "Tamil (Tamil script)",
    "te": "Telugu (Telugu script)",
    "kn": "Kannada (Kannada script)",
    "ml": "Malayalam (Malayalam script)",
    "or": "Odia (Odia script)",
    "as": "Assamese (Assamese script)",
    "ne": "Nepali (Devanagari script)",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ar": "Arabic",
    "zh": "Simplified Chinese",
    "ja": "Japanese",
}


def _video_lang_label(language: str) -> str:
    prefix = (language or "hi-IN").strip().lower().split("-")[0].split("_")[0]
    return _VIDEO_LANGUAGE_LABELS.get(prefix, f"the requested language ({language})")


def _plan_scenes_with_gemini(
    cfg: ClassroomVideoConfig,
    question: str,
    subject: str,
    language: str,
    max_scenes: int,
    provider: str,
) -> dict[str, Any]:
    client = genai.Client(api_key=cfg.gemini_api_key)
    lang_label = _video_lang_label(language)
    prompt = f"""
You are a film director and expert Indian female teacher designing a photorealistic 16:9 multi-scene classroom video for STUDY KC AI.
Subject: {subject}
Student Question: {question}
Primary Spoken Language: {lang_label}
Exact Scene Count: {max_scenes}

Create exactly {max_scenes} sequential classroom scenes.
Every scene MUST obey these realism rules:
- Same realistic Indian female teacher, royal-blue saree with subtle silver border, same face, same hairstyle, same dark-green classroom slate blackboard, same warm natural lighting.
- Wide 16:9 fixed tripod shot showing BOTH the teacher AND the dark-green blackboard clearly.
- She physically holds a white chalk stick in her right hand.
- Her chalk visibly touches the blackboard surface while writing equations, formulas, diagrams, or the final answer stroke by stroke.
- She turns naturally toward the students/camera to explain and points at what she wrote with realistic facial expressions and hand movement.
- Keep `board_text` and `formula` concise and mathematically exact (clean Unicode symbols like ×, ÷, ², √, π — no raw LaTeX) because the server ALSO renders them as a crisp readable chalk overlay on the video!
- NO slideshow, NO talking-head crop, NO cartoon/animated avatar.

Return ONLY valid JSON:
{{
  "topic": "short clear topic title",
  "script_en": "complete spoken classroom narration in clear English",
  "script_hi": "complete spoken classroom narration in natural Hindi (Devanagari)",
  "final_answer": "exact final answer",
  "scenes": [
    {{
      "scene_index": 1,
      "title": "short scene title",
      "scene_type": "INTRO | WRITE_FORMULA | WRITE_STEP | DRAW_DIAGRAM | POINT_EXPLAIN | CONCLUSION",
      "board_text": "exact concise text/equation written on the blackboard in this scene (max 2 short lines)",
      "formula": "key formula shown in this scene or empty string",
      "video_prompt": "detailed photorealistic 16:9 classroom video prompt describing the teacher holding white chalk, visibly writing board_text onto the dark-green blackboard, turning toward students, and pointing naturally",
      "narration_en": "1-2 short spoken English sentences timed to this scene",
      "narration_hi": "1-2 short spoken Hindi sentences timed to this scene",
      "narration_localized": "1-2 short spoken sentences in {lang_label} if not English/Hindi, otherwise empty string",
      "duration_sec": 6
    }}
  ]
}}
"""
    response = _call_with_backoff_sync(
        lambda: client.models.generate_content(
            model=cfg.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.3,
            ),
        ),
        label="Gemini scene planning",
    )
    parsed = _extract_json_block(response.text or "")
    scenes = parsed.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("Gemini lesson plan returned zero video scenes.")
    normalized_scenes: list[dict[str, Any]] = []
    for idx, item in enumerate(scenes[:max_scenes], start=1):
        if not isinstance(item, dict):
            continue
        item["scene_index"] = idx
        item["duration_sec"] = _safe_duration(item.get("duration_sec"), provider)
        normalized_scenes.append(item)
    if not normalized_scenes:
        raise ValueError("Gemini lesson plan contained no valid scene objects.")
    parsed["scenes"] = normalized_scenes
    return parsed


def _detect_image_mime_bytes(data: bytes, header_mime: str | None) -> str:
    clean = (header_mime or "").split(";")[0].strip().lower()
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if len(data) >= 12 and data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "image/webp"
    if clean in ("image/jpeg", "image/png", "image/webp"):
        return clean
    raise RuntimeError("TEACHER_REFERENCE_IMAGE_URL did not return a valid JPEG, PNG, or WebP image.")


async def _download_url_to_file(
    client: httpx.AsyncClient,
    url: str,
    dest: Path,
    *,
    max_bytes: int = MAX_CLIP_BYTES,
    label: str = "generated clip",
) -> None:
    if not _is_valid_http_url(url):
        raise RuntimeError(f"Invalid download URL returned for {label}.")
    total = 0
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    try:
        async with client.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Failed to download {label} (HTTP {resp.status_code}).")
            with tmp_dest.open("wb") as handle:
                async for chunk in resp.aiter_bytes(chunk_size=65536):
                    total += len(chunk)
                    if total > max_bytes:
                        raise RuntimeError(f"Downloaded {label} exceeded maximum allowed size ({max_bytes // (1024 * 1024)} MB).")
                    handle.write(chunk)
        if total == 0:
            raise RuntimeError(f"Downloaded {label} is empty.")
        os.replace(tmp_dest, dest)
    except Exception:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise


async def _fetch_reference_image(url: str) -> tuple[bytes, str]:
    if not _is_valid_http_url(url):
        raise RuntimeError("TEACHER_REFERENCE_IMAGE_URL must be a valid http:// or https:// URL.")
    chunks = bytearray()
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=15.0)) as http:
        async with http.stream("GET", url, follow_redirects=True) as resp:
            if resp.status_code >= 400:
                raise RuntimeError(f"Could not fetch TEACHER_REFERENCE_IMAGE_URL (HTTP {resp.status_code}).")
            async for chunk in resp.aiter_bytes(chunk_size=65536):
                chunks.extend(chunk)
                if len(chunks) > MAX_REF_IMAGE_BYTES:
                    raise RuntimeError("TEACHER_REFERENCE_IMAGE_URL exceeds the 15 MB size limit.")
            header_mime = resp.headers.get("content-type", "")
    data = bytes(chunks)
    if not data:
        raise RuntimeError("TEACHER_REFERENCE_IMAGE_URL returned an empty body.")
    mime = _detect_image_mime_bytes(data, header_mime)
    return data, mime


async def _generate_scene_with_veo(
    cfg: ClassroomVideoConfig,
    scene: SceneState,
    teacher_profile: str,
    dest: Path,
) -> None:
    model_issue = _validate_video_model_id(cfg.veo_model)
    if model_issue:
        raise RuntimeError(model_issue)

    full_prompt = f"{teacher_profile}\nScene {scene.scene_index} ({scene.scene_type}): {scene.video_prompt}"
    if scene.board_text:
        full_prompt += f"\nExact text/equation visibly written in white chalk on the dark-green blackboard: {scene.board_text}"

    image_bytes: bytes | None = None
    image_mime: str | None = None
    if cfg.teacher_reference_image_url:
        image_bytes, image_mime = await _fetch_reference_image(cfg.teacher_reference_image_url)

    use_omni_interactions = cfg.veo_model.strip().lower().startswith("gemini-omni")

    def _run_video_sync() -> None:
        client = genai.Client(
            api_key=cfg.gemini_api_key,
            http_options={"api_version": "v1beta"},
        )

        if use_omni_interactions:
            if not hasattr(client, "interactions"):
                raise RuntimeError(
                    "Installed google-genai SDK does not include client.interactions for "
                    f"{cfg.veo_model}. Upgrade google-genai>=2.21.0 in backend/requirements.txt."
                )
            interaction_input: Any = full_prompt
            if image_bytes and image_mime:
                encoded_ref = base64.b64encode(image_bytes).decode("ascii")
                interaction_input = [
                    {"type": "text", "text": full_prompt},
                    {"type": "image", "data": encoded_ref, "mime_type": image_mime},
                ]

            def _create_interaction() -> Any:
                return client.interactions.create(
                    model=cfg.veo_model,
                    input=interaction_input,
                    response_format={
                        "type": "video",
                        "duration": f"{scene.duration_sec}s",
                        "resolution": "720p",
                        "aspect_ratio": "16:9",
                    },
                )

            interaction = _call_with_backoff_sync(
                _create_interaction,
                label=f"Gemini Omni scene {scene.scene_index}",
                max_retries=3,
                base_delay=3.0,
            )
            output_video = getattr(interaction, "output_video", None)
            video_data = getattr(output_video, "data", None) if output_video else None
            if not video_data:
                raise RuntimeError(
                    f"Gemini Omni ({cfg.veo_model}) returned no output_video bytes for scene {scene.scene_index}."
                )
            raw_bytes = video_data if isinstance(video_data, bytes) else base64.b64decode(video_data)
            if not raw_bytes:
                raise RuntimeError(f"Gemini Omni returned empty video bytes for scene {scene.scene_index}.")
            dest.write_bytes(raw_bytes)
            return

        # Legacy/custom generate_videos path for future GA models configured explicitly via env
        config_obj = types.GenerateVideosConfig(
            aspect_ratio="16:9",
            duration_seconds=scene.duration_sec,
            number_of_videos=1,
            person_generation="allow_adult",
        )
        kwargs: dict[str, Any] = {
            "model": cfg.veo_model,
            "prompt": full_prompt,
            "config": config_obj,
        }
        if image_bytes and image_mime:
            kwargs["image"] = types.Image(image_bytes=image_bytes, mime_type=image_mime)

        def _start_veo() -> Any:
            try:
                return client.models.generate_videos(**kwargs)
            except Exception as exc:
                err_lower = str(exc).lower()
                if "person_generation" in err_lower or "extra inputs" in err_lower or "unsupported" in err_lower:
                    kwargs["config"] = types.GenerateVideosConfig(
                        aspect_ratio="16:9",
                        duration_seconds=scene.duration_sec,
                        number_of_videos=1,
                    )
                    return client.models.generate_videos(**kwargs)
                raise

        operation = _call_with_backoff_sync(
            _start_veo,
            label=f"Veo scene {scene.scene_index}",
            max_retries=3,
            base_delay=3.0,
        )

        deadline = time.time() + PROVIDER_POLL_TIMEOUT_SEC
        while not operation.done:
            if time.time() > deadline:
                raise TimeoutError(f"Veo timed out generating scene {scene.scene_index}.")
            time.sleep(10)
            operation = client.operations.get(operation)

        op_error = getattr(operation, "error", None)
        if op_error:
            raise RuntimeError(f"Veo error on scene {scene.scene_index}: {_sanitize_error(op_error, cfg.secret_values())}")

        response = getattr(operation, "response", None)
        videos = getattr(response, "generated_videos", None) if response else None
        if not videos:
            raise RuntimeError(f"Veo returned no video for scene {scene.scene_index}.")

        video_obj = videos[0].video
        if getattr(video_obj, "video_bytes", None):
            dest.write_bytes(video_obj.video_bytes)
        else:
            client.files.download(file=video_obj)
            video_obj.save(str(dest))

    try:
        await asyncio.to_thread(_run_video_sync)
    except Exception as exc:
        raise RuntimeError(
            _format_video_provider_error(f"Gemini Video ({cfg.veo_model})", exc, cfg.secret_values())
        ) from exc
    if not dest.is_file() or dest.stat().st_size == 0:
        raise RuntimeError(f"Video provider produced an empty clip for scene {scene.scene_index}.")


async def _http_with_rate_limit_retry(
    http: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str],
    json_payload: dict[str, Any] | None = None,
    max_retries: int = 3,
    label: str = "provider API",
) -> httpx.Response:
    """Performs an HTTP request with bounded backoff for HTTP 429 rate limits."""
    for attempt in range(max_retries + 1):
        resp = await http.request(method, url, headers=headers, json=json_payload)
        if resp.status_code != 429 or attempt == max_retries:
            return resp
        retry_after_raw = resp.headers.get("retry-after", "").strip()
        try:
            wait_sec = min(20.0, max(2.0, float(retry_after_raw)))
        except ValueError:
            wait_sec = min(20.0, float(2 ** (attempt + 1)))
        logger.warning("Rate limited (429) calling %s; retrying in %.1fs (%d/%d)", label, wait_sec, attempt + 1, max_retries)
        await asyncio.sleep(wait_sec)
    raise RuntimeError(f"{label} remained rate limited after retries.")


async def _generate_scene_with_runway(
    cfg: ClassroomVideoConfig,
    scene: SceneState,
    teacher_profile: str,
    dest: Path,
) -> None:
    if not _is_valid_http_url(cfg.teacher_reference_image_url):
        raise RuntimeError("Runway requires a valid http/https TEACHER_REFERENCE_IMAGE_URL for teacher consistency.")

    full_prompt = f"{teacher_profile} {scene.video_prompt}"
    if scene.board_text:
        full_prompt += f" Write on dark-green blackboard in white chalk: {scene.board_text}"

    headers = {
        "Authorization": f"Bearer {cfg.runway_api_key}",
        "X-Runway-Version": RUNWAY_API_VERSION,
        "Content-Type": "application/json",
    }
    payload = {
        "promptImage": cfg.teacher_reference_image_url,
        "promptText": full_prompt[:1000],
        "model": cfg.runway_model,
        "ratio": RUNWAY_SUPPORTED_RATIO,
        "duration": 10 if scene.duration_sec >= 8 else 5,
    }
    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as http:
        start_resp = await _http_with_rate_limit_retry(
            http,
            "POST",
            f"{RUNWAY_API_BASE}/image_to_video",
            headers=headers,
            json_payload=payload,
            label="Runway image_to_video",
        )
        if start_resp.status_code >= 400:
            raise RuntimeError(
                f"Runway scene {scene.scene_index} failed (HTTP {start_resp.status_code}): "
                f"{_sanitize_error(start_resp.text, cfg.secret_values())}"
            )
        start_json = start_resp.json()
        task_id = str(start_json.get("id", "")).strip()
        if not task_id:
            raise RuntimeError(f"Runway did not return a task id for scene {scene.scene_index}.")

        deadline = time.time() + PROVIDER_POLL_TIMEOUT_SEC
        while time.time() < deadline:
            await asyncio.sleep(8)
            poll = await _http_with_rate_limit_retry(
                http,
                "GET",
                f"{RUNWAY_API_BASE}/tasks/{task_id}",
                headers=headers,
                label="Runway task status",
            )
            if poll.status_code >= 400:
                raise RuntimeError(
                    f"Runway status check failed (HTTP {poll.status_code}): "
                    f"{_sanitize_error(poll.text, cfg.secret_values())}"
                )
            data = poll.json()
            status = str(data.get("status", "")).upper()
            if status == "SUCCEEDED":
                outputs = data.get("output") or []
                if not outputs:
                    raise RuntimeError(f"Runway succeeded without output URL for scene {scene.scene_index}.")
                await _download_url_to_file(
                    http,
                    str(outputs[0]),
                    dest,
                    max_bytes=MAX_CLIP_BYTES,
                    label=f"Runway scene {scene.scene_index}",
                )
                return
            if status in {"FAILED", "CANCELLED"}:
                failure = _sanitize_error(data.get("failure") or data.get("failureCode") or status, cfg.secret_values())
                raise RuntimeError(f"Runway failed on scene {scene.scene_index}: {failure}")
        raise TimeoutError(f"Runway timed out generating scene {scene.scene_index}.")


async def _generate_voice_for_scene(
    cfg: ClassroomVideoConfig,
    scene: SceneState,
    language: str,
    dest: Path,
) -> bool:
    if cfg.tts_provider == "none":
        return False
    lang_lower = (language or "hi-IN").strip().lower()
    is_hindi = lang_lower.startswith("hi")
    is_english = lang_lower.startswith("en")
    if scene.narration_localized.strip() and not is_hindi and not is_english:
        text = scene.narration_localized.strip()
    else:
        text = (scene.narration_hi if is_hindi else scene.narration_en).strip()
    if not text:
        text = (scene.narration_en or scene.narration_hi or scene.narration_localized).strip()
    if not text:
        return False

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=15.0)) as http:
        if cfg.tts_provider == "elevenlabs":
            voice_id = (cfg.elevenlabs_voice_hi if is_hindi else cfg.elevenlabs_voice_en).strip()
            if not voice_id:
                voice_id = (cfg.elevenlabs_voice_en or cfg.elevenlabs_voice_hi).strip()
            if not voice_id:
                raise RuntimeError("ElevenLabs voice ID is missing. Set ELEVENLABS_VOICE_ID_EN or ELEVENLABS_VOICE_ID_HI.")
            resp = await _http_with_rate_limit_retry(
                http,
                "POST",
                f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}",
                headers={
                    "xi-api-key": cfg.elevenlabs_api_key,
                    "Content-Type": "application/json",
                    "Accept": "audio/mpeg",
                },
                json_payload={
                    "text": text[:2500],
                    "model_id": "eleven_multilingual_v2",
                },
                label="ElevenLabs TTS",
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"ElevenLabs TTS failed on scene {scene.scene_index} (HTTP {resp.status_code}): "
                    f"{_sanitize_error(resp.text, cfg.secret_values())}"
                )
            content_type = resp.headers.get("content-type", "").lower()
            if "json" in content_type or "html" in content_type or not resp.content:
                raise RuntimeError(f"ElevenLabs returned invalid audio payload for scene {scene.scene_index}.")
            dest.write_bytes(resp.content)
            return True

        if cfg.tts_provider == "openai":
            resp = await _http_with_rate_limit_retry(
                http,
                "POST",
                "https://api.openai.com/v1/audio/speech",
                headers={
                    "Authorization": f"Bearer {cfg.openai_api_key}",
                    "Content-Type": "application/json",
                },
                json_payload={
                    "model": cfg.openai_tts_model,
                    "voice": cfg.openai_tts_voice,
                    "input": text[:4000],
                    "response_format": "mp3",
                },
                label="OpenAI TTS",
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"OpenAI TTS failed on scene {scene.scene_index} (HTTP {resp.status_code}): "
                    f"{_sanitize_error(resp.text, cfg.secret_values())}"
                )
            content_type = resp.headers.get("content-type", "").lower()
            if "json" in content_type or "html" in content_type or not resp.content:
                raise RuntimeError(f"OpenAI TTS returned invalid audio payload for scene {scene.scene_index}.")
            dest.write_bytes(resp.content)
            return True

    raise RuntimeError(f"Unsupported TTS provider: {cfg.tts_provider}")


def _run_ffmpeg(args: list[str]) -> None:
    try:
        result = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args],
            capture_output=True,
            text=True,
            timeout=FFMPEG_TIMEOUT_SEC,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"FFmpeg timed out after {FFMPEG_TIMEOUT_SEC}s.") from exc
    if result.returncode != 0:
        err = _sanitize_error(result.stderr or result.stdout or "Unknown FFmpeg error")
        raise RuntimeError(f"FFmpeg failed: {err}")


def _probe_media_info(media_path: Path) -> dict[str, Any]:
    """Returns duration and stream presence using ffprobe (safe fallback if ffprobe is absent)."""
    info: dict[str, Any] = {"has_video": False, "has_audio": False, "duration": 0.0}
    if not media_path.is_file() or media_path.stat().st_size == 0:
        return info
    if not ffprobe_available():
        # Best-effort fallback using ffmpeg -i stderr
        try:
            proc = subprocess.run(
                ["ffmpeg", "-hide_banner", "-i", str(media_path)],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            stderr = proc.stderr or ""
            info["has_video"] = "Video:" in stderr
            info["has_audio"] = "Audio:" in stderr
            dur_match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr)
            if dur_match:
                h, m, s = int(dur_match.group(1)), int(dur_match.group(2)), float(dur_match.group(3))
                info["duration"] = h * 3600 + m * 60 + s
        except Exception:
            pass
        return info

    try:
        proc = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-print_format",
                "json",
                "-show_streams",
                "-show_format",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return info
        data = json.loads(proc.stdout or "{}")
        streams = data.get("streams", [])
        for stream in streams:
            codec_type = str(stream.get("codec_type", "")).lower()
            if codec_type == "video":
                info["has_video"] = True
            elif codec_type == "audio":
                info["has_audio"] = True
        fmt_dur = (data.get("format") or {}).get("duration")
        if fmt_dur is not None:
            info["duration"] = max(0.0, float(fmt_dur))
    except Exception:
        pass
    return info


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escapes a filesystem path for FFmpeg filter options like fontfile=... and textfile=..."""
    return str(path.resolve()).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _wrap_overlay_lines(text: str, width: int = 58, max_lines: int = 3) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").replace("\r", "\n")).strip()
    if not cleaned:
        return ""
    raw_lines: list[str] = []
    for part in (text or "").splitlines():
        p = part.strip()
        if not p:
            continue
        raw_lines.extend(textwrap.wrap(p, width=width, break_long_words=True, break_on_hyphens=False))
    if not raw_lines:
        raw_lines = textwrap.wrap(cleaned, width=width, break_long_words=True)
    return "\n".join(raw_lines[:max_lines])


def _build_blackboard_overlay_filter(job_dir: Path, scene: SceneState) -> str:
    """
    Renders a crisp, readable dark-green chalk overlay panel with accurate structured
    title/formula/board text so equations are never garbled by AI video pixels.
    Returns an empty filter string if FFmpeg lacks drawtext/drawbox or a font file.
    """
    title_text = _wrap_overlay_lines(scene.title or f"Scene {scene.scene_index}", width=52, max_lines=1)
    body_parts: list[str] = []
    if scene.formula and scene.formula.strip():
        body_parts.append(scene.formula.strip())
    if scene.board_text and scene.board_text.strip() and scene.board_text.strip() != scene.formula.strip():
        body_parts.append(scene.board_text.strip())
    body_text = _wrap_overlay_lines("\n".join(body_parts), width=62, max_lines=3)
    if not title_text and not body_text:
        return ""
    if not (_ffmpeg_has_filter("drawbox") and _ffmpeg_has_filter("drawtext")):
        return ""

    combined_sample = f"{title_text}\n{body_text}"
    font_path = _find_overlay_font(combined_sample)
    if font_path is None:
        return ""

    esc_font = _escape_ffmpeg_filter_path(font_path)
    filters = [
        # Dark-green chalkboard overlay band with crisp chalk-white border
        "drawbox=x=36:y=526:w=1208:h=162:color=0x0B2E22@0.86:t=fill",
        "drawbox=x=36:y=526:w=1208:h=162:color=0xDCEEE3@0.75:t=2",
    ]
    if title_text:
        title_file = job_dir / f"overlay_title_{scene.scene_index}.txt"
        title_file.write_text(title_text, encoding="utf-8")
        esc_title = _escape_ffmpeg_filter_path(title_file)
        filters.append(
            f"drawtext=fontfile='{esc_font}':textfile='{esc_title}':expansion=none:"
            f"x=62:y=542:fontsize=24:fontcolor=0xF5D76E:shadowcolor=black@0.5:shadowx=1:shadowy=1"
        )
    if body_text:
        body_file = job_dir / f"overlay_body_{scene.scene_index}.txt"
        body_file.write_text(body_text, encoding="utf-8")
        esc_body = _escape_ffmpeg_filter_path(body_file)
        y_pos = 580 if title_text else 556
        filters.append(
            f"drawtext=fontfile='{esc_font}':textfile='{esc_body}':expansion=none:"
            f"x=62:y={y_pos}:fontsize=28:fontcolor=white:line_spacing=10:"
            f"shadowcolor=black@0.55:shadowx=1:shadowy=1"
        )
    return ",".join(filters)


def _assemble_final_video(job_dir: Path, scenes: list[SceneState], output_path: Path) -> None:
    if not ffmpeg_available():
        raise RuntimeError(
            "FFmpeg is not installed on the server. Deploy with backend/Dockerfile or install FFmpeg."
        )

    normalized_files: list[Path] = []
    scale_vf = "scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=24,format=yuv420p"

    for scene in scenes:
        src_video = Path(scene.local_video_path)
        if not src_video.is_file() or src_video.stat().st_size == 0:
            raise RuntimeError(f"Missing video clip for scene {scene.scene_index}.")

        overlay_vf = _build_blackboard_overlay_filter(job_dir, scene)
        base_vf = f"{scale_vf},{overlay_vf}" if overlay_vf else scale_vf

        video_info = _probe_media_info(src_video)
        video_dur = float(video_info.get("duration") or scene.duration_sec or 6.0)
        norm_path = job_dir / f"norm_{scene.scene_index}.mp4"
        audio_path = Path(scene.local_audio_path) if scene.local_audio_path else None

        if audio_path and audio_path.is_file() and audio_path.stat().st_size > 0:
            # Separate TTS audio: match video/audio lengths cleanly without cutting narration short
            audio_info = _probe_media_info(audio_path)
            audio_dur = float(audio_info.get("duration") or 0.0)
            target_dur = max(video_dur, min(audio_dur, video_dur + 12.0)) if audio_dur > 0 else video_dur
            pad_extra = max(0.0, target_dur - video_dur)
            vf = f"{base_vf},tpad=stop_mode=clone:stop_duration={pad_extra:.2f}" if pad_extra > 0.1 else base_vf
            af = f"apad=whole_dur={target_dur:.2f}"

            _run_ffmpeg([
                "-i", str(src_video),
                "-i", str(audio_path),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-vf", vf,
                "-af", af,
                "-t", f"{target_dur:.2f}",
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-c:a", "aac",
                "-b:a", "128k",
                "-ar", "44100",
                "-ac", "2",
                "-movflags", "+faststart",
                str(norm_path),
            ])
        elif video_info.get("has_audio"):
            # Preserve native audio track generated by the video provider (e.g. Veo native audio)
            _run_ffmpeg([
                "-i", str(src_video),
                "-map", "0:v:0",
                "-map", "0:a:0",
                "-vf", base_vf,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-c:a", "aac",
                "-b:a", "128k",
                "-ar", "44100",
                "-ac", "2",
                "-movflags", "+faststart",
                str(norm_path),
            ])
        else:
            # Provider clip has no audio stream: add silent stereo track so concat streams stay aligned
            _run_ffmpeg([
                "-i", str(src_video),
                "-f", "lavfi",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-vf", base_vf,
                "-c:v", "libx264",
                "-preset", "veryfast",
                "-crf", "23",
                "-c:a", "aac",
                "-b:a", "128k",
                "-ar", "44100",
                "-ac", "2",
                "-shortest",
                "-movflags", "+faststart",
                str(norm_path),
            ])

        if not norm_path.is_file() or norm_path.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg produced an empty normalized clip for scene {scene.scene_index}.")
        normalized_files.append(norm_path)

    if len(normalized_files) == 1:
        _run_ffmpeg([
            "-i", str(normalized_files[0]),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_path),
        ])
    else:
        concat_list = job_dir / "concat.txt"
        concat_lines: list[str] = []
        for norm_file in normalized_files:
            escaped = str(norm_file.resolve()).replace("'", "'\\''")
            concat_lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(concat_lines) + "\n", encoding="utf-8")
        _run_ffmpeg([
            "-f", "concat",
            "-safe", "0",
            "-i", str(concat_list),
            "-c", "copy",
            "-movflags", "+faststart",
            str(output_path),
        ])

    # Verify the final output is a real playable MP4 before allowing COMPLETED
    final_info = _probe_media_info(output_path)
    if not output_path.is_file() or output_path.stat().st_size < 1024:
        raise RuntimeError("Final assembled classroom video is missing or too small to be playable.")
    if not final_info.get("has_video"):
        raise RuntimeError("Final assembled file does not contain a valid video stream.")
    if final_info.get("duration", 0.0) <= 0.1 and ffprobe_available():
        raise RuntimeError("Final assembled video reported zero duration.")


async def _run_pipeline(
    job: ClassroomVideoJobState,
    cfg: ClassroomVideoConfig,
    max_scenes: int,
    on_completed: Any = None,
    on_failed: Any = None,
    subtitle_language: str = "",
) -> None:
    try:
        job_dir = _safe_job_dir(job.job_id)
        job_dir.mkdir(parents=True, exist_ok=True)

        job.status = "PLANNING"
        job.current_stage = "Planning realistic 16:9 chalk-writing scenes for AI Teacher Riya..."
        job.progress_percent = 8
        _persist_job(job)

        plan = await asyncio.to_thread(
            _plan_scenes_with_gemini,
            cfg,
            job.question,
            job.subject,
            job.language,
            max_scenes,
            job.provider,
        )
        job.topic = str(plan.get("topic") or job.question[:60]).strip()
        job.script_en = str(plan.get("script_en") or "").strip()
        job.script_hi = str(plan.get("script_hi") or "").strip()
        job.final_answer = str(plan.get("final_answer") or "").strip()
        job.scenes = [
            SceneState(
                scene_index=int(item.get("scene_index", i)),
                title=str(item.get("title") or f"Scene {i}").strip(),
                scene_type=str(item.get("scene_type") or "WRITE_STEP").strip().upper(),
                board_text=str(item.get("board_text") or "").strip(),
                formula=str(item.get("formula") or "").strip(),
                video_prompt=str(item.get("video_prompt") or "").strip(),
                narration_en=str(item.get("narration_en") or "").strip(),
                narration_hi=str(item.get("narration_hi") or "").strip(),
                narration_localized=str(item.get("narration_localized") or "").strip(),
                duration_sec=_safe_duration(item.get("duration_sec", 6), job.provider),
            )
            for i, item in enumerate(plan["scenes"], start=1)
        ]

        job.status = "GENERATING_SCENES"
        _persist_job(job)
        total = max(1, len(job.scenes))
        for idx, scene in enumerate(job.scenes):
            scene.status = "GENERATING"
            scene.progress_percent = 15
            job.current_stage = f"Generating realistic classroom scene {idx + 1}/{total}: {scene.title}"
            job.progress_percent = 12 + int((idx / total) * 58)
            _persist_job(job)

            clip_path = job_dir / f"scene_{scene.scene_index}.mp4"
            if job.provider == "veo":
                await _generate_scene_with_veo(cfg, scene, job.teacher_profile, clip_path)
            else:
                await _generate_scene_with_runway(cfg, scene, job.teacher_profile, clip_path)

            scene.local_video_path = str(clip_path)
            scene.status = "READY"
            scene.progress_percent = 100
            _persist_job(job)

        if cfg.tts_provider != "none":
            job.status = "GENERATING_VOICE"
            _persist_job(job)
            for idx, scene in enumerate(job.scenes):
                scene.status = "VOICE"
                job.current_stage = f"Synthesizing female voice for scene {idx + 1}/{total}..."
                job.progress_percent = 72 + int((idx / total) * 14)
                _persist_job(job)

                audio_path = job_dir / f"voice_{scene.scene_index}.mp3"
                has_audio = await _generate_voice_for_scene(cfg, scene, job.language, audio_path)
                if has_audio:
                    scene.local_audio_path = str(audio_path)
                scene.status = "READY"
                _persist_job(job)

        job.status = "MERGING_VIDEO"
        job.current_stage = "Synchronizing voice, blackboard formulas & subtitles with FFmpeg..."
        job.progress_percent = 90
        _persist_job(job)

        final_mp4 = job_dir / "final_lesson.mp4"
        await asyncio.to_thread(_assemble_final_video, job_dir, job.scenes, final_mp4)

        srt_path = job_dir / "subtitles.srt"
        await asyncio.to_thread(write_srt_file, job.scenes, subtitle_language or job.language, srt_path)

        job.final_video_path = str(final_mp4)
        job.final_video_url = f"/videos/{job.job_id}"
        job.status = "COMPLETED"
        job.current_stage = "Realistic classroom lesson video ready"
        job.progress_percent = 100
        job.message = f"Combined {total} classroom scene(s) with subtitles into one synchronized 16:9 MP4 video."
        _persist_job(job)
        if callable(on_completed):
            try:
                on_completed(job.job_id, job.final_video_url, f"/videos/{job.job_id}/subtitles.srt")
            except Exception as cb_exc:
                logger.warning("on_completed hook error for %s: %s", job.job_id, cb_exc)
        logger.info("Classroom video job %s completed (%d scenes, %d bytes)", job.job_id, total, final_mp4.stat().st_size)
    except Exception as exc:
        safe_err = _sanitize_error(exc, cfg.secret_values())
        logger.error("Classroom video job %s failed: %s", job.job_id, safe_err)
        job.status = "FAILED"
        job.current_stage = "Video generation failed"
        job.error = safe_err
        job.message = safe_err
        for scene in job.scenes:
            if scene.status in {"GENERATING", "VOICE"}:
                scene.status = "FAILED"
                scene.error = safe_err
        _persist_job(job)
        if callable(on_failed):
            try:
                on_failed(job.job_id, safe_err)
            except Exception as cb_exc:
                logger.warning("on_failed hook error for %s: %s", job.job_id, cb_exc)
    finally:
        BACKGROUND_TASKS.pop(job.job_id, None)


def start_classroom_video_job(
    question: str,
    subject: str,
    language: str,
    max_scenes: int = 3,
    subtitle_language: str = "",
    job_id_override: str = "",
    on_completed: Any = None,
    on_failed: Any = None,
) -> ClassroomVideoJobState:
    clean_q = (question or "").strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    if len(clean_q) > 1000:
        raise HTTPException(status_code=400, detail="Question must be 1000 characters or fewer.")

    cfg = ClassroomVideoConfig()
    readiness = check_classroom_video_readiness()
    if not cfg.gemini_api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY is missing. Gemini is required to solve the question and plan classroom scenes.",
        )
    if not readiness["provider"]:
        raise HTTPException(status_code=503, detail=readiness["note"])
    if not readiness["tts_ready"]:
        raise HTTPException(status_code=503, detail=readiness["tts_note"])
    if not ffmpeg_available():
        raise HTTPException(
            status_code=503,
            detail="FFmpeg is not installed on the server. Deploy with backend/Dockerfile or install FFmpeg before generating classroom videos.",
        )

    active_count = len(BACKGROUND_TASKS)
    if active_count >= MAX_CONCURRENT_VIDEO_JOBS:
        raise HTTPException(
            status_code=429,
            detail=f"Server is already rendering {active_count} classroom video job(s). Please retry shortly.",
        )

    safe_scenes = max(1, min(6, int(max_scenes)))
    job_id = job_id_override if is_valid_job_id(job_id_override) else uuid.uuid4().hex
    job = ClassroomVideoJobState(
        job_id=job_id,
        question=clean_q,
        subject=(subject or "").strip() or "General",
        language=(language or "").strip() or "hi-IN",
        provider=str(readiness["provider"]),
        tts_provider=cfg.tts_provider,
    )
    JOBS[job_id] = job
    _persist_job(job)

    task = asyncio.create_task(
        _run_pipeline(
            job,
            cfg,
            safe_scenes,
            on_completed=on_completed,
            on_failed=on_failed,
            subtitle_language=subtitle_language or language,
        )
    )
    BACKGROUND_TASKS[job_id] = task
    logger.info("Started classroom video job %s (provider=%s, tts=%s, scenes=%d)", job_id, job.provider, job.tts_provider, safe_scenes)
    return job


def get_classroom_video_job(job_id: str) -> ClassroomVideoJobState:
    clean_id = (job_id or "").strip()
    if not is_valid_job_id(clean_id):
        raise HTTPException(status_code=400, detail="Invalid classroom video job_id (expected 32 lowercase hex characters).")
    job = JOBS.get(clean_id)
    if job is not None and job.status == "COMPLETED":
        try:
            final_mp4 = _safe_job_dir(clean_id) / "final_lesson.mp4"
            if not final_mp4.is_file() or final_mp4.stat().st_size == 0:
                job.status = "FAILED"
                job.current_stage = "Video file unavailable"
                job.final_video_url = ""
                job.error = "Completed video file is missing from server storage (ephemeral disk may have reset). Please regenerate."
                job.message = job.error
                _persist_job(job)
        except ValueError:
            pass
    if job is None:
        job = _load_job_from_disk(clean_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Classroom video job not found.")
    return job


def get_final_video_file(job_id: str) -> Path:
    clean_id = (job_id or "").strip()
    if not is_valid_job_id(clean_id):
        raise HTTPException(status_code=400, detail="Invalid video job_id.")
    path = (VIDEO_STORAGE_DIR / clean_id / "final_lesson.mp4").resolve()
    if VIDEO_STORAGE_DIR not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid video path.")
    if not path.is_file() or path.stat().st_size == 0:
        raise HTTPException(status_code=404, detail="Generated classroom video is not ready or missing.")
    return path


def get_subtitle_file(job_id: str) -> Path:
    clean_id = (job_id or "").strip()
    if not is_valid_job_id(clean_id):
        raise HTTPException(status_code=400, detail="Invalid video job_id.")
    path = (VIDEO_STORAGE_DIR / clean_id / "subtitles.srt").resolve()
    if VIDEO_STORAGE_DIR not in path.parents:
        raise HTTPException(status_code=400, detail="Invalid subtitle path.")
    if not path.is_file() or path.stat().st_size == 0:
        raise HTTPException(status_code=404, detail="Subtitles for this video are not ready or missing.")
    return path
