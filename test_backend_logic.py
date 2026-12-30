"""
Offline stdlib unit tests for STUDY KC AI Backend (v2.3.0).

Tests:
1. Multilingual detection, explicit switch commands, and strict language persistence (20+ languages).
2. Teacher payload normalization (EN, HI, EN_HI, PA, UR, FR).
3. Retired / Vertex-only video model detection (veo-2.0, veo-3.1-preview, veo-3.1-generate-001).
4. Transient 503/429 error classification and exponential backoff retries.
5. Secret sanitization (API keys, Bearer tokens, AIza/sk- patterns).
6. Real FFmpeg 1280x720 24fps H.264/AAC assembly with structured blackboard chalk overlay + ffprobe verification.

Uses lightweight sys.modules stubs ONLY when optional third-party pip packages
(fastapi, httpx, pydantic, dotenv, google-genai) are not installed in the test environment.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _install_missing_stubs() -> None:
    if "dotenv" not in sys.modules:
        try:
            import dotenv  # noqa: F401
        except ImportError:
            m = types.ModuleType("dotenv")
            m.load_dotenv = lambda *a, **kw: None
            sys.modules["dotenv"] = m

    if "httpx" not in sys.modules:
        try:
            import httpx  # noqa: F401
        except ImportError:
            m = types.ModuleType("httpx")
            m.AsyncClient = object
            m.Response = object
            m.Timeout = lambda *a, **kw: None
            sys.modules["httpx"] = m

    if "pydantic" not in sys.modules:
        try:
            import pydantic  # noqa: F401
        except ImportError:
            m = types.ModuleType("pydantic")

            class _BaseModel:
                def __init__(self, **kwargs):
                    for k, v in kwargs.items():
                        setattr(self, k, v)

            m.BaseModel = _BaseModel
            m.Field = lambda default=None, **kw: default
            sys.modules["pydantic"] = m

    if "fastapi" not in sys.modules:
        try:
            import fastapi  # noqa: F401
        except ImportError:
            fa = types.ModuleType("fastapi")

            class _HTTPException(Exception):
                def __init__(self, status_code: int, detail: str = ""):
                    super().__init__(detail)
                    self.status_code = status_code
                    self.detail = detail

            class _FastAPI:
                def __init__(self, title: str = "", version: str = ""):
                    self.title = title
                    self.version = version

                def add_middleware(self, *a, **kw):
                    pass

                def exception_handler(self, *a, **kw):
                    return lambda fn: fn

                def get(self, *a, **kw):
                    return lambda fn: fn

                def post(self, *a, **kw):
                    return lambda fn: fn

                def head(self, *a, **kw):
                    return lambda fn: fn

                def put(self, *a, **kw):
                    return lambda fn: fn

                def delete(self, *a, **kw):
                    return lambda fn: fn

                def include_router(self, *a, **kw):
                    pass

            class _APIRouter(_FastAPI):
                def __init__(self, *a, **kw):
                    pass

            fa.FastAPI = _FastAPI
            fa.APIRouter = _APIRouter
            fa.HTTPException = _HTTPException
            fa.File = lambda *a, **kw: None
            fa.Form = lambda default=None, **kw: default
            fa.Header = lambda default=None, **kw: default
            fa.Depends = lambda dep=None: dep
            fa.Query = lambda default=None, **kw: default
            fa.Request = object
            fa.UploadFile = object
            sys.modules["fastapi"] = fa

            mw = types.ModuleType("fastapi.middleware")
            cors = types.ModuleType("fastapi.middleware.cors")
            cors.CORSMiddleware = object
            sys.modules["fastapi.middleware"] = mw
            sys.modules["fastapi.middleware.cors"] = cors

            resp = types.ModuleType("fastapi.responses")
            resp.FileResponse = object
            resp.JSONResponse = object
            resp.Response = object
            sys.modules["fastapi.responses"] = resp

    if "google" not in sys.modules:
        try:
            from google import genai  # noqa: F401
        except ImportError:
            g = types.ModuleType("google")
            genai = types.ModuleType("google.genai")
            gtypes = types.ModuleType("google.genai.types")
            genai.Client = object
            genai.types = gtypes
            g.genai = genai
            sys.modules["google"] = g
            sys.modules["google.genai"] = genai
            sys.modules["google.genai.types"] = gtypes


_install_missing_stubs()

import classroom_video as cv  # noqa: E402
import main as backend_main  # noqa: E402


class TestMultilingualResolution(unittest.TestCase):
    def test_explicit_language_switches(self) -> None:
        self.assertEqual(backend_main._resolve_response_language("Answer me in Punjabi: what is gravity?", "EN"), "PA")
        self.assertEqual(backend_main._resolve_response_language("मुझे हिंदी में जवाब दो", "EN"), "HI")
        self.assertEqual(backend_main._resolve_response_language("Explain in English", "PA"), "EN")
        self.assertEqual(backend_main._resolve_response_language("مجھے اردو میں سمجھاؤ", "EN"), "UR")
        self.assertEqual(backend_main._resolve_response_language("Explain in Tamil", "HI"), "TA")
        self.assertEqual(backend_main._resolve_response_language("Explain in French", "AUTO"), "FR")
        self.assertEqual(backend_main._resolve_response_language("Answer in both English and Hindi", "PA"), "EN_HI")

    def test_language_persistence_without_auto_switch(self) -> None:
        # Once persisted as Punjabi, an English question must stay in Punjabi!
        self.assertEqual(backend_main._resolve_response_language("What is Newton's second law?", "pa-IN"), "PA")
        # Once persisted as Hindi, an English question must stay in Hindi!
        self.assertEqual(backend_main._resolve_response_language("Solve 2x + 4 = 10", "hi-IN"), "HI")
        # Once persisted as Urdu, Latin text stays Urdu!
        self.assertEqual(backend_main._resolve_response_language("Explain photosynthesis", "ur-PK"), "UR")

    def test_unicode_script_detection_in_auto_mode(self) -> None:
        self.assertEqual(backend_main._resolve_response_language("ਓਮ ਦਾ ਨਿਯਮ ਕੀ ਹੈ?", "AUTO"), "PA")
        self.assertEqual(backend_main._resolve_response_language("ਓਮ ਦਾ ਨਿਯਮ", "AUTO"), "PA")
        self.assertEqual(backend_main._resolve_response_language("ओम का नियम क्या है?", "AUTO"), "HI")
        self.assertEqual(backend_main._resolve_response_language("اوہم کا قانون کیا ہے؟", "AUTO"), "UR")
        self.assertEqual(backend_main._resolve_response_language("ওহমের সূত্র কী?", "AUTO"), "BN")
        self.assertEqual(backend_main._resolve_response_language("ஓம் விதி என்றால் என்ன?", "AUTO"), "TA")
        self.assertEqual(backend_main._resolve_response_language("ఓం నియమం ఏమిటి?", "AUTO"), "TE")
        self.assertEqual(backend_main._resolve_response_language("オームの法則とは何ですか？", "AUTO"), "JA")
        self.assertEqual(backend_main._resolve_response_language("欧姆定律是什么？", "AUTO"), "ZH")

    def test_supported_language_count(self) -> None:
        for required in ("EN", "HI", "PA", "SA", "UR", "BN", "MR", "GU", "TA", "TE", "KN", "ML", "OR", "AS", "NE", "FR", "DE", "ES", "AR", "ZH", "JA"):
            self.assertIn(required, backend_main._SUPPORTED_LANGUAGES)

    def test_normalize_teacher_payload_localized(self) -> None:
        payload = {
            "title": "ਓਮ ਦਾ ਨਿਯਮ",
            "localized_explanation": "ਵੋਲਟੇਜ ਕਰੰਟ ਦੇ ਸਮਾਨੁਪਾਤੀ ਹੁੰਦਾ ਹੈ।",
            "english_explanation": "should be cleared",
            "hindi_explanation": "should be cleared",
            "formula": "V = I × R",
            "final_answer": "10 V",
        }
        out = backend_main._normalize_teacher_payload(payload, "PA")
        self.assertEqual(out["localized_explanation"], "ਵੋਲਟੇਜ ਕਰੰਟ ਦੇ ਸਮਾਨੁਪਾਤੀ ਹੁੰਦਾ ਹੈ।")
        self.assertEqual(out["english_explanation"], "")
        self.assertEqual(out["hindi_explanation"], "")
        self.assertEqual(out["language"], "PA")
        self.assertEqual(out["language_code"], "pa-IN")
        self.assertEqual(out["language_name"], "Punjabi")


class TestVideoModelAndErrors(unittest.TestCase):
    def test_retired_and_vertex_models_flagged(self) -> None:
        self.assertIsNotNone(cv._validate_video_model_id("veo-2.0-generate-001"))
        self.assertIsNotNone(cv._validate_video_model_id("veo-3.1-generate-preview"))
        self.assertIsNotNone(cv._validate_video_model_id("veo-3.1-fast-generate-preview"))
        self.assertIsNotNone(cv._validate_video_model_id("veo-3.1-generate-001"))
        self.assertIsNone(cv._validate_video_model_id("gemini-omni-1.2-flash"))

    def test_default_model_is_active_omni(self) -> None:
        prev_veo = os.environ.pop("VEO_MODEL", None)
        prev_gem = os.environ.pop("GEMINI_VIDEO_MODEL", None)
        try:
            cfg = cv.ClassroomVideoConfig()
            self.assertEqual(cfg.veo_model, "gemini-omni-1.2-flash")
        finally:
            if prev_veo is not None:
                os.environ["VEO_MODEL"] = prev_veo
            if prev_gem is not None:
                os.environ["GEMINI_VIDEO_MODEL"] = prev_gem

    def test_retry_on_transient_503_then_succeed(self) -> None:
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 2:
                raise RuntimeError("503 UNAVAILABLE: model overloaded")
            return "ok"

        result = backend_main._call_gemini_with_retry(flaky, max_retries=2, base_delay=0.01)
        self.assertEqual(result, "ok")
        self.assertEqual(calls["n"], 2)

    def test_no_retry_on_invalid_key(self) -> None:
        calls = {"n": 0}

        def auth_fail():
            calls["n"] += 1
            raise RuntimeError("401 API_KEY_INVALID")

        with self.assertRaises(RuntimeError):
            backend_main._call_gemini_with_retry(auth_fail, max_retries=3, base_delay=0.01)
        self.assertEqual(calls["n"], 1)

    def test_secret_sanitization(self) -> None:
        dirty = "Error with AIzaSyDUMMYKEY12345678901234567890 and Bearer secret_token_123456 and sk-1234567890abcdef1234"
        clean = backend_main._sanitize_error(dirty)
        self.assertNotIn("AIzaSy", clean)
        self.assertNotIn("secret_token_123456", clean)
        self.assertNotIn("sk-1234567890abcdef1234", clean)
        self.assertIn("[REDACTED]", clean)

    def test_math_cleaning(self) -> None:
        cleaned = backend_main._clean_math_markdown(r"**Result:** $\frac{a+b}{2} \times \sqrt{x^2 + 1}$")
        self.assertNotIn("**", cleaned)
        self.assertNotIn("\\frac", cleaned)
        self.assertNotIn("$", cleaned)
        self.assertIn("×", cleaned)
        self.assertIn("√", cleaned)


class TestFfmpegBlackboardOverlay(unittest.TestCase):
    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg/ffprobe required")
    def test_assemble_video_with_structured_chalk_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            job_dir = Path(tmp)
            src1 = job_dir / "scene_1.mp4"
            src2 = job_dir / "scene_2.mp4"
            out = job_dir / "final_lesson.mp4"

            for src, color in ((src1, "0x1E3A8A"), (src2, "0x0F5132")):
                proc = subprocess.run(
                    [
                        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                        "-f", "lavfi", "-i", f"color=c={color}:s=640x360:d=1.2:r=24",
                        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                        "-shortest", "-c:v", "libx264", "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)

            scenes = [
                cv.SceneState(
                    scene_index=1,
                    title="Ohm's Law (100% Exact)",
                    scene_type="WRITE_FORMULA",
                    board_text="Voltage = Current × Resistance: 2 A × 5 Ω = 10 V",
                    formula="V = I × R",
                    video_prompt="teacher writes V=I*R",
                    narration_en="Voltage equals current times resistance.",
                    narration_hi="वोल्टेज बराबर धारा गुणा प्रतिरोध।",
                    duration_sec=1,
                    local_video_path=str(src1),
                ),
                cv.SceneState(
                    scene_index=2,
                    title="Final Result",
                    scene_type="CONCLUSION",
                    board_text="Given I = 2 A, R = 5 Ω => V = 10 V",
                    formula="a² + b² = c²",
                    video_prompt="teacher explains final result",
                    narration_en="So V is 10 volts.",
                    narration_hi="अतः V = 10 वोल्ट।",
                    duration_sec=1,
                    local_video_path=str(src2),
                ),
            ]

            self.assertTrue(cv._check_blackboard_overlay_ready())
            cv._assemble_final_video(job_dir, scenes, out)
            self.assertTrue(out.is_file())
            self.assertGreater(out.stat().st_size, 5000)

            info = cv._probe_media_info(out)
            self.assertTrue(info["has_video"])
            self.assertTrue(info["has_audio"])
            self.assertGreater(info["duration"], 1.8)

            # Confirm exact 1280x720 16:9 output dimensions
            probe = subprocess.run(
                [
                    "ffprobe", "-v", "error", "-select_streams", "v:0",
                    "-show_entries", "stream=width,height,codec_name",
                    "-of", "csv=p=0", str(out),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(probe.returncode, 0)
            self.assertIn("h264,1280,720", probe.stdout.strip())


if __name__ == "__main__":
    unittest.main()
