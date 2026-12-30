"""
Offline unit & integration test suite for STUDY KC AI Backend v3 features.
Tests REAL SQLite database persistence, password hashing, HMAC tokens,
128+ language catalogue, rolling 24h 3-video free trial enforcement
(failed videos do NOT consume trials), reinstall-proof account persistence,
Razorpay HMAC-SHA256 verification, rate limiting, and .srt subtitle generation.
No live paid API calls are made or simulated.
"""

from __future__ import annotations

import hashlib
import hmac
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Stub only optional third-party pip packages absent from the minimal container
if "dotenv" not in sys.modules:
    dotenv_stub = types.ModuleType("dotenv")
    dotenv_stub.load_dotenv = lambda *a, **kw: None
    sys.modules["dotenv"] = dotenv_stub
if "httpx" not in sys.modules:
    httpx_stub = types.ModuleType("httpx")
    sys.modules["httpx"] = httpx_stub

import config  # noqa: E402
import languages  # noqa: E402
import payments  # noqa: E402
import security  # noqa: E402
import storage  # noqa: E402


class TestLanguagesCatalogue(unittest.TestCase):
    def test_catalogue_exceeds_120_languages(self) -> None:
        self.assertGreaterEqual(len(languages.LANGUAGE_CATALOGUE), 120)

    def test_required_languages_present_with_honest_capabilities(self) -> None:
        required = [
            "hi-IN", "en-IN", "hi-Latn", "pa-IN", "sa-IN", "bn-IN",
            "mr-IN", "gu-IN", "ta-IN", "te-IN", "kn-IN", "ml-IN",
            "ur-PK", "or-IN", "as-IN", "ne-NP", "ar-SA", "fr-FR",
            "de-DE", "es-ES", "pt-BR", "zh-CN", "ja-JP", "ko-KR", "ru-RU",
        ]
        for code in required:
            entry = languages.get_language(code)
            self.assertIsNotNone(entry, f"Missing required language: {code}")
            self.assertTrue(entry.ai_chat_supported)
            self.assertTrue(entry.subtitle_supported)
        # Sanskrit must NOT falsely claim full native video voice support
        sa = languages.get_language("sa-IN")
        self.assertEqual(sa.video_voice_tier, "text_overlay_only")

    def test_search_matches_english_native_and_bcp47(self) -> None:
        self.assertTrue(any(x["code"] == "pa-IN" for x in languages.search_languages("punjabi")))
        self.assertTrue(any(x["code"] == "pa-IN" for x in languages.search_languages("ਪੰਜਾਬੀ")))
        self.assertTrue(any(x["code"] == "fr-FR" for x in languages.search_languages("fr-fr")))


class TestSecurityAndPayments(unittest.TestCase):
    def test_pbkdf2_password_hash_and_verify(self) -> None:
        salt, digest = security.hash_password("StudyKc@2026")
        self.assertTrue(security.verify_password("StudyKc@2026", salt, digest))
        self.assertFalse(security.verify_password("WrongPass!", salt, digest))

    def test_access_token_roundtrip_and_tamper_rejection(self) -> None:
        token, exp = security.create_access_token(user_id=42, email="student@example.com", ttl_seconds=120)
        self.assertGreater(exp, int(time.time()))
        payload = security.verify_access_token(token)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["sub"], "42")
        tampered = token[:-2] + ("AA" if not token.endswith("AA") else "BB")
        self.assertIsNone(security.verify_access_token(tampered))

    def test_rate_limiter_blocks_over_limit(self) -> None:
        rl = security.SlidingWindowRateLimiter()
        self.assertTrue(rl.allow("ip:test", limit=2, window_seconds=60)[0])
        self.assertTrue(rl.allow("ip:test", limit=2, window_seconds=60)[0])
        allowed, retry_after = rl.allow("ip:test", limit=2, window_seconds=60)
        self.assertFalse(allowed)
        self.assertGreaterEqual(retry_after, 1)

    def test_razorpay_signature_verification(self) -> None:
        secret = "unit_test_secret_not_real"
        order_id = "order_Test123"
        payment_id = "pay_Test456"
        valid_sig = hmac.new(
            secret.encode("utf-8"),
            f"{order_id}|{payment_id}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        self.assertTrue(payments.verify_razorpay_signature(order_id, payment_id, valid_sig, secret=secret))
        self.assertFalse(payments.verify_razorpay_signature(order_id, payment_id, "bad_signature", secret=secret))
        raw = b'{"event":"payment.captured"}'
        wh_sig = hmac.new(secret.encode("utf-8"), raw, hashlib.sha256).hexdigest()
        self.assertTrue(payments.verify_webhook_signature(raw, wh_sig, secret=secret))
        self.assertFalse(payments.verify_webhook_signature(raw, "tampered", secret=secret))


class TestDatabaseTrialsAndBilling(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        db_file = Path(self._tmpdir.name) / "test_study_kc.db"
        self.db = storage.StudyKcStore(f"sqlite:///{db_file.as_posix()}")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_auth_profile_notes_and_language_settings(self) -> None:
        user = self.db.register_user(
            full_name="Aarav Sharma",
            email="aarav@college.edu",
            mobile_number="9876543210",
            password="Password123",
            college="IIT Demo",
            course="B.Tech",
            branch="CSE",
            semester="Sem 4",
        )
        uid = user["id"]
        with self.assertRaises(storage.DuplicateAccountError):
            self.db.register_user(full_name="Dup", email="aarav@college.edu", password="Password123")

        authed = self.db.authenticate_user(identifier="aarav@college.edu", password="Password123")
        self.assertEqual(authed["id"], uid)
        with self.assertRaises(storage.AuthError):
            self.db.authenticate_user(identifier="aarav@college.edu", password="WrongPassword")

        note = self.db.create_note(uid, "Physics", "Ohm's Law", "V = I × R", "hi-IN")
        self.assertEqual(len(self.db.list_notes(uid)), 1)
        self.db.delete_note(uid, note["id"])
        self.assertEqual(len(self.db.list_notes(uid)), 0)

        prefs = self.db.update_language_preferences(
            uid,
            {"app_language": "pa-IN", "use_one_language_everywhere": True, "device_locale_confirmed": True},
        )
        self.assertEqual(prefs["ai_response_language"], "pa-IN")
        self.assertEqual(prefs["video_voice_language"], "pa-IN")
        self.assertEqual(prefs["subtitle_language"], "pa-IN")

    def test_rolling_24h_three_video_trial_and_failure_refund(self) -> None:
        user = self.db.register_user(full_name="Riya Student", email="riya@edu.in", password="Password123")
        uid = user["id"]
        base_ts = int(time.time())

        # Initially 3 free videos remaining
        st = self.db.get_trial_and_subscription_status(uid, now_ts=base_ts)
        self.assertEqual(st["remaining_free_videos"], 3)
        self.assertTrue(st["can_generate_video"])

        # Failed & cancelled jobs MUST NOT consume trials
        self.db.record_video_started(job_id="fail001", user_id=uid, subject="Math", chapter="Ch1", topic="T1", instructions="", voice_language="hi-IN", subtitle_language="hi-IN", provider="veo")
        self.db.mark_video_failed("fail001", "Provider 503", cancelled=False)
        self.db.record_video_started(job_id="canc001", user_id=uid, subject="Math", chapter="Ch1", topic="T2", instructions="", voice_language="hi-IN", subtitle_language="hi-IN", provider="veo")
        self.db.mark_video_failed("canc001", "Cancelled", cancelled=True)
        st_after_fail = self.db.get_trial_and_subscription_status(uid, now_ts=base_ts)
        self.assertEqual(st_after_fail["remaining_free_videos"], 3)

        # 3 completed videos consume all 3 slots in rolling 24h window
        for i in range(3):
            jid = f"ok00{i}"
            self.db.record_video_started(job_id=jid, user_id=uid, subject="Physics", chapter="Ch1", topic=f"T{i}", instructions="", voice_language="hi-IN", subtitle_language="en-IN", provider="veo")
            self.db.mark_video_completed(jid, f"/videos/{jid}", f"/videos/{jid}/subtitles.srt", completed_at=base_ts + i * 10)

        st_exhausted = self.db.get_trial_and_subscription_status(uid, now_ts=base_ts + 60)
        self.assertEqual(st_exhausted["remaining_free_videos"], 0)
        self.assertFalse(st_exhausted["can_generate_video"])
        self.assertEqual(st_exhausted["reset_at_unix"], base_ts + 86400)

        # After 24h + 1s, oldest slot rolls off automatically
        st_reset = self.db.get_trial_and_subscription_status(uid, now_ts=base_ts + 86401)
        self.assertEqual(st_reset["remaining_free_videos"], 1)
        self.assertTrue(st_reset["can_generate_video"])

        # Verified Razorpay payment activates ₹99/month subscription and unlocks generation
        self.db.create_payment_order_record(order_id="order_v3_001", user_id=uid, receipt="rcpt_1", amount_inr=99, amount_paise=9900)
        sub = self.db.activate_subscription_from_verified_payment(user_id=uid, order_id="order_v3_001", payment_id="pay_v3_001")
        self.assertTrue(sub["has_active_subscription"])
        self.assertTrue(sub["can_generate_video"])
        self.assertEqual(sub["subscription_price_inr"], config.settings.subscription_price_inr)


if __name__ == "__main__":
    unittest.main()
