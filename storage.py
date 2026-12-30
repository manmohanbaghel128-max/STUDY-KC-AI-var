"""
Database persistence layer for STUDY KC AI (No Firebase).

Uses SQLAlchemy 2.0 ORM for PostgreSQL (production via DATABASE_URL) or SQLite (dev)
when sqlalchemy is installed, with an identical parameterized stdlib sqlite3 implementation
so offline environments and tests execute real SQL queries against a real database file.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from typing import Any

try:
    from config import settings as _cfg
    from security import hash_password, verify_password
except ImportError:
    from .config import settings as _cfg  # type: ignore
    from .security import hash_password, verify_password  # type: ignore

ROLLING_WINDOW_SECONDS = 24 * 60 * 60  # 24 hours


class DuplicateAccountError(ValueError):
    """Raised when email or mobile number is already registered."""


class AuthError(ValueError):
    """Raised when credentials are invalid."""


class NotFoundError(LookupError):
    """Raised when a requested record does not exist or is not owned by the caller."""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS student_users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT UNIQUE,
    mobile_number TEXT UNIQUE,
    password_salt TEXT NOT NULL,
    password_hash TEXT NOT NULL,
    profile_photo_url TEXT NOT NULL DEFAULT '',
    college TEXT NOT NULL DEFAULT '',
    course TEXT NOT NULL DEFAULT 'B.Tech',
    branch TEXT NOT NULL DEFAULT 'Computer Science',
    semester TEXT NOT NULL DEFAULT 'Semester 1',
    attendance_percent REAL NOT NULL DEFAULT 0.0,
    subscription_status TEXT NOT NULL DEFAULT 'FREE_TRIAL',
    subscription_expires_at INTEGER,
    created_at INTEGER NOT NULL,
    updated_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS revoked_tokens (
    token_hash TEXT PRIMARY KEY,
    expires_at INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS language_preferences (
    user_id INTEGER PRIMARY KEY,
    app_language TEXT NOT NULL DEFAULT 'en-IN',
    ai_response_language TEXT NOT NULL DEFAULT 'en-IN',
    voice_language TEXT NOT NULL DEFAULT 'en-IN',
    video_voice_language TEXT NOT NULL DEFAULT 'hi-IN',
    subtitle_language TEXT NOT NULL DEFAULT 'en-IN',
    auto_detect_language INTEGER NOT NULL DEFAULT 1,
    use_one_language_everywhere INTEGER NOT NULL DEFAULT 0,
    device_locale_confirmed INTEGER NOT NULL DEFAULT 0,
    updated_at INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES student_users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS saved_notes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    subject TEXT NOT NULL DEFAULT 'General',
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    language_code TEXT NOT NULL DEFAULT 'en-IN',
    created_at INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES student_users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS chat_history_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    subject TEXT NOT NULL DEFAULT 'General',
    source_type TEXT NOT NULL DEFAULT 'CHAT',
    sender TEXT NOT NULL,
    message_text TEXT NOT NULL,
    language_code TEXT NOT NULL DEFAULT 'en-IN',
    formula TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    FOREIGN KEY (user_id) REFERENCES student_users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS video_generation_records (
    job_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    subject TEXT NOT NULL DEFAULT 'General',
    chapter TEXT NOT NULL DEFAULT '',
    topic TEXT NOT NULL DEFAULT '',
    instructions TEXT NOT NULL DEFAULT '',
    voice_language TEXT NOT NULL DEFAULT 'hi-IN',
    subtitle_language TEXT NOT NULL DEFAULT 'en-IN',
    provider TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'PLANNING',
    trial_consumed INTEGER NOT NULL DEFAULT 0,
    video_url TEXT NOT NULL DEFAULT '',
    subtitle_url TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    completed_at INTEGER,
    FOREIGN KEY (user_id) REFERENCES student_users(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS payment_orders (
    order_id TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL,
    receipt TEXT NOT NULL,
    amount_inr INTEGER NOT NULL,
    amount_paise INTEGER NOT NULL,
    currency TEXT NOT NULL DEFAULT 'INR',
    status TEXT NOT NULL DEFAULT 'CREATED',
    payment_id TEXT NOT NULL DEFAULT '',
    created_at INTEGER NOT NULL,
    verified_at INTEGER,
    FOREIGN KEY (user_id) REFERENCES student_users(id) ON DELETE CASCADE
);
"""


class StudyKcStore:
    """Thread-safe parameterized data access layer supporting PostgreSQL (SQLAlchemy) and SQLite."""

    def __init__(self, database_url: str | None = None) -> None:
        self._url = database_url or _cfg.database_url
        self._lock = threading.RLock()
        self._use_sqlalchemy = False
        self._sa_engine = None
        self._sa_session_maker = None
        self._sqlite_path = ""
        self._init_backend()

    @property
    def backend_name(self) -> str:
        if self._url.startswith("postgresql://") or self._url.startswith("postgres://"):
            return "postgresql"
        return "sqlite"

    def _init_backend(self) -> None:
        if self._url.startswith("postgresql://") or self._url.startswith("postgres://"):
            from sqlalchemy import create_engine
            from sqlalchemy.orm import sessionmaker
            try:
                from db_models import Base
            except ImportError:
                from .db_models import Base  # type: ignore
            if Base is None:
                raise RuntimeError("SQLAlchemy is required for PostgreSQL connections.")
            self._sa_engine = create_engine(self._url, pool_pre_ping=True, future=True)
            self._sa_session_maker = sessionmaker(bind=self._sa_engine, expire_on_commit=False, future=True)
            Base.metadata.create_all(self._sa_engine)
            self._use_sqlalchemy = True
            return

        if self._url.startswith("sqlite:///"):
            self._sqlite_path = self._url[len("sqlite:///") :]
        else:
            self._sqlite_path = _cfg.sqlite_path
        with self._connect_sqlite() as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def _connect_sqlite(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._sqlite_path, timeout=15.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _user_dict(self, row: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": int(row["id"]),
            "full_name": row["full_name"],
            "email": row.get("email") or "",
            "mobile_number": row.get("mobile_number") or "",
            "profile_photo_url": row.get("profile_photo_url") or "",
            "college": row.get("college") or "",
            "course": row.get("course") or "B.Tech",
            "branch": row.get("branch") or "Computer Science",
            "semester": row.get("semester") or "Semester 1",
            "attendance_percent": float(row.get("attendance_percent") or 0.0),
            "subscription_status": row.get("subscription_status") or "FREE_TRIAL",
            "subscription_expires_at": row.get("subscription_expires_at"),
            "created_at": int(row["created_at"]),
            "updated_at": int(row["updated_at"]),
        }

    # ------------------------------------------------------------------
    # Auth & Users
    # ------------------------------------------------------------------
    def register_user(
        self,
        *,
        full_name: str,
        password: str,
        email: str = "",
        mobile_number: str = "",
        college: str = "",
        course: str = "B.Tech",
        branch: str = "Computer Science",
        semester: str = "Semester 1",
    ) -> dict[str, Any]:
        clean_name = (full_name or "").strip()
        clean_email = (email or "").strip().lower() or None
        clean_mobile = (mobile_number or "").strip() or None
        if not clean_name:
            raise ValueError("Full name is required.")
        if not clean_email and not clean_mobile:
            raise ValueError("Email or mobile number is required.")
        salt, pw_hash = hash_password(password)
        now = int(time.time())

        if self._use_sqlalchemy:
            try:
                from db_models import LanguagePreference, StudentUser
            except ImportError:
                from .db_models import LanguagePreference, StudentUser  # type: ignore
            from sqlalchemy import or_, select
            with self._sa_session_maker() as session:
                conds = []
                if clean_email:
                    conds.append(StudentUser.email == clean_email)
                if clean_mobile:
                    conds.append(StudentUser.mobile_number == clean_mobile)
                if session.execute(select(StudentUser).where(or_(*conds))).first():
                    raise DuplicateAccountError("An account with this email or mobile number already exists.")
                user = StudentUser(
                    full_name=clean_name,
                    email=clean_email,
                    mobile_number=clean_mobile,
                    password_salt=salt,
                    password_hash=pw_hash,
                    college=college.strip(),
                    course=course.strip() or "B.Tech",
                    branch=branch.strip() or "Computer Science",
                    semester=semester.strip() or "Semester 1",
                    created_at=now,
                    updated_at=now,
                )
                session.add(user)
                session.flush()
                session.add(LanguagePreference(user_id=user.id, updated_at=now))
                session.commit()
                return self._user_dict({c.name: getattr(user, c.name) for c in user.__table__.columns})

        with self._lock, self._connect_sqlite() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO student_users
                    (full_name, email, mobile_number, password_salt, password_hash, college, course, branch, semester, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (clean_name, clean_email, clean_mobile, salt, pw_hash, college.strip(), course.strip() or "B.Tech", branch.strip() or "Computer Science", semester.strip() or "Semester 1", now, now),
                )
                user_id = int(cur.lastrowid)
                conn.execute(
                    "INSERT INTO language_preferences (user_id, updated_at) VALUES (?, ?)",
                    (user_id, now),
                )
                conn.commit()
            except sqlite3.IntegrityError as exc:
                raise DuplicateAccountError("An account with this email or mobile number already exists.") from exc
            row = conn.execute("SELECT * FROM student_users WHERE id = ?", (user_id,)).fetchone()
            return self._user_dict(dict(row))

    def authenticate_user(self, *, identifier: str, password: str) -> dict[str, Any]:
        clean = (identifier or "").strip()
        if not clean or not password:
            raise AuthError("Invalid email/mobile or password.")
        clean_lower = clean.lower()

        if self._use_sqlalchemy:
            try:
                from db_models import StudentUser
            except ImportError:
                from .db_models import StudentUser  # type: ignore
            from sqlalchemy import or_, select
            with self._sa_session_maker() as session:
                user = session.execute(
                    select(StudentUser).where(or_(StudentUser.email == clean_lower, StudentUser.mobile_number == clean))
                ).scalar_one_or_none()
                if user is None or not verify_password(password, user.password_salt, user.password_hash):
                    raise AuthError("Invalid email/mobile or password.")
                return self._user_dict({c.name: getattr(user, c.name) for c in user.__table__.columns})

        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute(
                "SELECT * FROM student_users WHERE LOWER(email) = ? OR mobile_number = ? LIMIT 1",
                (clean_lower, clean),
            ).fetchone()
            if row is None or not verify_password(password, row["password_salt"], row["password_hash"]):
                raise AuthError("Invalid email/mobile or password.")
            return self._user_dict(dict(row))

    def get_user(self, user_id: int) -> dict[str, Any] | None:
        if self._use_sqlalchemy:
            try:
                from db_models import StudentUser
            except ImportError:
                from .db_models import StudentUser  # type: ignore
            with self._sa_session_maker() as session:
                user = session.get(StudentUser, int(user_id))
                if user is None:
                    return None
                return self._user_dict({c.name: getattr(user, c.name) for c in user.__table__.columns})

        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute("SELECT * FROM student_users WHERE id = ?", (int(user_id),)).fetchone()
            return self._user_dict(dict(row)) if row else None

    def revoke_token(self, token_hash: str, expires_at: int) -> None:
        now = int(time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import RevokedToken
            except ImportError:
                from .db_models import RevokedToken  # type: ignore
            from sqlalchemy import delete
            with self._sa_session_maker() as session:
                session.execute(delete(RevokedToken).where(RevokedToken.expires_at < now))
                if session.get(RevokedToken, token_hash) is None:
                    session.add(RevokedToken(token_hash=token_hash, expires_at=int(expires_at)))
                session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            conn.execute("DELETE FROM revoked_tokens WHERE expires_at < ?", (now,))
            conn.execute(
                "INSERT OR REPLACE INTO revoked_tokens (token_hash, expires_at) VALUES (?, ?)",
                (token_hash, int(expires_at)),
            )
            conn.commit()

    def is_token_revoked(self, token_hash: str) -> bool:
        if self._use_sqlalchemy:
            try:
                from db_models import RevokedToken
            except ImportError:
                from .db_models import RevokedToken  # type: ignore
            with self._sa_session_maker() as session:
                return session.get(RevokedToken, token_hash) is not None

        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute("SELECT 1 FROM revoked_tokens WHERE token_hash = ?", (token_hash,)).fetchone()
            return row is not None

    # ------------------------------------------------------------------
    # Profile & Notes
    # ------------------------------------------------------------------
    def update_profile(self, user_id: int, updates: dict[str, Any]) -> dict[str, Any]:
        allowed = {"full_name", "college", "course", "branch", "semester", "attendance_percent", "profile_photo_url"}
        filtered = {k: v for k, v in updates.items() if k in allowed and v is not None}
        if "attendance_percent" in filtered:
            filtered["attendance_percent"] = max(0.0, min(100.0, float(filtered["attendance_percent"])))
        now = int(time.time())
        filtered["updated_at"] = now

        if self._use_sqlalchemy:
            try:
                from db_models import StudentUser
            except ImportError:
                from .db_models import StudentUser  # type: ignore
            with self._sa_session_maker() as session:
                user = session.get(StudentUser, int(user_id))
                if user is None:
                    raise NotFoundError("Student profile not found.")
                for k, v in filtered.items():
                    setattr(user, k, v)
                session.commit()
                return self._user_dict({c.name: getattr(user, c.name) for c in user.__table__.columns})

        with self._lock, self._connect_sqlite() as conn:
            set_clauses = ", ".join(f"{k} = ?" for k in filtered.keys())
            params = list(filtered.values()) + [int(user_id)]
            cur = conn.execute(f"UPDATE student_users SET {set_clauses} WHERE id = ?", params)
            conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError("Student profile not found.")
            row = conn.execute("SELECT * FROM student_users WHERE id = ?", (int(user_id),)).fetchone()
            return self._user_dict(dict(row))

    def get_language_preferences(self, user_id: int) -> dict[str, Any]:
        now = int(time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import LanguagePreference
            except ImportError:
                from .db_models import LanguagePreference  # type: ignore
            with self._sa_session_maker() as session:
                pref = session.get(LanguagePreference, int(user_id))
                if pref is None:
                    pref = LanguagePreference(user_id=int(user_id), updated_at=now)
                    session.add(pref)
                    session.commit()
                return {
                    "app_language": pref.app_language,
                    "ai_response_language": pref.ai_response_language,
                    "voice_language": pref.voice_language,
                    "video_voice_language": pref.video_voice_language,
                    "subtitle_language": pref.subtitle_language,
                    "auto_detect_language": bool(pref.auto_detect_language),
                    "use_one_language_everywhere": bool(pref.use_one_language_everywhere),
                    "device_locale_confirmed": bool(pref.device_locale_confirmed),
                    "updated_at": int(pref.updated_at),
                }

        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute("SELECT * FROM language_preferences WHERE user_id = ?", (int(user_id),)).fetchone()
            if row is None:
                conn.execute("INSERT INTO language_preferences (user_id, updated_at) VALUES (?, ?)", (int(user_id), now))
                conn.commit()
                row = conn.execute("SELECT * FROM language_preferences WHERE user_id = ?", (int(user_id),)).fetchone()
            return {
                "app_language": row["app_language"],
                "ai_response_language": row["ai_response_language"],
                "voice_language": row["voice_language"],
                "video_voice_language": row["video_voice_language"],
                "subtitle_language": row["subtitle_language"],
                "auto_detect_language": bool(row["auto_detect_language"]),
                "use_one_language_everywhere": bool(row["use_one_language_everywhere"]),
                "device_locale_confirmed": bool(row["device_locale_confirmed"]),
                "updated_at": int(row["updated_at"]),
            }

    def update_language_preferences(self, user_id: int, updates: dict[str, Any]) -> dict[str, Any]:
        current = self.get_language_preferences(user_id)
        for key in ("app_language", "ai_response_language", "voice_language", "video_voice_language", "subtitle_language"):
            if key in updates and updates[key]:
                current[key] = str(updates[key]).strip()[:20]
        for key in ("auto_detect_language", "use_one_language_everywhere", "device_locale_confirmed"):
            if key in updates and updates[key] is not None:
                current[key] = bool(updates[key])
        if current["use_one_language_everywhere"]:
            unified = current["app_language"]
            current["ai_response_language"] = unified
            current["voice_language"] = unified
            current["video_voice_language"] = unified
            current["subtitle_language"] = unified
        now = int(time.time())
        current["updated_at"] = now

        if self._use_sqlalchemy:
            try:
                from db_models import LanguagePreference
            except ImportError:
                from .db_models import LanguagePreference  # type: ignore
            with self._sa_session_maker() as session:
                pref = session.get(LanguagePreference, int(user_id))
                if pref is None:
                    pref = LanguagePreference(user_id=int(user_id), updated_at=now)
                    session.add(pref)
                for k, v in current.items():
                    setattr(pref, k, v)
                session.commit()
            return current

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                UPDATE language_preferences
                SET app_language = ?, ai_response_language = ?, voice_language = ?,
                    video_voice_language = ?, subtitle_language = ?,
                    auto_detect_language = ?, use_one_language_everywhere = ?,
                    device_locale_confirmed = ?, updated_at = ?
                WHERE user_id = ?
                """,
                (
                    current["app_language"],
                    current["ai_response_language"],
                    current["voice_language"],
                    current["video_voice_language"],
                    current["subtitle_language"],
                    1 if current["auto_detect_language"] else 0,
                    1 if current["use_one_language_everywhere"] else 0,
                    1 if current["device_locale_confirmed"] else 0,
                    now,
                    int(user_id),
                ),
            )
            conn.commit()
        return current

    def list_notes(self, user_id: int) -> list[dict[str, Any]]:
        if self._use_sqlalchemy:
            try:
                from db_models import SavedNote
            except ImportError:
                from .db_models import SavedNote  # type: ignore
            from sqlalchemy import select
            with self._sa_session_maker() as session:
                rows = session.execute(
                    select(SavedNote).where(SavedNote.user_id == int(user_id)).order_by(SavedNote.created_at.desc())
                ).scalars().all()
                return [{c.name: getattr(r, c.name) for c in r.__table__.columns} for r in rows]

        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT * FROM saved_notes WHERE user_id = ? ORDER BY created_at DESC", (int(user_id),)
            ).fetchall()
            return [dict(r) for r in rows]

    def create_note(self, user_id: int, subject: str, title: str, content: str, language_code: str = "en-IN") -> dict[str, Any]:
        now = int(time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import SavedNote
            except ImportError:
                from .db_models import SavedNote  # type: ignore
            with self._sa_session_maker() as session:
                note = SavedNote(
                    user_id=int(user_id),
                    subject=(subject or "General").strip()[:120],
                    title=title.strip()[:200],
                    content=content.strip(),
                    language_code=(language_code or "en-IN").strip()[:20],
                    created_at=now,
                )
                session.add(note)
                session.commit()
                return {c.name: getattr(note, c.name) for c in note.__table__.columns}

        with self._lock, self._connect_sqlite() as conn:
            cur = conn.execute(
                "INSERT INTO saved_notes (user_id, subject, title, content, language_code, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (int(user_id), (subject or "General").strip()[:120], title.strip()[:200], content.strip(), (language_code or "en-IN").strip()[:20], now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM saved_notes WHERE id = ?", (int(cur.lastrowid),)).fetchone()
            return dict(row)

    def delete_note(self, user_id: int, note_id: int) -> None:
        if self._use_sqlalchemy:
            try:
                from db_models import SavedNote
            except ImportError:
                from .db_models import SavedNote  # type: ignore
            with self._sa_session_maker() as session:
                note = session.get(SavedNote, int(note_id))
                if note is None or note.user_id != int(user_id):
                    raise NotFoundError("Note not found.")
                session.delete(note)
                session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            cur = conn.execute("DELETE FROM saved_notes WHERE id = ? AND user_id = ?", (int(note_id), int(user_id)))
            conn.commit()
            if cur.rowcount == 0:
                raise NotFoundError("Note not found.")

    def log_chat_message(self, user_id: int, subject: str, source_type: str, sender: str, message_text: str, language_code: str = "en-IN", formula: str = "") -> None:
        now = int(time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import ChatHistoryRecord
            except ImportError:
                from .db_models import ChatHistoryRecord  # type: ignore
            with self._sa_session_maker() as session:
                session.add(
                    ChatHistoryRecord(
                        user_id=int(user_id),
                        subject=(subject or "General")[:120],
                        source_type=(source_type or "CHAT")[:24],
                        sender=(sender or "USER")[:16],
                        message_text=message_text[:8000],
                        language_code=(language_code or "en-IN")[:20],
                        formula=(formula or "")[:1000],
                        created_at=now,
                    )
                )
                session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO chat_history_records
                (user_id, subject, source_type, sender, message_text, language_code, formula, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (int(user_id), (subject or "General")[:120], (source_type or "CHAT")[:24], (sender or "USER")[:16], message_text[:8000], (language_code or "en-IN")[:20], (formula or "")[:1000], now),
            )
            conn.commit()

    def get_chat_history(self, user_id: int, limit: int = 100) -> list[dict[str, Any]]:
        safe_limit = max(1, min(300, int(limit)))
        if self._use_sqlalchemy:
            try:
                from db_models import ChatHistoryRecord
            except ImportError:
                from .db_models import ChatHistoryRecord  # type: ignore
            from sqlalchemy import select
            with self._sa_session_maker() as session:
                rows = session.execute(
                    select(ChatHistoryRecord)
                    .where(ChatHistoryRecord.user_id == int(user_id))
                    .order_by(ChatHistoryRecord.created_at.desc())
                    .limit(safe_limit)
                ).scalars().all()
                return [{c.name: getattr(r, c.name) for c in r.__table__.columns} for r in rows]

        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT * FROM chat_history_records WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (int(user_id), safe_limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Rolling 24-Hour Free Video Trials (3 successful videos per 24h)
    # ------------------------------------------------------------------
    def get_trial_and_subscription_status(self, user_id: int, now_ts: int | None = None) -> dict[str, Any]:
        now = int(now_ts if now_ts is not None else time.time())
        cutoff = now - ROLLING_WINDOW_SECONDS
        limit = _cfg.free_video_trials_per_24h
        user = self.get_user(user_id)
        if user is None:
            raise NotFoundError("Student account not found.")

        expires_at = user.get("subscription_expires_at")
        has_active_sub = user["subscription_status"] == "ACTIVE" and expires_at is not None and int(expires_at) > now

        completed_timestamps: list[int] = []
        if self._use_sqlalchemy:
            try:
                from db_models import VideoGenerationRecord
            except ImportError:
                from .db_models import VideoGenerationRecord  # type: ignore
            from sqlalchemy import select
            with self._sa_session_maker() as session:
                completed_timestamps = list(
                    session.execute(
                        select(VideoGenerationRecord.completed_at)
                        .where(
                            VideoGenerationRecord.user_id == int(user_id),
                            VideoGenerationRecord.status == "COMPLETED",
                            VideoGenerationRecord.trial_consumed.is_(True),
                            VideoGenerationRecord.completed_at >= cutoff,
                        )
                        .order_by(VideoGenerationRecord.completed_at.asc())
                    ).scalars().all()
                )
        else:
            with self._lock, self._connect_sqlite() as conn:
                rows = conn.execute(
                    """
                    SELECT completed_at FROM video_generation_records
                    WHERE user_id = ? AND status = 'COMPLETED' AND trial_consumed = 1 AND completed_at >= ?
                    ORDER BY completed_at ASC
                    """,
                    (int(user_id), cutoff),
                ).fetchall()
                completed_timestamps = [int(r["completed_at"]) for r in rows if r["completed_at"] is not None]

        used = len(completed_timestamps)
        remaining = max(0, limit - used)
        reset_at = (completed_timestamps[0] + ROLLING_WINDOW_SECONDS) if used > 0 else None
        return {
            "trial_limit_per_24h": limit,
            "successful_videos_last_24h": used,
            "remaining_free_videos": remaining,
            "reset_at_unix": reset_at,
            "has_active_subscription": has_active_sub,
            "subscription_status": "ACTIVE" if has_active_sub else ("EXPIRED" if expires_at and int(expires_at) <= now else "FREE_TRIAL"),
            "subscription_expires_at": int(expires_at) if expires_at else None,
            "subscription_price_inr": _cfg.subscription_price_inr,
            "can_generate_video": has_active_sub or remaining > 0,
        }

    def record_video_started(
        self,
        *,
        job_id: str,
        user_id: int,
        subject: str,
        chapter: str,
        topic: str,
        instructions: str,
        voice_language: str,
        subtitle_language: str,
        provider: str,
    ) -> None:
        now = int(time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import VideoGenerationRecord
            except ImportError:
                from .db_models import VideoGenerationRecord  # type: ignore
            with self._sa_session_maker() as session:
                session.add(
                    VideoGenerationRecord(
                        job_id=job_id,
                        user_id=int(user_id),
                        subject=(subject or "General")[:120],
                        chapter=(chapter or "")[:200],
                        topic=(topic or "")[:300],
                        instructions=(instructions or "")[:2000],
                        voice_language=(voice_language or "hi-IN")[:20],
                        subtitle_language=(subtitle_language or "en-IN")[:20],
                        provider=(provider or "")[:40],
                        status="PLANNING",
                        trial_consumed=False,
                        created_at=now,
                    )
                )
                session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO video_generation_records
                (job_id, user_id, subject, chapter, topic, instructions, voice_language, subtitle_language, provider, status, trial_consumed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'PLANNING', 0, ?)
                """,
                (job_id, int(user_id), (subject or "General")[:120], (chapter or "")[:200], (topic or "")[:300], (instructions or "")[:2000], (voice_language or "hi-IN")[:20], (subtitle_language or "en-IN")[:20], (provider or "")[:40], now),
            )
            conn.commit()

    def mark_video_completed(self, job_id: str, video_url: str, subtitle_url: str = "", completed_at: int | None = None) -> None:
        """Marks video COMPLETED and consumes 1 free-trial slot ONLY on verified MP4 completion."""
        now = int(completed_at if completed_at is not None else time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import VideoGenerationRecord
            except ImportError:
                from .db_models import VideoGenerationRecord  # type: ignore
            with self._sa_session_maker() as session:
                rec = session.get(VideoGenerationRecord, job_id)
                if rec is not None:
                    rec.status = "COMPLETED"
                    rec.trial_consumed = True
                    rec.video_url = video_url
                    rec.subtitle_url = subtitle_url
                    rec.completed_at = now
                    session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                UPDATE video_generation_records
                SET status = 'COMPLETED', trial_consumed = 1, video_url = ?, subtitle_url = ?, completed_at = ?
                WHERE job_id = ?
                """,
                (video_url, subtitle_url, now, job_id),
            )
            conn.commit()

    def mark_video_failed(self, job_id: str, error_message: str, cancelled: bool = False) -> None:
        """Marks video FAILED/CANCELLED with trial_consumed=0 so student never loses a free trial."""
        status = "CANCELLED" if cancelled else "FAILED"
        if self._use_sqlalchemy:
            try:
                from db_models import VideoGenerationRecord
            except ImportError:
                from .db_models import VideoGenerationRecord  # type: ignore
            with self._sa_session_maker() as session:
                rec = session.get(VideoGenerationRecord, job_id)
                if rec is not None:
                    rec.status = status
                    rec.trial_consumed = False
                    rec.error_message = (error_message or "")[:1000]
                    session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                UPDATE video_generation_records
                SET status = ?, trial_consumed = 0, error_message = ?
                WHERE job_id = ?
                """,
                (status, (error_message or "")[:1000], job_id),
            )
            conn.commit()

    def list_video_history(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        safe_limit = max(1, min(100, int(limit)))
        if self._use_sqlalchemy:
            try:
                from db_models import VideoGenerationRecord
            except ImportError:
                from .db_models import VideoGenerationRecord  # type: ignore
            from sqlalchemy import select
            with self._sa_session_maker() as session:
                rows = session.execute(
                    select(VideoGenerationRecord)
                    .where(VideoGenerationRecord.user_id == int(user_id))
                    .order_by(VideoGenerationRecord.created_at.desc())
                    .limit(safe_limit)
                ).scalars().all()
                return [{c.name: getattr(r, c.name) for c in r.__table__.columns} for r in rows]

        with self._lock, self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT * FROM video_generation_records WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (int(user_id), safe_limit),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Payments & Subscriptions (Razorpay, Server-Verified Only)
    # ------------------------------------------------------------------
    def create_payment_order_record(self, *, order_id: str, user_id: int, receipt: str, amount_inr: int, amount_paise: int, currency: str = "INR") -> None:
        now = int(time.time())
        if self._use_sqlalchemy:
            try:
                from db_models import PaymentOrderRecord
            except ImportError:
                from .db_models import PaymentOrderRecord  # type: ignore
            with self._sa_session_maker() as session:
                session.add(
                    PaymentOrderRecord(
                        order_id=order_id,
                        user_id=int(user_id),
                        receipt=receipt,
                        amount_inr=int(amount_inr),
                        amount_paise=int(amount_paise),
                        currency=currency,
                        status="CREATED",
                        created_at=now,
                    )
                )
                session.commit()
            return

        with self._lock, self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO payment_orders (order_id, user_id, receipt, amount_inr, amount_paise, currency, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 'CREATED', ?)
                """,
                (order_id, int(user_id), receipt, int(amount_inr), int(amount_paise), currency, now),
            )
            conn.commit()

    def activate_subscription_from_verified_payment(self, *, user_id: int, order_id: str, payment_id: str) -> dict[str, Any]:
        """Activates ₹99/month subscription ONLY after server-side Razorpay signature verification."""
        now = int(time.time())
        duration_sec = _cfg.subscription_duration_days * 86400

        if self._use_sqlalchemy:
            try:
                from db_models import PaymentOrderRecord, StudentUser
            except ImportError:
                from .db_models import PaymentOrderRecord, StudentUser  # type: ignore
            with self._sa_session_maker() as session:
                order = session.get(PaymentOrderRecord, order_id)
                if order is None or order.user_id != int(user_id):
                    raise NotFoundError("Payment order not found for this student account.")
                user = session.get(StudentUser, int(user_id))
                if user is None:
                    raise NotFoundError("Student account not found.")
                if order.status != "PAID":
                    order.status = "PAID"
                    order.payment_id = payment_id
                    order.verified_at = now
                    base_exp = max(now, int(user.subscription_expires_at or 0))
                    user.subscription_status = "ACTIVE"
                    user.subscription_expires_at = base_exp + duration_sec
                    user.updated_at = now
                    session.commit()
            return self.get_trial_and_subscription_status(user_id, now_ts=now)

        with self._lock, self._connect_sqlite() as conn:
            order = conn.execute(
                "SELECT * FROM payment_orders WHERE order_id = ? AND user_id = ?",
                (order_id, int(user_id)),
            ).fetchone()
            if order is None:
                raise NotFoundError("Payment order not found for this student account.")
            user = conn.execute("SELECT * FROM student_users WHERE id = ?", (int(user_id),)).fetchone()
            if user is None:
                raise NotFoundError("Student account not found.")
            if order["status"] != "PAID":
                conn.execute(
                    "UPDATE payment_orders SET status = 'PAID', payment_id = ?, verified_at = ? WHERE order_id = ?",
                    (payment_id, now, order_id),
                )
                base_exp = max(now, int(user["subscription_expires_at"] or 0))
                conn.execute(
                    "UPDATE student_users SET subscription_status = 'ACTIVE', subscription_expires_at = ?, updated_at = ? WHERE id = ?",
                    (base_exp + duration_sec, now, int(user_id)),
                )
                conn.commit()
        return self.get_trial_and_subscription_status(user_id, now_ts=now)

    def get_payment_order_user(self, order_id: str) -> int | None:
        if self._use_sqlalchemy:
            try:
                from db_models import PaymentOrderRecord
            except ImportError:
                from .db_models import PaymentOrderRecord  # type: ignore
            with self._sa_session_maker() as session:
                order = session.get(PaymentOrderRecord, order_id)
                return int(order.user_id) if order else None

        with self._lock, self._connect_sqlite() as conn:
            row = conn.execute("SELECT user_id FROM payment_orders WHERE order_id = ?", (order_id,)).fetchone()
            return int(row["user_id"]) if row else None


store = StudyKcStore()
