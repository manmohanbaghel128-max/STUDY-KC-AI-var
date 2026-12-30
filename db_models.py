"""
SQLAlchemy 2.0 ORM Models for STUDY KC AI (PostgreSQL production / SQLite dev).
No Firebase dependencies.
"""

from __future__ import annotations

try:
    from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, func
    from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

    class Base(DeclarativeBase):
        pass

    class StudentUser(Base):
        __tablename__ = "student_users"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        full_name: Mapped[str] = mapped_column(String(120), nullable=False)
        email: Mapped[str] = mapped_column(String(190), unique=True, nullable=True, index=True)
        mobile_number: Mapped[str] = mapped_column(String(24), unique=True, nullable=True, index=True)
        password_salt: Mapped[str] = mapped_column(String(128), nullable=False)
        password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
        profile_photo_url: Mapped[str] = mapped_column(String(500), default="", nullable=False)
        college: Mapped[str] = mapped_column(String(200), default="", nullable=False)
        course: Mapped[str] = mapped_column(String(120), default="B.Tech", nullable=False)
        branch: Mapped[str] = mapped_column(String(120), default="Computer Science", nullable=False)
        semester: Mapped[str] = mapped_column(String(40), default="Semester 1", nullable=False)
        attendance_percent: Mapped[float] = mapped_column(Float, default=0.0, nullable=False)
        subscription_status: Mapped[str] = mapped_column(String(32), default="FREE_TRIAL", nullable=False)
        subscription_expires_at: Mapped[int | None] = mapped_column(Integer, nullable=True)
        created_at: Mapped[int] = mapped_column(Integer, nullable=False)
        updated_at: Mapped[int] = mapped_column(Integer, nullable=False)

    class RevokedToken(Base):
        __tablename__ = "revoked_tokens"

        token_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
        expires_at: Mapped[int] = mapped_column(Integer, nullable=False, index=True)

    class LanguagePreference(Base):
        __tablename__ = "language_preferences"

        user_id: Mapped[int] = mapped_column(ForeignKey("student_users.id", ondelete="CASCADE"), primary_key=True)
        app_language: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        ai_response_language: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        voice_language: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        video_voice_language: Mapped[str] = mapped_column(String(20), default="hi-IN", nullable=False)
        subtitle_language: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        auto_detect_language: Mapped[bool] = mapped_column(Boolean, default=True, nullable=False)
        use_one_language_everywhere: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
        device_locale_confirmed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
        updated_at: Mapped[int] = mapped_column(Integer, nullable=False)

    class SavedNote(Base):
        __tablename__ = "saved_notes"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        user_id: Mapped[int] = mapped_column(ForeignKey("student_users.id", ondelete="CASCADE"), index=True, nullable=False)
        subject: Mapped[str] = mapped_column(String(120), default="General", nullable=False)
        title: Mapped[str] = mapped_column(String(200), nullable=False)
        content: Mapped[str] = mapped_column(Text, nullable=False)
        language_code: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        created_at: Mapped[int] = mapped_column(Integer, nullable=False)

    class ChatHistoryRecord(Base):
        __tablename__ = "chat_history_records"

        id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
        user_id: Mapped[int] = mapped_column(ForeignKey("student_users.id", ondelete="CASCADE"), index=True, nullable=False)
        subject: Mapped[str] = mapped_column(String(120), default="General", nullable=False)
        source_type: Mapped[str] = mapped_column(String(24), default="CHAT", nullable=False)
        sender: Mapped[str] = mapped_column(String(16), nullable=False)
        message_text: Mapped[str] = mapped_column(Text, nullable=False)
        language_code: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        formula: Mapped[str] = mapped_column(Text, default="", nullable=False)
        created_at: Mapped[int] = mapped_column(Integer, nullable=False)

    class VideoGenerationRecord(Base):
        __tablename__ = "video_generation_records"

        job_id: Mapped[str] = mapped_column(String(32), primary_key=True)
        user_id: Mapped[int] = mapped_column(ForeignKey("student_users.id", ondelete="CASCADE"), index=True, nullable=False)
        subject: Mapped[str] = mapped_column(String(120), default="General", nullable=False)
        chapter: Mapped[str] = mapped_column(String(200), default="", nullable=False)
        topic: Mapped[str] = mapped_column(String(300), default="", nullable=False)
        instructions: Mapped[str] = mapped_column(Text, default="", nullable=False)
        voice_language: Mapped[str] = mapped_column(String(20), default="hi-IN", nullable=False)
        subtitle_language: Mapped[str] = mapped_column(String(20), default="en-IN", nullable=False)
        provider: Mapped[str] = mapped_column(String(40), default="", nullable=False)
        status: Mapped[str] = mapped_column(String(24), default="PLANNING", nullable=False, index=True)
        trial_consumed: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
        video_url: Mapped[str] = mapped_column(String(400), default="", nullable=False)
        subtitle_url: Mapped[str] = mapped_column(String(400), default="", nullable=False)
        error_message: Mapped[str] = mapped_column(Text, default="", nullable=False)
        created_at: Mapped[int] = mapped_column(Integer, nullable=False)
        completed_at: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)

    class PaymentOrderRecord(Base):
        __tablename__ = "payment_orders"

        order_id: Mapped[str] = mapped_column(String(120), primary_key=True)
        user_id: Mapped[int] = mapped_column(ForeignKey("student_users.id", ondelete="CASCADE"), index=True, nullable=False)
        receipt: Mapped[str] = mapped_column(String(80), nullable=False)
        amount_inr: Mapped[int] = mapped_column(Integer, nullable=False)
        amount_paise: Mapped[int] = mapped_column(Integer, nullable=False)
        currency: Mapped[str] = mapped_column(String(8), default="INR", nullable=False)
        status: Mapped[str] = mapped_column(String(24), default="CREATED", nullable=False)
        payment_id: Mapped[str] = mapped_column(String(120), default="", nullable=False)
        created_at: Mapped[int] = mapped_column(Integer, nullable=False)
        verified_at: Mapped[int | None] = mapped_column(Integer, nullable=True)

    SQLALCHEMY_AVAILABLE = True
except ImportError:
    Base = None  # type: ignore
    SQLALCHEMY_AVAILABLE = False
