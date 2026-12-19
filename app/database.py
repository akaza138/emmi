"""Database engine (local SQLite, or hosted Postgres via DATABASE_URL), sessions and init."""

from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import DATA_DIR, DATABASE_URL, DB_PATH


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


def _normalize_url(url: str) -> str:
    # Hosts hand out postgres:// URLs; SQLAlchemy wants an explicit driver.
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://"):]
    if url.startswith("postgresql://"):
        url = "postgresql+psycopg://" + url[len("postgresql://"):]
    return url


def _make_engine(db_path=DB_PATH):
    if DATABASE_URL:
        return create_engine(_normalize_url(DATABASE_URL), pool_pre_ping=True, pool_size=3, max_overflow=2, future=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    return create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
        future=True,
    )


engine = _make_engine()
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db() -> None:
    """Create tables and migrate legacy auth-scoped schema if encountered."""
    import app.models  # noqa: F401

    if engine.dialect.name != "sqlite":
        Base.metadata.create_all(bind=engine)
        return

    with engine.begin() as conn:
        for tbl in ("recognition_records", "upload_analyses"):
            cols = [row[1] for row in conn.execute(text(f"PRAGMA table_info({tbl})")).fetchall()]
            if cols and "user_id" in cols:
                conn.execute(text(f"DROP TABLE {tbl}"))
        conn.execute(text("DROP TABLE IF EXISTS users"))

    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    """Yield a database session and close it after request completion."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
