"""SQLAlchemy engine and session management (PostgreSQL in prod, SQLite locally)."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from payguard.db.models import Base


def create_db_engine(database_url: str):
    """Create a SQLAlchemy engine tuned for SQLite or PostgreSQL."""
    if database_url.startswith("sqlite:///"):
        db_file = Path(database_url.replace("sqlite:///", "", 1))
        if str(db_file) != ":memory:":
            db_file.parent.mkdir(parents=True, exist_ok=True)
        return create_engine(database_url, connect_args={"check_same_thread": False}, future=True)
    return create_engine(database_url, pool_pre_ping=True, future=True)


def init_db(database_url: str) -> tuple[object, sessionmaker[Session]]:
    """Initialize schema and return `(engine, SessionLocal)`."""
    engine = create_db_engine(database_url)
    Base.metadata.create_all(bind=engine)
    session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False, future=True)
    return engine, session_factory


def get_db_session(session_factory: sessionmaker[Session]) -> Generator[Session, None, None]:
    """Yield a transactional database session."""
    db = session_factory()
    try:
        yield db
    finally:
        db.close()
