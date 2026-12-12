import os
from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends
from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

# Relative path: the database file is created in the directory the server is started from.
DATABASE_URL = os.getenv("BANKBOT_DATABASE_URL", "sqlite:///./bankbot.db")

# SQLite connections are bound to one thread by default; FastAPI serves sync
# routes from a thread pool, so that check is disabled for SQLite.
_connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}

engine = create_engine(DATABASE_URL, connect_args=_connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Iterator[Session]:
    """FastAPI dependency: one session per request, closed when the request ends."""
    with SessionLocal() as session:
        yield session


DB = Annotated[Session, Depends(get_db)]
