"""SQLite persistence for images and analysis snapshots."""
import os
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def connect():
    path = Path(os.environ.get("AGGREGATE_DB", ROOT / "data" / "analyses.sqlite3"))
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=15)
    connection.row_factory = sqlite3.Row
    return connection


def initialize():
    with closing(connect()) as db, db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY, created_at TEXT NOT NULL, name TEXT NOT NULL,
                total INTEGER NOT NULL, is_demo INTEGER NOT NULL,
                payload TEXT NOT NULL, original BLOB NOT NULL, overlay BLOB NOT NULL
            )
        """)
        db.execute("CREATE INDEX IF NOT EXISTS history_order ON analyses(created_at DESC)")


@contextmanager
def transaction(write=False):
    with closing(connect()) as db, db:
        if write:
            db.execute("BEGIN IMMEDIATE")
        yield db
