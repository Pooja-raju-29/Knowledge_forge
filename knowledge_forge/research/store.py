"""SQLite persistence for quads. Standard library only; one file, safe to copy or commit."""
from __future__ import annotations

import os
import sqlite3
import threading
from contextlib import contextmanager

from knowledge_forge.config import get_settings

_SCHEMA = """
CREATE TABLE IF NOT EXISTS passages (hash TEXT PRIMARY KEY, source TEXT NOT NULL, pid TEXT NOT NULL,
  fallback INTEGER NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS quads (id INTEGER PRIMARY KEY AUTOINCREMENT, hash TEXT NOT NULL, source TEXT NOT NULL,
  passage TEXT NOT NULL, s TEXT NOT NULL, p TEXT NOT NULL, o TEXT NOT NULL, s_type TEXT, o_type TEXT,
  time TEXT NOT NULL DEFAULT '', negated INTEGER NOT NULL DEFAULT 0, conf REAL NOT NULL, quote TEXT,
  fallback INTEGER NOT NULL DEFAULT 0);
CREATE INDEX IF NOT EXISTS quads_source ON quads(source);
CREATE TABLE IF NOT EXISTS source_meta (source TEXT PRIMARY KEY, source_type TEXT);
"""
_lock = threading.Lock()
_initialized_paths: set[str] = set()


def db_path() -> str:
    return os.path.join(get_settings().data_dir, "research.db")


@contextmanager
def _conn():
    path = db_path()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if not os.path.exists(path):
        _initialized_paths.discard(path)
    con = sqlite3.connect(path, timeout=10)
    con.row_factory = sqlite3.Row
    try:
        if path not in _initialized_paths:
            con.execute("PRAGMA journal_mode=WAL;")
            con.execute("PRAGMA synchronous=NORMAL;")
            con.executescript(_SCHEMA)
            _initialized_paths.add(path)
        yield con
        con.commit()
    finally:
        con.close()


def known_hashes() -> set[str]:
    with _lock, _conn() as c:
        return {r["hash"] for r in c.execute("SELECT hash FROM passages")}


def add(passage_rows: list[dict], quads: list[dict], source_types: dict[str, str]) -> None:
    """Record extracted passages (even those that produced no quads, so they are not retried)."""
    by_pid = {}
    for q in quads:
        by_pid.setdefault(q["passage"], []).append(q)
    with _lock, _conn() as c:
        for p in passage_rows:
            c.execute("INSERT OR REPLACE INTO passages(hash, source, pid, fallback) VALUES (?,?,?,?)",
                      (p["hash"], p["source"], p["id"], int(p.get("fallback", False))))
            c.execute("DELETE FROM quads WHERE hash=?", (p["hash"],))
            for q in by_pid.get(p["id"], []):
                c.execute("INSERT INTO quads(hash, source, passage, s, p, o, s_type, o_type, time, negated, conf, "
                          "quote, fallback) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                          (p["hash"], q["source"], q["passage"], q["s"], q["p"], q["o"], q["s_type"], q["o_type"],
                           q["time"], int(q["negated"]), q["conf"], q["quote"], int(q["fallback"])))
        for s, t in source_types.items():
            c.execute("INSERT OR REPLACE INTO source_meta(source, source_type) VALUES (?,?)", (s, t))


def all_quads(sources: set[str] | None = None) -> list[dict]:
    with _lock, _conn() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM quads ORDER BY id")]
    for r in rows:
        r["negated"] = bool(r["negated"])
        r["fallback"] = bool(r["fallback"])
    return [r for r in rows if sources is None or r["source"] in sources]


def source_types() -> dict[str, str]:
    with _lock, _conn() as c:
        return {r["source"]: r["source_type"] for r in c.execute("SELECT * FROM source_meta")}


def version() -> tuple[int, int]:
    with _lock, _conn() as c:
        r = c.execute("SELECT COUNT(*) n, COALESCE(MAX(id), 0) m FROM quads").fetchone()
        return r["n"], r["m"]


def delete_source(source: str) -> int:
    with _lock, _conn() as c:
        n = c.execute("DELETE FROM quads WHERE source=?", (source,)).rowcount
        c.execute("DELETE FROM passages WHERE source=?", (source,))
        c.execute("DELETE FROM source_meta WHERE source=?", (source,))
        return n


def clear() -> None:
    with _lock, _conn() as c:
        c.executescript("DELETE FROM quads; DELETE FROM passages; DELETE FROM source_meta;")
