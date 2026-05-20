"""SQLite persistence for pipeline runs and frame insights."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from utils.config import DB_PATH


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create schema used by the local POC."""
    conn = _connect()
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            status TEXT NOT NULL,
            summary TEXT,
            result_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS frame_insights (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL,
            frame_no INTEGER NOT NULL,
            timestamp_sec REAL NOT NULL,
            insight_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )

    conn.commit()
    conn.close()


def create_run(run_id: str, filename: str) -> None:
    now = datetime.utcnow().isoformat()
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO runs (run_id, filename, status, created_at, updated_at) VALUES (?, ?, ?, ?, ?)",
        (run_id, filename, "processing", now, now),
    )
    conn.commit()
    conn.close()


def update_run_status(run_id: str, status: str, summary: str | None = None, result: Dict[str, Any] | None = None) -> None:
    now = datetime.utcnow().isoformat()
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        "UPDATE runs SET status=?, summary=?, result_json=?, updated_at=? WHERE run_id=?",
        (status, summary, json.dumps(result) if result else None, now, run_id),
    )
    conn.commit()
    conn.close()


def store_frame_insight(run_id: str, insight: Dict[str, Any]) -> None:
    conn = _connect()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO frame_insights (run_id, frame_no, timestamp_sec, insight_json, created_at) VALUES (?, ?, ?, ?, ?)",
        (
            run_id,
            insight.get("frame", 0),
            insight.get("timestamp_sec", 0.0),
            json.dumps(insight),
            datetime.utcnow().isoformat(),
        ),
    )
    conn.commit()
    conn.close()


def get_run(run_id: str) -> Dict[str, Any] | None:
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT * FROM runs WHERE run_id=?", (run_id,))
    row = cur.fetchone()
    conn.close()
    if not row:
        return None

    payload = dict(row)
    if payload.get("result_json"):
        payload["result_json"] = json.loads(payload["result_json"])
    return payload


def get_run_frames(run_id: str) -> List[Dict[str, Any]]:
    conn = _connect()
    cur = conn.cursor()
    cur.execute("SELECT * FROM frame_insights WHERE run_id=? ORDER BY frame_no ASC", (run_id,))
    rows = cur.fetchall()
    conn.close()

    results: List[Dict[str, Any]] = []
    for row in rows:
        entry = dict(row)
        entry["insight_json"] = json.loads(entry["insight_json"])
        results.append(entry)
    return results
