"""MongoDB persistence for pipeline runs and frame insights/integrity alerts."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List
import pymongo
from pymongo import MongoClient

from utils.config import MONGO_URI

_CLIENT = None

def _get_client() -> MongoClient:
    global _CLIENT
    if _CLIENT is None:
        # Enforce a 5s connection timeout to crash early if offline
        _CLIENT = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _CLIENT

def _get_db():
    client = _get_client()
    return client["video_intelligence"]

def init_db() -> None:
    """Initialize MongoDB collections and indices."""
    db = _get_db()
    # Ping the server to ensure it is actually online and connected
    db.client.admin.command('ping')
    
    # Ensure optimal indexes
    db["runs"].create_index("run_id", unique=True)
    db["integrity_alerts"].create_index([("run_id", pymongo.ASCENDING), ("frame_no", pymongo.ASCENDING)])

def create_run(run_id: str, filename: str) -> None:
    db = _get_db()
    now = datetime.utcnow().isoformat()
    db["runs"].insert_one({
        "run_id": run_id,
        "filename": filename,
        "status": "processing",
        "summary": None,
        "result_json": None,
        "created_at": now,
        "updated_at": now
    })

def update_run_status(run_id: str, status: str, summary: str | None = None, result: Dict[str, Any] | None = None) -> None:
    db = _get_db()
    now = datetime.utcnow().isoformat()
    db["runs"].update_one(
        {"run_id": run_id},
        {"$set": {
            "status": status,
            "summary": summary,
            "result_json": result,
            "updated_at": now
        }}
    )

def store_frame_insight(run_id: str, insight: Dict[str, Any]) -> None:
    db = _get_db()
    db["integrity_alerts"].insert_one({
        "run_id": run_id,
        "frame_no": insight.get("frame", 0),
        "timestamp_sec": insight.get("timestamp_sec", 0.0),
        "insight_json": insight,
        "created_at": datetime.utcnow().isoformat()
    })

def get_run(run_id: str) -> Dict[str, Any] | None:
    db = _get_db()
    run = db["runs"].find_one({"run_id": run_id})
    if not run:
        return None
    if "_id" in run:
        del run["_id"]
    return run

def get_run_frames(run_id: str) -> List[Dict[str, Any]]:
    db = _get_db()
    cursor = db["integrity_alerts"].find({"run_id": run_id}).sort("frame_no", pymongo.ASCENDING)
    results: List[Dict[str, Any]] = []
    for doc in cursor:
        if "_id" in doc:
            del doc["_id"]
        results.append(doc)
    return results
