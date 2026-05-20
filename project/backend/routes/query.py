"""Natural language query route over indexed frame insights."""

from __future__ import annotations

from flask import Blueprint, jsonify, request

from services.query_engine import run_query

query_bp = Blueprint("query", __name__)


@query_bp.post("/query")
def query_results():
    """Search prior frame insights with a user question."""
    payload = request.get_json(silent=True) or {}
    query = (payload.get("query") or "").strip()
    if not query:
        return jsonify({"error": "'query' is required"}), 400

    result = run_query(query)
    return jsonify(result)
