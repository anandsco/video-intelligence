"""Flask application entrypoint for Pi-Sense POC."""

from __future__ import annotations

import logging
from pathlib import Path

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

from routes.analysis import analysis_bp
from routes.query import query_bp
from routes.upload import upload_bp
from storage.db import init_db
from utils.config import ANALYSIS_CLIP_DIR, DEBUG, HOST, PORT

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"


def create_app() -> Flask:
    """Factory used both by local run and tests."""
    app = Flask(__name__)
    CORS(app)

    # In-memory live job cache. Final state is also persisted in SQLite.
    app.config["JOBS"] = {}
    app.config["EVENT_JOBS"] = {}

    app.register_blueprint(upload_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(query_bp)

    @app.get("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.get("/analysis-clips/<path:filename>")
    def analysis_clips(filename: str):
        return send_from_directory(ANALYSIS_CLIP_DIR, filename, as_attachment=False)

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/<path:filename>")
    def frontend_assets(filename: str):
        asset_path = FRONTEND_DIR / filename
        if asset_path.exists():
            return send_from_directory(FRONTEND_DIR, filename)
        return jsonify({"error": "not found"}), 404

    init_db()
    return app


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    app = create_app()
    app.run(host=HOST, port=PORT, debug=DEBUG)
