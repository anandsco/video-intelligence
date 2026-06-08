"""Flask application entrypoint for Pi-Sense POC."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS

from routes.analysis import analysis_bp
from routes.query import query_bp
from routes.upload import upload_bp
from storage.db import init_db
from utils.config import ANALYSIS_CLIP_DIR, DEBUG, HOST, PORT, YOLO_MODEL_PATH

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
    logger = logging.getLogger(__name__)
    logger.info("Python executable: %s", sys.executable)
    try:
        import ultralytics
        logger.info("Ultralytics version: %s", ultralytics.__version__)
    except Exception as exc:
        logger.warning("Ultralytics import failed: %s", exc)
    try:
        import torch
        logger.info("CUDA available: %s", torch.cuda.is_available())
        logger.info("CUDA device count: %s", torch.cuda.device_count())
        if torch.cuda.is_available():
            logger.info("CUDA device 0: %s", torch.cuda.get_device_name(0))
    except Exception as exc:
        logger.warning("Torch import failed: %s", exc)
    logger.info("YOLO_MODEL_PATH: %s", YOLO_MODEL_PATH or "<default yolov8n.pt>")
    app = create_app()
    app.run(host=HOST, port=PORT, debug=DEBUG)
