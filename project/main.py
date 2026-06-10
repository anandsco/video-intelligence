"""FastAPI entrypoint configuration."""

import logging
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from api.routes import router as api_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Video Event Detection, Clipping, and Captioning System",
    description="A detector-first architecture for Temporal Action Localization and Dense Video Captioning.",
    version="1.0.0"
)

# Setup CORS middleware for local frontend connectivity
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include analysis routes
app.include_router(api_router)

# Mount the static frontend directory containing CSS and JS
FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

@app.get("/")
def serve_gui():
    """Serve the video event analysis frontend GUI."""
    html_path = FRONTEND_DIR / "fastapi_index.html"
    return FileResponse(str(html_path))

@app.get("/health")
def health_check():
    """Service health endpoint."""
    return {"status": "ok", "service": "video-event-pipeline"}

if __name__ == "__main__":
    import uvicorn
    logger.info("Starting FastAPI service on 0.0.0.0:8000...")
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

