# Pi-Sense POC & Video Event Intelligence System

This repository contains two main systems:
1. **Flask Backend + Standalone Frontend POC**: An end-to-end local laptop POC for CCTV video uploading, object/face/plate indexing, and natural language query.
2. **FastAPI Video Event Detection, Clipping, and Captioning System**: A production-ready temporal action localization, event clipping, and dense captioning service utilizing a detector-first architecture.

---

## 1. FastAPI Video Event Detection, Clipping, and Captioning System

This system implements a detector-first pipeline where events are localized first, clipped, and captioned afterwards.

### Features
- **Temporal Action Localization**: Motion spikes, shot boundaries, and semantic embedding shift analysis.
- **Robust Feature Fallbacks**: Embedding computation using Hugging Face VideoMAE, falling back to Torchvision ResNet50, then to HSV/RGB color histograms.
- **Event Importance Scoring**: Integrates YOLOv8 object counting and calculates motion + semantic shift to score event importance.
- **Temporal Non-Maximum Suppression (NMS)**: Deduplicates overlapping event proposals.
- **FFmpeg Clip Extraction**: Cuts event segments with configurable context padding.
- **VLM Captioning**: Samples frames uniformly from event clips and generates natural language captions via a local `llama3.2-vision` VLM (Ollama).

### Running the FastAPI Service
To launch the FastAPI server:
```bash
cd project
python main.py
```
The FastAPI documentation will be available at `http://localhost:8000/docs`.

### FastAPI API Endpoints
- **`POST /analyze`**: Upload a video file (multipart form field `video`) to start asynchronous analysis. Returns `job_id`.
- **`GET /status/{job_id}`**: Check progress logs and completion state of an active analysis job.
- **`GET /events/{job_id}`**: Fetch the final structured JSON event timeline for a completed job.
- **`GET /clip/{event_id}`**: Download or stream the H.264 MP4 clip corresponding to the specific event.

---

## 2. Flask Backend + Standalone Frontend POC

End-to-end local system with a Flask backend and browser dashboard.

### Features
- Video upload and indexing via browser UI.
- YOLOv8 object detection, face detection (with OpenCV Haar fallback), and EasyOCR license plate recognition.
- Clock OCR extraction and vector search over frame insights.

### Running the Flask Server
To launch the Flask server:
```bash
cd project
python app.py
```
The Flask dashboard runs at `http://127.0.0.1:5000`.

### Open the Frontend
Open the dashboard in your browser:
- `http://127.0.0.1:5000`

---

## Installation & Setup

1. **Install Python dependencies**:
   ```bash
   cd project
   pip install -r requirements.txt
   ```
2. **Run Ollama for VLM analysis (Optional)**:
   Make sure Ollama is installed and running locally, then pull the required model:
   ```bash
   ollama pull blaifa/InternVL3_5:8b
   ```
   The Flask dashboard uses this model to generate the text summary shown in the UI.
3. **Configure `.env`**:
   - copy `project/.env.example` to `project/.env`
   - set `YOLO_MODEL_PATH` to your `best.pt`
   - set `MONGODB_URL`, `MONGODB_DB`, and Ollama values

---

## API Handoff Docs

If you are integrating the frontend or handing this off to another team, start here:

- `docs/API_INTEGRATION_GUIDE.md`
- `docs/ENVIRONMENT_GUIDE.md`

These docs list:

- all active Flask endpoints
- the older FastAPI job endpoints
- request/response shapes
- environment variable paths
- output file locations
