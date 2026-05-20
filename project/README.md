# Pi-Sense POC: AI Video Intelligence System

Local end-to-end system with Flask backend + standalone frontend for CCTV video intelligence.

## Features
- Video upload via browser UI
- Async processing pipeline with progress messages
- Frame extraction
- YOLOv8 object detection
- Face detection (face_recognition if installed, OpenCV Haar fallback)
- License plate OCR (EasyOCR)
- Video metadata extraction
- Tampering heuristics (blackout/blur)
- VLM reasoning with Ollama (`llama3.2-vision`) and mock fallback
- Structured JSON result + natural language summary
- Natural language query over indexed insights (local vector search)

## Project Structure
- `backend/` Flask API and modular pipeline
- `frontend/` standalone HTML/CSS/JS dashboard
- `requirements.txt` Python dependencies

## 1. Install Dependencies
```bash
cd /Users/jadenek/Documents/Video_intelligence/project
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Run Flask Backend
```bash
cd /Users/jadenek/Documents/Video_intelligence/project/backend
python app.py
```
Backend runs at `http://127.0.0.1:5001`.

## 3. Open Frontend (Standalone)
Open this file directly in your browser:
- `/Users/jadenek/Documents/Video_intelligence/project/frontend/index.html`

The frontend calls backend via `fetch("http://127.0.0.1:5001/..." )`.

## 4. Optional Ollama Setup
If Ollama is running, VLM analysis uses real vision reasoning.

```bash
ollama pull llama3.2-vision
ollama run llama3.2-vision
```

The backend sends requests to `http://localhost:11434/api/chat`.
If unavailable, VLM module returns a deterministic mock response.

## API Endpoints
- `POST /upload` (form-data: `video`)
- `GET /run/<run_id>`
- `GET /run/<run_id>/frames`
- `POST /query` with JSON body:
```json
{
  "query": "Did we detect any person near a car?"
}
```

## Example Frame Output
```json
{
  "frame": 120,
  "timestamp_sec": 4.8,
  "objects": ["person", "car"],
  "faces_detected": 2,
  "license_plate": "KA01AB1234",
  "tampering_flag": false,
  "tampering_reasons": [],
  "vlm_description": "A person walking near a parked vehicle"
}
```

## Notes
- This is a modular POC optimized for local laptop runs.
- For production, replace local in-memory job cache with Redis/Celery and harden security/auth.
