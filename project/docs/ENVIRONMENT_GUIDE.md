# Environment Setup Guide

This file documents where `.env` lives and what each variable is used for.

## Files

- Template: `project/.env.example`
- Runtime file: `project/.env`
- Root directory for both: `C:\Users\Admin\Documents\test_folder\video_inttelligence\project`

## How to use

1. Copy `project/.env.example` to `project/.env`
2. Fill in the values for your machine
3. Restart the backend after every env change
4. If you want video summaries, make sure Ollama is running locally and `blaifa/InternVL3_5:8b` is pulled

## Flask dashboard variables

Used by `project/app.py` and the `video_analytics` package.

- `YOLO_MODEL_PATH`: full absolute path to the trained `.pt` file
- `VIDEO_SOURCE`: optional; leave blank for upload mode
- `CAMERA_ID`: camera label used in the event payloads
- `MONGODB_URL`: MongoDB connection string
- `MONGODB_DB`: MongoDB database name
- `OLLAMA_URL`: Ollama base URL, usually `http://localhost:11434`
- `OLLAMA_VLM_MODEL`: multimodal model name, set to `blaifa/InternVL3_5:8b`
- `FRAME_SKIP`: process every Nth frame
- `DETECTION_CONFIDENCE`: detector confidence threshold
- `REID_EVERY_N_FRAMES`: tracker re-identification interval
- `SNAPSHOT_DIR`: where event snapshots are saved
- `ROI_ZONES`: JSON array of zones
- `LOITER_SECONDS`: loitering threshold
- `SURGE_VELOCITY_THRESHOLD`: crowd-surge velocity threshold
- `CROWD_COUNT_THRESHOLD`: minimum number of people before a crowd-count event is emitted
- `FALL_COOLDOWN_SECONDS`: per-track fall cooldown
- `FIGHT_COOLDOWN_SECONDS`: per-pair fight cooldown

## Dashboard Threshold Control

- The UI exposes a crowd-threshold slider for the density curve
- It does not change the trained model; it only changes the red-alert level used for visualization and alerting
- The backend also exposes `GET /api/config`, `GET /api/config/thresholds`, `POST /api/config/threshold`, `POST /api/config/thresholds`, and `GET /api/density/latest` for frontend integrations

## FastAPI pipeline variables

Used by `project/main.py` and `project/configs/config.py`.

- `PIPELINE_FPS`
- `WINDOW_SIZE_FRAMES`
- `STRIDE_FRAMES`
- `MOTION_SPIKE_THRESHOLD`
- `SEMANTIC_SHIFT_THRESHOLD`
- `SHOT_BOUNDARY_THRESHOLD`
- `MIN_EVENT_DURATION_SEC`
- `EVENT_PADDING_SECONDS`
- `NMS_IOU_THRESHOLD`
- `OLLAMA_URL`
- `OLLAMA_MODEL`
- `VLM_TIMEOUT_SEC`
- `YOLO_MODEL_PATH`

## Legacy backend variables

Used by `project/backend/app.py` and `project/backend/utils/config.py`.

- `PI_SENSE_HOST`
- `PI_SENSE_PORT`
- `PI_SENSE_DEBUG`
- `MONGO_URI`
- `MAX_SAMPLE_FRAMES`
- `FRAME_SAMPLING_STEP`
- `LOITERING_THRESHOLD`
- `CROWD_THRESHOLD`
- `RUNNING_SPEED_THRESHOLD`
- `ANALYSIS_FRAME_STEP`
- `ANALYSIS_BATCH_SIZE`
- `EVENT_PADDING_SECONDS`
- `TRACK_CONFIDENCE_THRESHOLD`
- `MIN_TRACK_FRAMES`
- `CLOCK_CROP_Y`

## Example `.env`

```env
YOLO_MODEL_PATH=C:\models\best.pt
VIDEO_SOURCE=
CAMERA_ID=cam_01
MONGODB_URL=mongodb://localhost:27017
MONGODB_DB=video_analytics
OLLAMA_URL=http://localhost:11434
OLLAMA_VLM_MODEL=blaifa/InternVL3_5:8b
FRAME_SKIP=2
DETECTION_CONFIDENCE=0.4
REID_EVERY_N_FRAMES=5
SNAPSHOT_DIR=./snapshots
ROI_ZONES=[]
LOITER_SECONDS=30
SURGE_VELOCITY_THRESHOLD=8.0
CROWD_COUNT_THRESHOLD=10
FALL_COOLDOWN_SECONDS=5
FIGHT_COOLDOWN_SECONDS=10
```
