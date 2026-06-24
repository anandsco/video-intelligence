# Video Intelligence API Integration Guide

This document is the handoff reference for frontend integration.

## Project Layout

- Flask dashboard app: `project/app.py`
- Active Flask API routes are defined in `project/app.py`
- FastAPI job pipeline routes are defined in `project/api/routes.py`
- Environment template: `project/.env.example`
- Runtime environment file: `project/.env` at the project root

## Runtime Modes

### 1) Active Flask Dashboard Mode

This is the current browser UI and upload workflow.

- Start command: `python app.py`
- Base URL: `http://127.0.0.1:5000`
- Primary use: upload a local video, inspect event timeline, summary, and incident clips

### 2) FastAPI Event Pipeline Mode

This is the older/alternate asynchronous job pipeline.

- Start command: `python main.py`
- Base URL: `http://127.0.0.1:8000`
- Primary use: submit a video, poll job progress, fetch timeline JSON, stream event clips

---

## Environment Variables

Copy `project/.env.example` to `project/.env` and update the values.

### File Locations

- Template file: `C:\Users\Admin\Documents\test_folder\video_inttelligence\project\.env.example`
- Runtime file: `C:\Users\Admin\Documents\test_folder\video_inttelligence\project\.env`

### Flask Dashboard Variables

These are used by `project/app.py` and the `video_analytics` package.

- `YOLO_MODEL_PATH`: full path to the trained YOLO weights
- `VIDEO_SOURCE`: RTSP URL or local file path for live pipeline mode; optional for upload mode
- `CAMERA_ID`: logical camera name used in events
- `MONGODB_URL`: MongoDB connection string
- `MONGODB_DB`: MongoDB database name
- `FRAME_SKIP`: process every Nth frame
- `DETECTION_CONFIDENCE`: YOLO confidence threshold
- `REID_EVERY_N_FRAMES`: tracker ReID refresh interval
- `SNAPSHOT_DIR`: directory used to save event snapshots
- `ROI_ZONES`: JSON string of ROI polygons
- `LOITER_SECONDS`: loitering trigger time
- `SURGE_VELOCITY_THRESHOLD`: minimum mean velocity for surge detection
- `CROWD_COUNT_THRESHOLD`: minimum count before crowd-count event appears
- `FALL_COOLDOWN_SECONDS`: fall cooldown
- `FIGHT_COOLDOWN_SECONDS`: fight cooldown

### FastAPI Pipeline Variables

These are used by the detector-first pipeline in `project/main.py` and `project/configs/config.py`.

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

### Legacy Flask Backend Variables

These are used by `project/backend/app.py` and `project/backend/utils/config.py`.

- `PI_SENSE_HOST`
- `PI_SENSE_PORT`
- `PI_SENSE_DEBUG`
- `MONGO_URI`
- `MAX_SAMPLE_FRAMES`
- `FRAME_SAMPLING_STEP`
- `OLLAMA_URL`
- `OLLAMA_MODEL`
- `LOITERING_THRESHOLD`
- `CROWD_THRESHOLD`
- `RUNNING_SPEED_THRESHOLD`
- `ANALYSIS_FRAME_STEP`
- `ANALYSIS_BATCH_SIZE`
- `EVENT_PADDING_SECONDS`
- `TRACK_CONFIDENCE_THRESHOLD`
- `MIN_TRACK_FRAMES`
- `CLOCK_CROP_Y`

---

## Flask Dashboard API

Base URL: `http://127.0.0.1:5000`

### `POST /api/upload`

Uploads a local video file and starts a background analysis job.

- Request type: `multipart/form-data`
- Form field:
  - `video`: the selected video file

#### Response

```json
{
  "status": "processing",
  "video": "C:/.../uploads/sample.mp4",
  "summary": "C:/.../outputs/sample_summary.json",
  "output_video": "C:/.../uploads/sample.mp4",
  "highlight_clip": "C:/.../outputs/sample_highlight.mp4"
}
```

#### Notes

- The original uploaded video is the primary playback file.
- A highlight clip is generated for the strongest incident.
- The backend job runs in a background thread.

---

### `GET /api/events`

Returns the in-memory recent event queue for the current session.

#### Response

Array of `AnalyticsEvent` JSON objects.

#### Use

- Good for live UI updates while analysis is running
- Contains the most recent events published by the pipeline

---

### `GET /api/summary/latest`

Returns the latest completed or in-progress summary.

#### Success states

- `200`: completed summary JSON
- `202`: processing state, summary not yet ready
- `404`: no upload has been started yet

#### Completed response shape

```json
{
  "status": "completed",
  "frames_processed": 123,
  "output_video": "C:/.../uploads/sample.mp4",
  "highlight_clip": "C:/.../outputs/sample_highlight.mp4",
  "output_video_ready": true,
  "highlight_clip_ready": true,
  "event_counts": {
    "crowd_count": 12,
    "fight": 1,
    "fall": 2
  },
  "narrative": {
    "title": "Possible fight / aggression",
    "dominant_event": "fight",
    "importance": 5.2,
    "counts": {
      "crowd_count": 12,
      "fight": 1,
      "fall": 2
    },
    "top_events": ["fight", "fall", "crowd_count"],
    "video_summary": "A plain-English VLM summary of the video content."
  },
  "summary_status": "generated",
  "events": []
}
```

#### Use

- Main endpoint the frontend should poll after an upload
- Used to render summary cards, incident labels, and playback availability
- `narrative.video_summary` is generated by Ollama using `blaifa/InternVL3_5:8b`
- It should be shown as the human-readable explanation of what happened in the video
- `summary_status` helps the frontend tell the difference between a generated summary and a missing one

---

### `GET /api/video/latest`

Returns the primary playback file.

#### Current behavior

- In this project, the endpoint serves the uploaded original video file
- Returns `202` if the file is not ready or is too small
- Returns `200` with `video/mp4` when ready

#### Use

- Frontend video player source for the original uploaded clip
- This is the safest playback source when annotated rendering is unavailable

---

### `GET /api/clip/latest`

Returns the highlight clip around the strongest detected incident.

#### Behavior

- Returns `202` while the clip is still being written
- Returns `200` with `video/mp4` when ready

#### Use

- Frontend video player source for the best incident clip

---

### `GET /api/summary/<filename>`

Returns a specific summary file from the outputs directory.

- Example: `/api/summary/sample_summary.json`

#### Use

- Debugging
- Direct file retrieval if the frontend already knows the filename

---

### `POST /api/reset`

Clears in-memory dashboard state.

#### Response

```json
{ "status": "cleared" }
```

#### Use

- Clears summary pointers
- Clears recent events queue
- Resets current playback references in the UI

---

### `GET /api/config`

Returns the current dashboard configuration.

#### Response

```json
{
  "crowd_threshold": 10,
  "density_window": 240,
  "density_smoothing": 0.35,
  "thresholds": {
    "min": 1,
    "max": 100,
    "step": 1
  }
}
```

#### Use

- Frontend loads the current density threshold on page refresh
- Useful for showing the active crowd threshold next to the density curve
- Use `density_window` and `density_smoothing` to control the curve rendering behavior

---

### `GET /api/config/thresholds`

Returns all threshold-related controls used by the dashboard.

#### Response

```json
{
  "crowd_threshold": 10,
  "density_window": 240,
  "density_smoothing": 0.35,
  "min": 1,
  "max": 100,
  "step": 1
}
```

#### Use

- Lets the frontend initialize the slider and density controls in one request
- Helpful if the UI wants to load all threshold controls at startup

---

### `POST /api/config/threshold`

Updates the crowd density threshold used by the dashboard UI.

#### Request body

```json
{
  "crowd_threshold": 15
}
```

#### Response

```json
{
  "status": "updated",
  "crowd_threshold": 15
}
```

#### Use

- Lets the frontend update the red-alert threshold without reloading the page
- The density curve can redraw immediately against the stored frame samples

---

### `POST /api/config/thresholds`

Updates one or more density-control parameters.

#### Request body

```json
{
  "crowd_threshold": 15,
  "density_window": 300,
  "density_smoothing": 0.5,
  "min": 1,
  "max": 120,
  "step": 1
}
```

#### Response

```json
{
  "status": "updated",
  "crowd_threshold": 15,
  "density_window": 300,
  "density_smoothing": 0.5,
  "thresholds": {
    "min": 1,
    "max": 120,
    "step": 1
  }
}
```

#### Use

- Frontend can update the curve window, smoothing, and slider bounds from one endpoint
- Keeps all density-tuning controls in sync

---

### `GET /api/density/latest`

Returns the latest density-series data for the current analysis run.

#### Response

```json
{
  "crowd_threshold": 10,
  "density_curve": [],
  "density_alerts": [],
  "density_window": 240,
  "density_smoothing": 0.35,
  "threshold_params": {
    "min": 1,
    "max": 100,
    "step": 1,
    "current": 10
  }
}
```

#### Use

- Feed the density curve UI without parsing the full summary payload
- Render alerts, threshold crossings, and per-frame crowd counts

---

## Event Schema

All events returned by the Flask API are `AnalyticsEvent` objects.

### Common fields

- `event_id`
- `timestamp`
- `frame_index`
- `camera_id`
- `event_type`
- `track_ids`
- `person_count`
- `confidence`
- `snapshot_path`
- `roi_zone`
- `metadata`

### Event types

- `person_detected`
- `crowd_count`
- `fall`
- `fight`
- `crowd_surge`
- `loitering`

### Human-readable behavior

- `crowd_count`: emitted only when the count is above `CROWD_COUNT_THRESHOLD`
- `fight`: emitted when two tracks overlap with sustained motion and velocity
- `fall`: emitted when posture changes from upright to horizontal with downward motion
- `crowd_surge`: emitted when track density and velocity cross the surge rule
- `loitering`: emitted when a track stays inside a zone long enough

---

## FastAPI Job API

Base URL: `http://127.0.0.1:8000`

### `POST /analyze`

Uploads a video and queues a background event-detection/captioning job.

- Request type: `multipart/form-data`
- Form field:
  - `video`: uploaded file

#### Response

```json
{
  "job_id": "uuid-string",
  "status": "queued"
}
```

#### Use

- Kicks off the detector-first pipeline
- Returns immediately with a job id

---

### `GET /status/{job_id}`

Returns the job progress log and status.

#### Possible statuses

- `queued`
- `processing`
- `completed`
- `failed`

#### Response

```json
{
  "job_id": "uuid-string",
  "status": "processing",
  "progress": [
    "Video successfully uploaded.",
    "Frame extraction complete."
  ],
  "error": null
}
```

---

### `GET /events/{job_id}`

Returns the final timeline JSON for a completed job.

#### Behavior

- If the job is still running, returns a message telling the client to poll `/status/{job_id}`
- If the job failed, returns HTTP `500`
- If the job completed, returns the timeline JSON

---

### `GET /clip/{event_id}`

Streams the MP4 clip for a specific event.

#### Use

- Frontend playback for an incident-specific clip
- Event ids come from the timeline returned by `/events/{job_id}`
- Use this only for the generated incident clip; the main video player should still point to `/api/video/latest`

---

## Recommended Frontend Integration Flow

### Flask dashboard flow

1. User uploads a local file to `POST /api/upload`
2. Frontend stores the returned `summary` and playback pointers
3. Poll `GET /api/summary/latest` every few seconds
4. Poll `GET /api/events`
5. Once ready:
   - bind the original video player to `/api/video/latest`
   - bind the clip player to `/api/clip/latest`
   - render `narrative.title` and `narrative.top_events`

### FastAPI job flow

1. User uploads file to `POST /analyze`
2. Poll `GET /status/{job_id}`
3. When `completed`, fetch `GET /events/{job_id}`
4. For each event, fetch `GET /clip/{event_id}`

---

## File Output Locations

### Flask dashboard outputs

- Uploaded videos: `project/uploads/`
- Summary JSON: `project/outputs/*_summary.json`
- Highlight clips: `project/outputs/*_highlight.mp4` or `.avi`
- Snapshots: `project/snapshots/<camera_id>/<date>/`

### FastAPI pipeline outputs

- Uploaded videos: `project/uploads/`
- Extracted frame folders: `project/outputs/<job_id>_frames/`
- Timeline JSON: `project/outputs/<job_id>_timeline.json`
- Event clips: `project/clips/`

---

## Integration Notes

- Always handle `202` from media endpoints as “not ready yet.”
- Do not assume the clip exists until `output_video_ready` or `highlight_clip_ready` is true.
- The original video playback is the safest source for the main player.
- The highlight clip is the only generated playback artifact you should expect to show incident focus.
- Keep a `Clear Results` action in the UI to reset the current session state.
