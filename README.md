---
title: AURA Smart Emotion & Context Detector
emoji: 🎭
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# AURA // Smart Multi-Person Emotion, Condition & Context Detector

**AURA** is a real-time, privacy-first multimodal emotion analysis studio built with **FastAPI**, **PyTorch**, **Vision Transformers (ViT)**, **OpenCV YuNet**, **YOLOv8n**, and an interactive 60fps **emotion-reactive HTML5 Canvas UI**.

It analyzes emotions across **Live Camera feeds**, **Uploaded Photos**, and **Videos**—returning calibrated 7-emotion probability scores, tracking multiple people simultaneously, adapting to challenging lighting/tilt conditions, inferring scene and environmental context, and capturing an annotated keyframe at **every point in a video where an emotion changes**.

---

## Table of Contents

- [Core Capabilities](#core-capabilities)
- [Architecture & Processing Pipeline](#architecture--processing-pipeline)
- [Privacy & Ephemeral Storage Model](#privacy--ephemeral-storage-model)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Local Setup & Usage](#local-setup--usage)
- [API Reference](#api-reference)
- [Deploying to Hugging Face Spaces (Free)](#deploying-to-hugging-face-spaces-free)
- [Running Verification Tests](#running-verification-tests)
- [License](#license)

---

## Core Capabilities

### 1. Three Analysis Modes
- **Live Camera (`WS /ws/live/{session_id}` + HTTP Fallback)**:
  - Streams webcam frames in real time with multi-person bounding boxes, facial landmarks, optional YOLO object boxes, mirror toggle, tracker ID reset, and annotated snapshot export.
- **Photo Lab (`POST /api/analyze/image`)**:
  - Drag-and-drop image upload with interactive clickable face boxes (click any detected person to inspect their individual 7-emotion score breakdown, pose, and crop quality) plus an `Interactive Overlay` / `Annotated Output` toggle.
- **Video Emotion-Change Scanner (`POST /api/analyze/video`)**:
  - Samples video frames at configurable rates (`2`, `3`, or `5` fps) and transition sensitivities (`low`, `balanced`, `high`).
  - Tracks persistent `Person #ID`s across time and extracts an **annotated keyframe at every point where any tracked person's emotion or the overall scene mood changes**.
  - Renders a synchronized `<video>` player, an interactive multi-emotion waveform timeline with clickable transition pins, a filterable Keyframe Gallery, and JSON report export.

### 2. Emotion Scoring & Valence/Arousal Telemetry
Classifies **7 core emotions** with calibrated probability distributions (`sum = 1.0`):
- `happy`, `surprise`, `neutral`, `sad`, `angry`, `fear`, `disgust`
- Computes **Russell's 2D Circumplex** metrics (**Valence** `-1.0` to `+1.0`, **Arousal** `0.0` to `1.0`), **Expression Intensity**, and **Secondary Emotion Blends** (e.g., `Happy + Surprise` when secondary confidence $\ge 20\%$).

### 3. Robustness Under Varying Conditions
- **Visual Condition Telemetry** (`backend/vision_conditions.py`): Computes frame brightness, contrast, Laplacian sharpness, color temperature (`Warm` / `Cool` / `Neutral`), backlighting, and a normalized `quality_score` (`0–100`).
- **Adaptive Low-Light & Backlit Rescue**: Automatically applies adaptive gamma correction, LAB-space CLAHE contrast normalization, and mild unsharp masking when frames or individual face crops are dark, dim, backlit, or low-contrast.
- **Multi-Pass Face Detection**: Primary **YuNet** (`face_detection_yunet_2023mar.onnx`) detector with high-resolution multi-scale pass for wide group shots (`> 1400px`) and **Haar frontal/profile cascade fallback** deduplicated via NMS.
- **Landmark Roll Alignment & TTA**: Uses YuNet 5-point eye landmarks to level tilted heads (`4°–38°` roll) prior to classification, applies **horizontal-flip Test-Time Augmentation (TTA)**, and runs **dual-scale tight-crop blending** (`margin=0.08`) on ambiguous expressions (`confidence < 0.72`) in high-accuracy mode.

### 4. Scene, Environment & Context Understanding
- **Local Context Engine** (`backend/context_engine.py`): Runs **YOLOv8n** (`yolov8n.pt`) to detect surrounding objects (`laptop`, `cell phone`, `cup`, `book`, `dining table`, `chair`, `car`, etc.) and synthesizes:
  - **Setting** (`Workspace / Desk`, `Dining / Social Gathering`, `Indoor Living Space`, `Outdoor / Transit`, `Group / Social Scene`, `Close-Up / Studio Portrait`)
  - **Activity Cues** & **Lighting Atmosphere**
  - **Multi-Person Social Dynamics** (shared alignment vs. contrasting group expressions)
- **Optional Deep VLM Context**: When `GEMINI_API_KEY` is configured, enriches photos and video keyframes with semantic environment & trigger reasoning via **Gemini 2.5 Flash** (with automatic fallback to local telemetry if offline or unset).

### 5. Interactive Emotion-Reactive UI Field
- Full-viewport 60fps HiDPI HTML5 `<canvas>` (`frontend/assets/emotion-field.js`) coupled with interpolated CSS theme variables (`--emo-primary`, `--emo-accent`, `--emo-glow`, `--emo-on-primary`).
- Particle physics, orbital geometry, velocity, and pointer attraction/repulsion morph dynamically across all 7 emotions—synced automatically to Live/Photo/Video detections or controlled manually via the header **Field Mood Strip**.

---

## Architecture & Processing Pipeline

```text
  [Browser UI: Live Camera / Photo Lab / Video Scanner]
         │                    │                   │
   WebSocket / HTTP      Multipart POST      Multipart POST
         ▼                    ▼                   ▼
  ┌──────────────────────────────────────────────────────┐
  │                 FastAPI Server (app.py)              │
  └──────┬────────────────────┬───────────────────┬──────┘
         │                    │                   │
         ▼                    ▼                   ▼
  [Vision Conditions]   [Emotion Engine]    [Context Engine]
  Brightness/Blur/      YuNet + Haar +      YOLOv8n Objects +
  Backlit + Gamma/      Eye-Roll Align +    Setting/Activity +
  LAB CLAHE Rescue      ViT + Flip TTA      Optional Gemini VLM
         │                    │                   │
         └──────────────┬─────┴───────────────────┘
                        ▼
           [Multi-Person IoU + EMA Tracker]
                        │
                        ▼
        [Video Transition Detector & Keyframes]
          (Hysteresis + RAM Frame Store)
```

---

## Privacy & Ephemeral Storage Model

AURA is designed for **zero persistent storage of user photos, videos, or face crops**:
- **Photos**: Decoded and annotated strictly in RAM; responses return in-memory `data:image/jpeg;base64,...` data URLs (`Cache-Control: no-store`). No photo files are written to disk.
- **Videos**: Browser playback uses local `URL.createObjectURL(file)` in client RAM. Uploaded video bytes are written only to a temporary OS file for `cv2.VideoCapture` decoding and **unlinked immediately in a `finally` block** when scanning completes. Extracted transition keyframes live strictly in RAM (`_ephemeral_frames`).
- **Automatic Session Purge**:
  - `POST /api/session/end` immediately wipes all RAM frames, video jobs, and live trackers for a session.
  - Triggered automatically on tab close/refresh (`pagehide` / `beforeunload` via `navigator.sendBeacon`), WebSocket disconnect, `New Photo` / `Scan New Video`, clicking the header **`Purge`** button, server startup/shutdown, and a 15-minute idle TTL reaper (`SESSION_TTL_SEC = 900`).
- **Live Audit Endpoint**: `GET /api/privacy/status` reports active RAM sessions/keyframes and verifies `disk_user_files: 0`.

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Face Detection & Alignment** | OpenCV (`cv2.FaceDetectorYN` YuNet ONNX, Haar Cascades, affine eye-roll alignment, LAB CLAHE) |
| **Emotion Classification** | PyTorch, Hugging Face `transformers` (`trpakov/vit-face-expression` ViT) |
| **Scene & Context** | Ultralytics `YOLOv8n`, custom scene/social heuristics, optional `google-generativeai` (Gemini 2.5 Flash) |
| **Backend & Streaming** | Python 3.11, FastAPI, Uvicorn, WebSockets, NumPy, Pillow |
| **Frontend** | Vanilla HTML5, CSS3 (Glassmorphism, responsive CSS Grid), ES6 Modules, HiDPI HTML5 Canvas, WebRTC `getUserMedia` |
| **Container & Hosting** | Docker (`python:3.11-slim`, `ffmpeg`, `opencv-python-headless`), Hugging Face Spaces |

---

## Project Structure

```text
.
├── backend/
│   ├── __init__.py            # Runtime env setup (USE_TF=0, USE_TORCH=1)
│   ├── app.py                 # FastAPI routes, WebSocket stream, RAM ephemeral store & reaper
│   ├── config.py              # Paths, emotion labels, Valence/Arousal coordinates & themes
│   ├── context_engine.py      # YOLOv8n object/setting cues & optional Gemini VLM context
│   ├── emotion_engine.py      # YuNet + Haar, landmark roll-alignment, TTA ViT classifier
│   ├── tracker.py             # Multi-person IoU/centroid tracker & EMA probability smoothing
│   ├── video_analyzer.py      # Video sampling, transition hysteresis & keyframe annotation
│   └── vision_conditions.py   # Lighting/blur/backlit metrics & adaptive CLAHE/gamma rescue
├── frontend/
│   ├── index.html             # AURA Observatory single-page interface
│   └── assets/
│       ├── app.js             # Camera, Photo Lab, Video Scanner, Timeline & Inspector logic
│       ├── emotion-field.js   # 60fps interactive 7-emotion Canvas physics engine
│       └── styles.css         # Responsive dark-obsidian glassmorphic theme & dynamic tokens
├── scripts/
│   └── download_models.py     # Pre-downloads YuNet ONNX, ViT emotion model, and YOLOv8n
├── tests/
│   └── test_pipeline.py       # End-to-end backend, accuracy & zero-persistence privacy tests
├── Dockerfile                 # Non-root container for Hugging Face Spaces (port 7860)
├── requirements.txt           # Headless Linux container dependencies
├── run.py                     # Uvicorn entrypoint (configurable HOST / PORT)
├── .dockerignore
├── .gitignore
├── LICENSE
└── README.md
```

---

## Local Setup & Usage

### Prerequisites
- Python **3.11**
- *(Optional)* A `GEMINI_API_KEY` environment variable if you want Deep VLM Context enabled.

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Download Pretrained Models
Downloads YuNet (`face_detection_yunet_2023mar.onnx`), `trpakov/vit-face-expression`, and `yolov8n.pt` into `.cache/`:
```bash
python scripts/download_models.py
```

### 3. Run the Server
```bash
python run.py
```
By default, `run.py` binds `http://127.0.0.1:8765` (override with `HOST` and `PORT` environment variables). Open the URL in your browser to use **Live Camera**, **Photo Lab**, and **Video Scanner**.

---

## API Reference

| Method & Path | Description |
|---|---|
| `GET /` | Serves the AURA web interface (`frontend/index.html`) |
| `GET /api/health` | Engine readiness, compute device, YOLO & Deep VLM status, privacy mode |
| `GET /api/privacy/status` | Active ephemeral sessions, RAM keyframes count, and `disk_user_files` audit |
| `POST /api/analyze/image` | Analyzes uploaded photo (`file`, `enable_deep_context`, `session_id`); returns faces, scores, conditions, context, and base64 annotated JPEG |
| `WS /ws/live/{session_id}` | Real-time webcam frame analysis with persistent multi-person tracking |
| `POST /api/analyze/frame` | HTTP fallback endpoint for live camera frame analysis |
| `POST /api/live/reset` | Resets tracked person IDs for a live session |
| `POST /api/analyze/video` | Queues video emotion-change scan (`file`, `sample_fps`, `sensitivity`, `enable_deep_context`, `session_id`) |
| `GET /api/jobs/{job_id}` | Polls video job progress, timeline series, people summary, and transition keyframes |
| `GET /api/ephemeral/{session_id}/{job_id}/{fname}` | Streams an in-memory annotated transition keyframe (`Cache-Control: no-store`) |
| `POST /api/session/end` | Immediately purges all RAM frames, jobs, and trackers for `session_id` |

---

## Deploying to Hugging Face Spaces (Free)

1. Create a new Space at `https://huggingface.co/new-space`:
   - **Space SDK**: `Docker` (Blank)
   - **Hardware**: `CPU basic · 16 GB RAM · Free`
2. *(Optional)* Under **Settings → Variables and secrets**, add `GEMINI_API_KEY`.
3. Push this repository to your Space:
   ```bash
   hf auth login
   git remote add space https://huggingface.co/spaces/<YOUR_USERNAME>/<YOUR_SPACE_NAME>
   git push -u space main
   ```
Hugging Face Spaces builds the `Dockerfile` on port `7860` (`HOST=0.0.0.0`) with pre-cached models and serves the app over HTTPS with WebSocket support (required by browsers for Live Camera access).

---

## Running Verification Tests

Place any sample face images in `tests/fixtures/` (`ex.webp`, `ex1.jpeg`, `ex4.webp`, `download.jpg`) and run:

```bash
python tests/test_pipeline.py
```

The test suite verifies:
- `/api/health` readiness and `ephemeral-ram-only` mode
- Photo emotion detection with in-memory base64 output
- Landmark roll alignment on `+18°` tilted faces
- Adaptive low-light enhancement (`enhanced=True`)
- Multi-person composite detection & live tracking
- Video emotion-change keyframe extraction
- Complete RAM & disk purge verification via `POST /api/session/end` and `GET /api/privacy/status`

---

## License

This project is licensed under the [MIT License](LICENSE).
