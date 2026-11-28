# Face Directory

Real-time facial recognition and identity verification system powered by InsightFace Buffalo_l (ArcFace) and FastAPI. Designed with a minimal, document-style interface for profile inspection and identity management.

---

## Overview

Face Directory is a lightweight computer vision pipeline designed for face detection, 512-dimensional feature embedding extraction, and real-time database matching. It incorporates an enterprise-grade face recognition backbone with an inspection workspace built for speed and clarity.

### Core Capabilities

- **State-of-the-Art Face Recognition**: Powered by the ArcFace (`w600k_r50`) deep feature extractor, trained on Glint360k/WebFace600K datasets (>17M images, 360K+ identities).
- **Sub-millisecond Vector Matching**: Cosine similarity indexing over normalized embeddings.
- **Dynamic Subject Prioritization**: Bounding box spatial analysis automatically assigns primary focus (`#1 PRIMARY`) to the subject closest to the sensor.
- **Demographic Attribute Extraction**: Real-time biological gender classification via multi-task landmark analysis.
- **Minimal Workspace UI**: High-density, neutral Notion-style interface without visual clutter or unnecessary decorative elements.
- **Photo Archive & Modal Preview**: Synchronized image capture with persistent thumbnail directory.

---

## System Architecture

```text
├── web_app.py             # FastAPI REST endpoints & ONNX multi-threading configuration
├── face_db.py             # Vector similarity calculations & JSON profile persistence
├── start_web.bat          # Single-click launcher for Windows workstations
├── requirements.txt       # Production dependencies
├── database/
│   └── profiles.json      # Structured profile records & 512-d embeddings
├── static/
│   └── index.html         # Pure CSS/JS single-page workspace interface
└── uploads/               # Persistent face reference images
```

---

## Machine Learning Specifications

| Component | Model Name | Architecture | Purpose |
| :--- | :--- | :--- | :--- |
| Detector | `det_10g.onnx` | RetinaFace (ResNet-50) | High-recall facial localization under extreme angles and occlusions |
| Feature Extractor | `w600k_r50.onnx` | ArcFace (IResNet-50) | 512-dimensional normalized vector representation |
| Landmark Alignment | `2d106det.onnx` | 2D Coordinate Regression | 106-point facial landmark alignment |
| Attribute Estimator | `genderage.onnx` | Multi-task CNN | Gender classification (`Male` / `Female`) |

---

## Hardware Optimization

The system runs on ONNX Runtime with execution-level multithreading optimizations enabled:
- Parallel execution mode across all available host CPU cores (`intra_op_num_threads`).
- Graph optimization set to `ORT_ENABLE_ALL` for operator fusion and constant folding.
- Inference loop calibrated to ~120 ms refresh interval for responsive tracking without thermal throttling.

---

## Installation & Deployment

### Prerequisites
- Python 3.10 to 3.12 (64-bit)
- Windows / macOS / Linux

### Setup

1. Clone repository:
```bash
git clone https://github.com/barron-local/face-recognition.git
cd face-recognition
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Launch server:
```bash
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```
On Windows workstations, double-click `start_web.bat` to launch the server and open the browser interface automatically.

---

## API Reference

### Profile Management

- `GET /api/profiles`: Retrieve list of all registered identities and reference photos.
- `POST /api/register`: Register a new profile with ID, Name, Notes, and Face Image.
- `DELETE /api/profiles/{person_id}`: Remove a record and its vector signature from the database.

### Real-time Recognition

- `POST /api/recognize`: Analyze incoming image frame (binary upload or base64 data URI). Returns detected bounding boxes, matched identities, gender attributes, and verification status.

---

## Data Privacy & Retention

All facial embeddings and profile data are stored locally within the repository (`database/profiles.json` and `uploads/`). No telemetry, analytics, or image payloads are transmitted to external services.
