# Face Recognition & Profile System

A minimal, high-performance face recognition and profile system powered by **InsightFace (ArcFace w600k / Buffalo_l)** and **FastAPI**.

## Features
- **SOTA Recognition**: Built with ArcFace (NIST FRVT winner) and RetinaFace.
- **Minimal Notion-Style UI**: Clean layout, zero emojis, professional inspection cards.
- **Multi-target Prioritization**: Automatically indexes faces and prioritizes the primary subject.
- **Profile Directory**: Store and review person records with photo previews.
- **Hardware Optimized**: Multi-threaded execution via ONNX Runtime.

## Quick Start (Windows)
Double-click `start_web.bat` or run:
```bash
pip install -r requirements.txt
python -m uvicorn web_app:app --host 127.0.0.1 --port 8000
```
Open your browser at `http://127.0.0.1:8000`.

## Architecture
- `web_app.py`: FastAPI server managing face analysis endpoints.
- `face_db.py`: Embedding vector comparisons and JSON datastore.
- `static/index.html`: Web interface for camera scanning, registering, and records.
