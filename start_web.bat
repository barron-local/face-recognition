@echo off
title Face Recognition Web System
echo ============================================================
echo   Face Recognition and Profile Web System (InsightFace)
echo ============================================================
echo.
echo Starting web server at http://127.0.0.1:8000 ...
echo Press Ctrl+C to stop.
echo.

start "" http://127.0.0.1:8000

python -m uvicorn web_app:app --host 127.0.0.1 --port 8000

pause
