@echo off
title Face Recognition Web System
echo Starting web server at http://127.0.0.1:8000 ...
echo Press Ctrl+C to stop.
echo.

start /b powershell -NoProfile -Command "for ($i=0; $i -lt 180; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000'; break } } catch {}; Start-Sleep -Seconds 1 }"

python -m uvicorn web_app:app --host 127.0.0.1 --port 8000

pause
