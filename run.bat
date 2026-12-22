@echo off
title VisionX-Road Server
echo Starting VisionX-Road (WSL Ubuntu)...

rem Purana server agar chal raha ho to band karo (port 5000 free karne ke liye)
wsl -d Ubuntu -- pkill -f "flask --app frontend.app" >nul 2>&1

rem 5 second baad browser khol do (tab tak server ready ho jata hai)
start "" cmd /c "timeout /t 5 /nobreak >nul & start http://127.0.0.1:5000"

echo Browser: http://127.0.0.1:5000   (band karne ke liye Ctrl+C dabao)
wsl -d Ubuntu --cd "%~dp0." -- sh scripts/run_local.sh
pause
