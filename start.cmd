@echo off
setlocal
echo Starting DocuMind Backend (http://127.0.0.1:8000) and Frontend (http://localhost:5173)...
start "DocuMind Backend" cmd /k "cd /d "%~dp0backend" && .venv\Scripts\uvicorn.exe app.main:app --reload --port 8000"
start "DocuMind Frontend" cmd /k "cd /d "%~dp0frontend" && npm run dev"
timeout /t 3 /nobreak >nul
start "" "http://localhost:5173"
endlocal
