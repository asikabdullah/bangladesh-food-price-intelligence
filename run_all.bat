@echo off
cd /d "%~dp0"
set PY="%~dp0.venv\Scripts\python.exe"

if not exist %PY% (
    echo [ERROR] Virtual environment not found at %PY%
    pause
    exit /b 1
)

echo Starting Bangladesh Price Intelligence API on http://127.0.0.1:8002 ...
start "BD Price API (8002)" /MIN %PY% -m uvicorn app.main:app --host 127.0.0.1 --port 8002

echo Starting Streamlit Dashboard on http://localhost:8502 ...
%PY% -m streamlit run dashboard/app.py --server.port 8502

pause
