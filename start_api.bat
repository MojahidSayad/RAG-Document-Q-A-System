@echo off
REM RAG API Startup Script for Windows

echo.
echo =========================================
echo   RAG Document Q&A System - Startup
echo =========================================
echo.

REM Check if Python virtual environment exists
if not exist ".venv" (
    echo Error: Virtual environment not found
    echo Please run: python -m venv .venv
    pause
    exit /b 1
)

REM Activate virtual environment
echo Activating virtual environment...
call .venv\Scripts\activate.bat

REM Check if Ollama is running
echo Checking for Ollama service...
timeout /t 2 /nobreak > nul

REM Install/upgrade dependencies
echo Installing/upgrading dependencies...
pip install --quiet --upgrade -r requirements.txt

REM Start FastAPI server
echo.
echo =========================================
echo   Starting FastAPI Server...
echo =========================================
echo.
echo Web UI: http://localhost:8000/index.html
echo API Docs: http://localhost:8000/docs
echo API: http://localhost:8000
echo.
echo Press Ctrl+C to stop the server
echo.

python api.py

pause
