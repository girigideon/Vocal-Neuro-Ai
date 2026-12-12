@echo off
REM =========================================================================
REM VocalNeuro AI - Windows Startup Script
REM Launches the Flask Application with automatic environment detection
REM =========================================================================

echo =========================================================================
echo               VOCALNEURO AI - VOICE SCREENING PLATFORM
echo =========================================================================
echo.

cd /d "%~dp0"

REM 1. Check for Virtual Environment
if exist "venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment 'venv'...
    call venv\Scripts\activate.bat
) else if exist ".venv\Scripts\activate.bat" (
    echo [INFO] Activating virtual environment '.venv'...
    call .venv\Scripts\activate.bat
) else (
    echo [INFO] Using system Python runtime...
)

REM 2. Verify Python Availability
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found in PATH!
    echo Please install Python 3.10+ and add it to your PATH.
    pause
    exit /b 1
)

echo.
echo [INFO] Starting VocalNeuro AI server on http://127.0.0.1:5000 ...
echo [INFO] Press Ctrl+C to terminate the application server.
echo.

set PORT=5000
python app/app.py

if %errorlevel% neq 0 (
    echo.
    echo [ERROR] Server terminated with an error.
    pause
)
