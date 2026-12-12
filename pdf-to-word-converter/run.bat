@echo off
setlocal
cd /d "%~dp0"

where python >nul 2>nul
if errorlevel 1 (
    echo Python 3.9 or newer is required. Install Python and try again.
    pause
    exit /b 1
)

python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 9) else 1)"
if errorlevel 1 (
    echo Python 3.9 or newer is required. Install Python and try again.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 (
        echo Could not create the app's Python environment.
        pause
        exit /b 1
    )
)

set "APP_PYTHON=%CD%\.venv\Scripts\python.exe"
"%APP_PYTHON%" -c "import fastapi, pypdf, uvicorn"
if errorlevel 1 (
    echo Installing the app's required packages. Internet access may be needed on first launch.
    "%APP_PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Package installation failed. Check your connection and try again.
        pause
        exit /b 1
    )
)

set "PDF_TO_WORD_OPEN_BROWSER=1"
"%APP_PYTHON%" -m uvicorn app.main:app --host 127.0.0.1 --port 8765
if errorlevel 1 (
    echo The local converter stopped with an error.
    pause
    exit /b 1
)
