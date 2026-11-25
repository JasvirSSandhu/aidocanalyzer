@echo off
REM ==========================================================================
REM  setup.bat - one-click setup for the AI Contract Analyzer (Windows)
REM  Creates .venv, installs requirements, copies .env, downloads the two
REM  neural models and generates the sample contracts.
REM ==========================================================================
setlocal
cd /d "%~dp0"
echo.
echo === AI Contract Analyzer - setup ===

set "PY="
for %%V in (3.12 3.11 3.10) do (
    if not defined PY (
        py -%%V --version >nul 2>nul && set "PY=py -%%V"
    )
)
if not defined PY (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>nul && set "PY=python"
)
if not defined PY (
    echo.
    echo Python 3.10+ was not found.
    echo Install Python 3.11 from https://www.python.org/downloads/release/python-3119/
    echo and tick "Add python.exe to PATH" during installation, then run setup.bat again.
    exit /b 1
)
echo Using: %PY%

if not exist ".venv\Scripts\python.exe" (
    echo [1/5] Creating virtual environment .venv ...
    %PY% -m venv .venv || goto :error
) else (
    echo [1/5] Virtual environment .venv already exists
)

echo [2/5] Installing packages (first time takes a few minutes) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :error
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :error

echo [3/5] Preparing .env ...
if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo       created .env from .env.example - add a free Groq key there for LLM mode
) else (
    echo       .env already exists - left unchanged
)

echo [4/5] Downloading neural models (~200 MB, first time only) ...
".venv\Scripts\python.exe" download_models.py || goto :error

echo [5/5] Generating sample contracts ...
".venv\Scripts\python.exe" data_generator.py || goto :error

echo.
echo Setup complete - run run.bat
exit /b 0

:error
echo.
echo Setup FAILED. Read the message above; see README.md - Troubleshooting.
exit /b 1
