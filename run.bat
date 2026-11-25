@echo off
REM run.bat - start the AI Contract Analyzer web app (Windows)
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
    echo The virtual environment is missing. Run setup.bat first.
    exit /b 1
)
call ".venv\Scripts\activate.bat"
echo Starting the app at http://localhost:8501  (press Ctrl+C to stop)
streamlit run app.py
