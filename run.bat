@echo off
setlocal EnableDelayedExpansion

cd /d "%~dp0"

if "%PYTHON_BIN%"=="" set "PYTHON_BIN=python"
set "VENV_DIR=.venv"

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo ^> Creating virtualenv at %VENV_DIR%
    "%PYTHON_BIN%" -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo Failed to create virtualenv. Make sure Python 3.10+ is installed and on PATH.
        exit /b 1
    )
)

call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
    echo Failed to activate virtualenv.
    exit /b 1
)

echo ^> Upgrading pip
python -m pip install --upgrade pip --quiet

echo ^> Installing requirements
pip install -r requirements.txt
if errorlevel 1 (
    echo Failed to install requirements.
    exit /b 1
)

if "%PORT%"=="" set "PORT=7860"

echo.
echo Ready. Open: http://localhost:%PORT%
echo First /segment call will download best_model.pth (~614 MB) into .\models\
echo.

python -m uvicorn app:app --host 0.0.0.0 --port %PORT%
