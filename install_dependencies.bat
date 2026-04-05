@echo off
echo ============================================================
echo Fraud Detection DRL Project - Dependency Installation
echo ============================================================
echo.

echo [1/3] Checking Python installation...
python --version
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please install Python 3.8 or higher from https://www.python.org/
    pause
    exit /b 1
)

echo.
echo [2/3] Upgrading pip...
python -m pip install --upgrade pip

echo.
echo [3/3] Installing project dependencies...
python -m pip install -r requirements.txt

echo.
echo ============================================================
echo Installation Complete!
echo ============================================================
echo.
echo Next steps:
echo 1. Train the model: python train_drl_model.py
echo 2. Run the app: python app.py
echo 3. Open browser: http://localhost:5000
echo.
pause