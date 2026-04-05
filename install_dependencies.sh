#!/bin/bash

echo "============================================================"
echo "Fraud Detection DRL Project - Dependency Installation"
echo "============================================================"
echo ""

echo "[1/3] Checking Python installation..."
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python 3 is not installed"
    echo "Please install Python 3.8 or higher"
    exit 1
fi

python3 --version

echo ""
echo "[2/3] Upgrading pip..."
python3 -m pip install --upgrade pip

echo ""
echo "[3/3] Installing project dependencies..."
python3 -m pip install -r requirements.txt

echo ""
echo "============================================================"
echo "Installation Complete!"
echo "============================================================"
echo ""
echo "Next steps:"
echo "1. Train the model: python3 train_drl_model.py"
echo "2. Run the app: python3 app.py"
echo "3. Open browser: http://localhost:5000"
echo ""