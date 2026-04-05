# 🚀 Quick Start Guide

## Installation & Setup (5 minutes)

### Step 1: Install Dependencies

**Windows:**
```bash
install_dependencies.bat
```

**Linux/macOS:**
```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
```

**Or manually:**
```bash
pip install -r requirements.txt
```

### Step 2: Train the DRL Model (Optional but Recommended)

Train the Deep Q-Network model:
```bash
python train_drl_model.py
```

**Note:** This takes 10-30 minutes. The app will work without training using rule-based fallback.

### Step 3: Run the Application

Start the Flask server:
```bash
python app.py
```

### Step 4: Access Dashboard

Open your browser:
```
http://localhost:5000
```

## Using the System

### Submit a Transaction

1. Fill in transaction details:
   - Amount
   - Transaction Type
   - Sender balances (old/new)
   - Receiver balances (old/new)

2. Click "Analyze Transaction"

3. View results:
   - Fraud probability (0-100%)
   - Status (APPROVED/FLAGGED)
   - Confidence score

### Monitor Performance

The dashboard shows:
- Total transactions processed
- Fraud detection rate
- Current threshold (adaptively adjusted)
- Performance metrics (Precision, Recall, F1-Score)

### Adaptive Thresholds

The system automatically adjusts detection thresholds based on:
- Recent fraud patterns
- Model performance
- Transaction trends

You can also manually adjust using the threshold slider.

## Troubleshooting

### Model Not Found
- Train the model: `python train_drl_model.py`
- Or use rule-based mode (automatic fallback)

### Port Already in Use
- Change port in `app.py`: `app.run(port=5001)`

### Import Errors
- Ensure you're in the project directory
- Activate virtual environment if using one

## Next Steps

- Read full documentation: `README.md`
- Customize training: Edit `train_drl_model.py`
- Modify thresholds: Edit `src/drl_model.py`
- View training logs: `tensorboard --logdir logs`

## Example Transaction

Try this suspicious transaction:
- Amount: 500000
- Type: TRANSFER
- Old Balance Orig: 1000000
- New Balance Orig: 500000
- Old Balance Dest: 0
- New Balance Dest: 500000

This should be flagged as potential fraud!

---

**Need Help?** Check `README.md` for detailed documentation.