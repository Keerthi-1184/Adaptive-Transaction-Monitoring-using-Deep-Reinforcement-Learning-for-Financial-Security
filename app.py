from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import sqlite3
from datetime import datetime
import os
import zipfile
import json
import sys

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.drl_model import DRLFraudDetector

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fraud-detection-secure-key-2024'

# Initialize database
def init_db():
    conn = sqlite3.connect('fraud_detection.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS transactions
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  amount REAL,
                  transaction_type TEXT,
                  old_balance_orig REAL,
                  new_balance_orig REAL,
                  old_balance_dest REAL,
                  new_balance_dest REAL,
                  is_fraud INTEGER,
                  confidence REAL,
                  threshold REAL,
                  status TEXT,
                  explanation TEXT)''')
    try:
        c.execute('ALTER TABLE transactions ADD COLUMN explanation TEXT')
        conn.commit()
    except sqlite3.OperationalError:
        pass  # Column already exists
    
    c.execute('''CREATE TABLE IF NOT EXISTS system_metrics
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  timestamp TEXT,
                  total_transactions INTEGER,
                  flagged_transactions INTEGER,
                  fraud_detected INTEGER,
                  current_threshold REAL,
                  precision_score REAL,
                  recall_score REAL,
                  f1_score REAL)''')
    conn.commit()
    conn.close()

# Initialize DRL Fraud Detection Model
print("Initializing DRL Fraud Detection System...")

# Try to load trained model
model_path = None
preprocessor_dir = None

# Check for trained model in different locations
possible_model_paths = [
    'Models/trained_models/dqn_fraud_detection_final',
    'Models/trained_models/best_model',
    'Models/extracted/dqn_fraud_detection_model'
]

for path in possible_model_paths:
    if os.path.exists(path + ".zip"):
        model_path = path
        print(f"[INFO] Found model at: {path}")
        break

# Check for preprocessors
possible_preprocessor_dirs = [
    'Models/trained_models',
    'Models/extracted'
]

for dir_path in possible_preprocessor_dirs:
    if os.path.exists(os.path.join(dir_path, 'scaler.pkl')):
        preprocessor_dir = dir_path
        print(f"[INFO] Found preprocessors at: {dir_path}")
        break

# Initialize DRL model
fraud_model = DRLFraudDetector(
    model_path=model_path,
    preprocessor_dir=preprocessor_dir
)

print("[SUCCESS] Fraud Detection System Ready")

# Transaction type encoding
TRANSACTION_TYPES = {
    'PAYMENT': 0,
    'TRANSFER': 1,
    'CASH_OUT': 2,
    'DEBIT': 3,
    'CASH_IN': 4
}

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/submit_transaction', methods=['POST'])
def submit_transaction():
    """Process a new transaction and detect fraud"""
    try:
        data = request.json
        
        # Extract transaction features
        amount = float(data['amount'])
        trans_type = data['type'].upper()
        old_balance_orig = float(data['oldBalanceOrig'])
        new_balance_orig = float(data['newBalanceOrig'])
        old_balance_dest = float(data.get('oldBalanceDest', 0))
        new_balance_dest = float(data.get('newBalanceDest', 0))
        
        # Encode transaction type
        type_encoded = TRANSACTION_TYPES.get(trans_type, 0)
        
        # Prepare features for model
        features = np.array([
            amount,
            type_encoded,
            old_balance_orig,
            new_balance_orig,
            old_balance_dest,
            new_balance_dest
        ])
        
        # Transform features if preprocessor is available
        if fraud_model.processor.scaler is not None:
            try:
                features_scaled = fraud_model.processor.transform_features(features.reshape(1, -1))
                features = features_scaled[0]
            except:
                pass  # Use original features if transformation fails
        
        # Get fraud prediction and explanation using DRL model
        confidence, action, reasons = fraud_model.predict(features, use_drl=True)
        
        # Determine if transaction is fraud based on confidence and threshold
        is_fraud = 1 if confidence >= fraud_model.get_threshold() else 0
        status = "FLAGGED" if is_fraud else "APPROVED"
        
        # Store explanation as JSON string for DB
        explanation_text = json.dumps(reasons) if reasons else ""
        
        # Store transaction in database
        conn = sqlite3.connect('fraud_detection.db')
        c = conn.cursor()
        c.execute('''INSERT INTO transactions 
                     (timestamp, amount, transaction_type, old_balance_orig, 
                      new_balance_orig, old_balance_dest, new_balance_dest, 
                      is_fraud, confidence, threshold, status, explanation)
                     VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)''',
                  (datetime.now().isoformat(), amount, trans_type,
                   old_balance_orig, new_balance_orig, old_balance_dest,
                   new_balance_dest, is_fraud, confidence, 
                   fraud_model.get_threshold(), status, explanation_text))
        transaction_id = c.lastrowid
        conn.commit()
        conn.close()
        
        # Calculate recent fraud rate and precision/recall for threshold adjustment (use one connection)
        conn = sqlite3.connect('fraud_detection.db')
        c = conn.cursor()
        c.execute('''SELECT COUNT(*) as total, SUM(is_fraud) as fraud_count 
                     FROM transactions 
                     WHERE id > (SELECT MAX(id) - 100 FROM transactions)''')
        result = c.fetchone()
        recent_fraud_rate = result[1] / result[0] if result[0] > 0 else 0
        
        # Get recent rows for precision/recall (same connection, before closing)
        c.execute('''SELECT is_fraud, confidence 
                     FROM transactions 
                     WHERE id > (SELECT MAX(id) - 100 FROM transactions)''')
        recent = c.fetchall()
        conn.close()
        
        if len(recent) > 0:
            true_positives = sum(1 for r in recent if r[0] == 1 and r[1] >= fraud_model.get_threshold())
            false_positives = sum(1 for r in recent if r[0] == 0 and r[1] >= fraud_model.get_threshold())
            false_negatives = sum(1 for r in recent if r[0] == 1 and r[1] < fraud_model.get_threshold())
            
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        else:
            precision = recall = None
        
        # Adaptive threshold adjustment using DRL strategy
        new_threshold = fraud_model.adjust_threshold_adaptive(
            recent_fraud_rate,
            recent_precision=precision,
            recent_recall=recall
        )
        
        return jsonify({
            'success': True,
            'transaction_id': transaction_id,
            'is_fraud': bool(is_fraud),
            'confidence': float(confidence),
            'threshold': float(fraud_model.get_threshold()),
            'status': status,
            'explanation': reasons,
            'timestamp': datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/recent_transactions')
def recent_transactions():
    """Get recent transactions"""
    try:
        limit = request.args.get('limit', 20, type=int)
        
        conn = sqlite3.connect('fraud_detection.db')
        c = conn.cursor()
        try:
            c.execute('''SELECT id, timestamp, amount, transaction_type, 
                                is_fraud, confidence, status, explanation 
                         FROM transactions 
                         ORDER BY id DESC LIMIT ?''', (limit,))
            has_explanation = True
        except sqlite3.OperationalError:
            c.execute('''SELECT id, timestamp, amount, transaction_type, 
                                is_fraud, confidence, status 
                         FROM transactions 
                         ORDER BY id DESC LIMIT ?''', (limit,))
            has_explanation = False
        rows = c.fetchall()
        conn.close()
        
        result = []
        for t in rows:
            if has_explanation and len(t) > 7:
                try:
                    explanation = json.loads(t[7]) if t[7] else []
                except (TypeError, ValueError):
                    explanation = []
            else:
                explanation = []
            result.append({
                'id': t[0],
                'timestamp': t[1],
                'amount': t[2],
                'type': t[3],
                'is_fraud': bool(t[4]),
                'confidence': t[5],
                'status': t[6],
                'explanation': explanation
            })
        
        return jsonify({'success': True, 'transactions': result})
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/metrics')
def get_metrics():
    """Get current system metrics"""
    try:
        conn = sqlite3.connect('fraud_detection.db')
        c = conn.cursor()
        
        # Total transactions
        c.execute('SELECT COUNT(*) FROM transactions')
        total_transactions = c.fetchone()[0]
        
        # Flagged transactions
        c.execute('SELECT COUNT(*) FROM transactions WHERE is_fraud = 1')
        flagged_transactions = c.fetchone()[0]
        
        # Recent performance (last 1000 transactions)
        c.execute('''SELECT is_fraud, confidence 
                     FROM transactions 
                     WHERE id > (SELECT MAX(id) - 1000 FROM transactions)''')
        recent = c.fetchall()
        conn.close()
        
        if len(recent) > 0:
            # Calculate metrics
            true_positives = sum(1 for r in recent if r[0] == 1 and r[1] >= fraud_model.get_threshold())
            false_positives = sum(1 for r in recent if r[0] == 0 and r[1] >= fraud_model.get_threshold())
            false_negatives = sum(1 for r in recent if r[0] == 1 and r[1] < fraud_model.get_threshold())
            
            precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
            recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
            f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        else:
            precision = recall = f1_score = 0
        
        fraud_rate = (flagged_transactions / total_transactions * 100) if total_transactions > 0 else 0
        
        # Get model info
        model_info = fraud_model.get_model_info()
        
        return jsonify({
            'success': True,
            'total_transactions': total_transactions,
            'flagged_transactions': flagged_transactions,
            'fraud_rate': round(fraud_rate, 2),
            'current_threshold': round(fraud_model.get_threshold(), 3),
            'precision': round(precision, 3),
            'recall': round(recall, 3),
            'f1_score': round(f1_score, 3),
            'model_loaded': model_info['model_loaded'],
            'drl_enabled': model_info['model_loaded']
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/update_threshold', methods=['POST'])
def update_threshold():
    """Manually update detection threshold"""
    try:
        data = request.json
        new_threshold = float(data['threshold'])
        
        if 0 <= new_threshold <= 1:
            fraud_model.set_threshold(new_threshold)
            return jsonify({
                'success': True,
                'threshold': fraud_model.get_threshold(),
                'message': 'Threshold updated successfully'
            })
        else:
            return jsonify({
                'success': False,
                'error': 'Threshold must be between 0 and 1'
            }), 400
            
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/transaction_history')
def transaction_history():
    """Get transaction history for charts"""
    try:
        hours = request.args.get('hours', 24, type=int)
        
        conn = sqlite3.connect('fraud_detection.db')
        c = conn.cursor()
        c.execute('''SELECT timestamp, is_fraud, confidence 
                     FROM transactions 
                     ORDER BY id DESC LIMIT 200''')
        transactions = c.fetchall()
        conn.close()
        
        # Prepare data for time series
        timestamps = []
        fraud_counts = []
        legitimate_counts = []
        
        # Group by hour
        hourly_data = {}
        for t in transactions:
            hour = t[0][:13]  # Group by hour
            if hour not in hourly_data:
                hourly_data[hour] = {'fraud': 0, 'legitimate': 0}
            
            if t[1] == 1:
                hourly_data[hour]['fraud'] += 1
            else:
                hourly_data[hour]['legitimate'] += 1
        
        # Sort and format
        sorted_hours = sorted(hourly_data.keys())
        for hour in sorted_hours:
            timestamps.append(hour)
            fraud_counts.append(hourly_data[hour]['fraud'])
            legitimate_counts.append(hourly_data[hour]['legitimate'])
        
        return jsonify({
            'success': True,
            'timestamps': timestamps,
            'fraud_counts': fraud_counts,
            'legitimate_counts': legitimate_counts
        })
        
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

if __name__ == '__main__':
    init_db()
    print("=" * 60)
    print("Fraud Detection System Starting...")
    print("Dashboard: http://localhost:5000")
    print("=" * 60)
    app.run(debug=True, host='0.0.0.0', port=5000)
