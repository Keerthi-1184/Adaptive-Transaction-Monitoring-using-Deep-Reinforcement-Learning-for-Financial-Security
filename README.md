# 🛡️ FraudShield AI - Adaptive Transaction Monitoring

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Flask](https://img.shields.io/badge/Flask-3.0.0-green.svg)](https://flask.palletsprojects.com/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15.0-orange.svg)](https://www.tensorflow.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Adaptive Transaction Monitoring using Deep Reinforcement Learning for Financial Security**

## 🌟 Overview

FraudShield AI is a cutting-edge fraud detection system that leverages Deep Q-Network (DQN) algorithms to provide real-time, adaptive monitoring of financial transactions. The system continuously learns and evolves, dynamically adjusting detection thresholds based on emerging fraud patterns.

### Key Features

- 🧠 **Deep Reinforcement Learning**: DQN algorithm trained on 6.3M+ transactions
- 🔄 **Adaptive Thresholds**: Self-adjusting detection sensitivity
- ⚡ **Real-Time Detection**: Instant fraud classification with confidence scoring
- 📊 **Live Analytics**: Real-time performance metrics (Precision, Recall, F1-Score)
- 🎨 **Modern UI**: Professional, intuitive dashboard with dark mode
- 📈 **Interactive Charts**: Transaction trends and distribution visualization

## 🏗️ Project Structure

```
Fraudi/
│
├── app.py                      # Flask backend application (DRL-enabled)
├── train_drl_model.py          # DQN model training script
├── setup.py                    # Project setup script
├── requirements.txt            # Python dependencies
├── fraud_detection.db         # SQLite database (auto-created)
│
├── src/                        # Source code modules
│   ├── __init__.py
│   ├── fraud_env.py           # Custom Gymnasium environment for DRL
│   ├── drl_model.py           # DRL model wrapper and inference
│   └── data_utils.py          # Data preprocessing utilities
│
├── Models/
│   ├── trained_models/        # Trained DQN models (after training)
│   ├── extracted/             # Extracted model files
│   └── Fraudia.ipynb          # Training notebook
│
├── logs/                       # Training logs and TensorBoard data
│
├── static/
│   ├── css/
│   │   └── style.css          # Custom styles
│   └── js/
│       └── main.js            # Frontend logic
│
└── templates/
    └── index.html             # Main dashboard
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- 4GB RAM minimum
- Modern web browser (Chrome, Firefox, Edge)

### Installation

#### Option 1: Automated Setup (Recommended)

**Windows:**
```bash
install_dependencies.bat
```

**Linux/macOS:**
```bash
chmod +x install_dependencies.sh
./install_dependencies.sh
```

**Python Setup Script:**
```bash
python setup.py
```

#### Option 2: Manual Installation

1. **Navigate to Project Directory**
```bash
cd Fraudi
```

2. **Create Virtual Environment (Recommended)**
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

3. **Install Dependencies**
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Training the DRL Model

Before running the application, train the DQN model:

```bash
python train_drl_model.py
```

This will:
- Generate/load transaction data
- Create the DRL environment
- Train the DQN model (takes 10-30 minutes depending on hardware)
- Save the trained model to `Models/trained_models/`

**Note:** The application will work without a trained model using rule-based fallback, but DRL features require training.

### Running the Application

1. **Start the Flask Server**
```bash
python app.py
```

2. **Access the Dashboard**
Open your browser and navigate to:
```
http://localhost:5000
```

The system will automatically:
- Initialize the SQLite database
- Load the trained DQN model (if available)
- Start real-time monitoring with adaptive thresholds

## 📖 How to Use

### 1. Submit Transactions

Navigate to the **Monitoring** section and fill in the transaction details:

- **Amount**: Transaction value in dollars
- **Type**: Select from PAYMENT, TRANSFER, CASH_OUT, DEBIT, or CASH_IN
- **Sender Balances**: Old and new balance of the sender
- **Receiver Balances**: Old and new balance of the receiver (optional)

Click **Analyze Transaction** to get instant results.

### 2. View Results

The system provides:
- ✅ **Legitimate** or ⚠️ **Fraud** classification
- **Confidence Score**: 0-100% fraud probability
- **Transaction ID**: Unique identifier for tracking
- **Status**: APPROVED or FLAGGED

### 3. Monitor Performance

The **Dashboard** section displays:
- Total transactions processed
- Number of flagged transactions
- Current fraud detection threshold
- Model performance metrics (Precision, Recall, F1-Score)

### 4. Adjust Threshold

Use the **Threshold Control** slider to manually adjust detection sensitivity:
- **Lower values (0.0-0.3)**: More lenient, fewer false positives
- **Higher values (0.7-1.0)**: More strict, catches more potential fraud

The system also **auto-adjusts** thresholds based on recent fraud patterns.

### 5. Analyze Trends

The **Analytics** section provides:
- Transaction distribution by type
- Confidence score histogram
- Time-series trends of fraud vs legitimate transactions

## 🧬 Technical Architecture

### Deep Q-Network (DQN) Implementation

The fraud detection system uses a **Deep Q-Network (DQN)** agent implemented with **Stable-Baselines3**:

#### State Space
The agent observes:
- **Transaction Features** (6 features):
  1. Transaction amount (normalized)
  2. Transaction type (encoded: PAYMENT, TRANSFER, CASH_OUT, etc.)
  3. Sender's old balance
  4. Sender's new balance
  5. Receiver's old balance
  6. Receiver's new balance
- **System State** (4 additional features):
  7. Current detection threshold
  8. Recent fraud rate (sliding window)
  9. Current precision score
  10. Current recall score

**Total Observation Space:** 10-dimensional continuous vector

#### Action Space
The agent can take 4 discrete actions:
- **Action 0**: Approve transaction (low risk classification)
- **Action 1**: Flag as fraud (high risk classification)
- **Action 2**: Increase detection threshold (reduce false positives)
- **Action 3**: Decrease detection threshold (increase sensitivity)

#### Reward Structure
- **+10.0**: Correctly detecting fraud (True Positive)
- **+1.0**: Correctly approving legitimate transaction (True Negative)
- **-10.0**: Missing fraud (False Negative) - High penalty
- **-2.0**: False alarm (False Positive)
- **+0.1**: Successful threshold adjustment
- **Bonus**: Episode completion reward based on overall accuracy

#### Learning Process
1. **Experience Replay**: Stores past experiences in a replay buffer
2. **Target Network**: Uses separate target network for stable Q-learning
3. **Epsilon-Greedy Exploration**: Balances exploration vs exploitation
4. **Adaptive Thresholds**: Learns optimal threshold adjustment policy

### Adaptive Threshold Management

The system uses **DRL-based adaptive threshold adjustment**:

1. **Real-time Monitoring**: Tracks recent fraud patterns (sliding window)
2. **Performance Metrics**: Calculates precision, recall, F1-score
3. **DRL Decision**: Agent decides when and how much to adjust threshold
4. **Dynamic Adaptation**: Threshold changes based on:
   - Recent fraud rate
   - Model performance (precision/recall)
   - Transaction patterns
   - Historical trends

### Transaction Features

The model analyzes 6 key transaction features:
1. **Amount**: Transaction value (log-normalized)
2. **Type**: Transaction type (one-hot encoded)
3. **Old Balance (Origin)**: Sender's balance before transaction
4. **New Balance (Origin)**: Sender's balance after transaction
5. **Old Balance (Destination)**: Receiver's balance before transaction
6. **New Balance (Destination)**: Receiver's balance after transaction

**Feature Engineering:**
- Balance inconsistencies detection
- Amount-to-balance ratio
- Zero-balance flagging
- StandardScaler normalization

### Tech Stack

- **Backend**: Flask 3.0 (Python)
- **Frontend**: HTML5, CSS3, JavaScript (ES6+)
- **DRL Framework**: Stable-Baselines3 (PyTorch backend)
- **Deep Learning**: TensorFlow 2.15, PyTorch 2.1
- **RL Environment**: Gymnasium 0.29 (OpenAI Gym successor)
- **Data Processing**: Pandas, NumPy, Scikit-learn
- **Database**: SQLite3
- **Visualization**: Chart.js, Matplotlib
- **Icons**: Font Awesome
- **Development**: Jupyter Notebooks

## 📊 Dataset

### PaySim Synthetic Financial Dataset

The system can work with:
- **Real Dataset**: PaySim dataset from Kaggle (6.3M+ transactions)
- **Synthetic Data**: Auto-generated realistic transaction data for testing

**Dataset Features:**
- Transaction type (PAYMENT, TRANSFER, CASH_OUT, DEBIT, CASH_IN)
- Transaction amount
- Sender/receiver balances (before and after)
- Fraud labels (0=Legitimate, 1=Fraud)
- Fraud rate: ~0.12% (realistic imbalanced dataset)

**Data Preprocessing:**
- Feature scaling (StandardScaler)
- Categorical encoding (LabelEncoder)
- Train/test split (80/20)
- Stratified sampling for class balance

## 🎯 Performance Metrics

The system tracks three key metrics:

- **Precision**: Accuracy of fraud predictions (true positives / predicted positives)
- **Recall**: Coverage of actual fraud cases (true positives / actual positives)
- **F1-Score**: Harmonic mean of precision and recall

## 🔧 Configuration

### Training Configuration

Edit `train_drl_model.py` to customize training:

```python
train_dqn_model(
    total_timesteps=100000,      # Training steps (more = better but slower)
    learning_rate=0.001,         # Learning rate
    buffer_size=100000,          # Replay buffer size
    batch_size=64,               # Batch size
    exploration_fraction=0.1,    # Exploration vs exploitation
)
```

### Model Paths

The application looks for trained models in:
1. `Models/trained_models/dqn_fraud_detection_final.zip`
2. `Models/trained_models/best_model.zip`
3. `Models/extracted/dqn_fraud_detection_model.zip`

### Threshold Configuration

**Initial Threshold:** Set in `src/fraud_env.py`:
```python
env = FraudDetectionEnv(
    initial_threshold=0.5,  # Adjust here
    window_size=100
)
```

**Adaptive Adjustment:** Configured in `src/drl_model.py`:
```python
def adjust_threshold_adaptive(self, recent_fraud_rate, ...):
    # Customize adjustment logic here
```

### Database Location

The SQLite database is auto-created at:
```
fraud_detection.db  # In project root directory
```

To reset: Delete the file and restart the application.

### Auto-Refresh Rate

In `static/js/main.js`, modify the refresh interval:
```javascript
metricsUpdateInterval = setInterval(() => {
    loadMetrics();
    loadRecentTransactions();
    updateCharts();
}, 5000); // Change this value (milliseconds)
```

## 🐛 Troubleshooting

### Port Already in Use
If port 5000 is occupied, change it in `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5001)
```

### Model Loading Issues

**DRL Model Not Found:**
- Train the model first: `python train_drl_model.py`
- The app will use rule-based fallback if model is missing
- Check `Models/trained_models/` directory for saved models

**Import Errors:**
```bash
# Ensure src directory is in Python path
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
# Or add to app.py (already included)
```

### Training Issues

**Out of Memory:**
- Reduce `sample_size` in `train_drl_model.py`
- Reduce `buffer_size` and `batch_size`
- Use CPU instead of GPU: `device="cpu"`

**Slow Training:**
- Reduce `total_timesteps` for faster training
- Use smaller dataset: `sample_size=10000`
- Training typically takes 10-30 minutes

### Database Errors
Delete `fraud_detection.db` and restart the application to recreate the database.

### Dependencies Issues

**Installation Fails:**
```bash
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt --force-reinstall
```

**Version Conflicts:**
- Use virtual environment (recommended)
- Check Python version: `python --version` (requires 3.8+)

**GPU Support (Optional):**
```bash
# For CUDA support (if available)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Runtime Errors

**Module Not Found:**
```bash
# Ensure you're in the project root directory
cd Fraudi
python app.py
```

**Environment Issues:**
- Activate virtual environment
- Check all dependencies: `pip list`

## 🎨 Customization

### Change Color Scheme

Edit `static/css/style.css` and modify CSS variables:

```css
:root {
    --primary-color: #667eea;  /* Your primary color */
    --secondary-color: #764ba2; /* Your secondary color */
    /* ... other variables ... */
}
```

### Add New Transaction Types

In `app.py`, add to the `TRANSACTION_TYPES` dictionary:

```python
TRANSACTION_TYPES = {
    'PAYMENT': 0,
    'TRANSFER': 1,
    'YOUR_NEW_TYPE': 5,  # Add here
}
```

## 📈 Future Enhancements

- [x] **DRL Implementation**: Deep Q-Network for fraud detection
- [x] **Adaptive Thresholds**: DRL-based threshold adjustment
- [x] **Model Training Script**: Automated training pipeline
- [ ] **Multi-Agent DRL**: Multiple agents for different fraud patterns
- [ ] **PPO/A3C Algorithms**: Alternative DRL algorithms
- [ ] **Real-time Alert Notifications**: Email/SMS alerts
- [ ] **Advanced Visualization**: 3D charts, heatmaps
- [ ] **Export Reports**: PDF/CSV export functionality
- [ ] **User Authentication**: Role-based access control
- [ ] **API Integration**: RESTful API for external systems
- [ ] **Model Versioning**: Track and compare model versions
- [ ] **A/B Testing**: Compare different models
- [ ] **Mobile App**: React Native mobile application

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👏 Acknowledgments

- **PaySim Dataset**: Kaggle Community
- **Stable-Baselines3**: DQN implementation
- **Chart.js**: Visualization library
- **Font Awesome**: Icon library

## 📧 Support

For issues, questions, or suggestions:
- Open an issue on GitHub
- Contact the development team

## 🌐 Resources

- [PaySim Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)
- [Deep Q-Learning Paper](https://arxiv.org/abs/1312.5602)
- [Flask Documentation](https://flask.palletsprojects.com/)
- [Stable-Baselines3 Docs](https://stable-baselines3.readthedocs.io/)

---

**Built with ❤️ for Financial Security**

*Protecting transactions with the power of Deep Reinforcement Learning*

## 🎓 Project Information

**Project Title**: Adaptive Transaction Monitoring using Deep Reinforcement Learning for Financial Security

**Description**: This project leverages Deep Reinforcement Learning (DRL) to detect suspicious financial transactions and adaptively adjust monitoring thresholds. It aims to enhance fraud detection accuracy in dynamic financial environments.

**Algorithm**: Deep Q-Network (DQN)  
**Framework**: Stable-Baselines3 (PyTorch backend)  
**Dataset**: PaySim (6.3M transactions) or Synthetic Data  
**Tech Stack**: Flask, TensorFlow, PyTorch, Stable-Baselines3, Gymnasium, SQLite

**Key Innovation**: 
- DRL agent learns optimal fraud detection policy
- Adaptive threshold adjustment based on real-time patterns
- Continuous learning from transaction feedback
- Dynamic adaptation to evolving fraud strategies

---

## 📚 References

- [Deep Q-Learning Paper](https://arxiv.org/abs/1312.5602) - Mnih et al., 2013
- [Stable-Baselines3 Documentation](https://stable-baselines3.readthedocs.io/)
- [Gymnasium Documentation](https://gymnasium.farama.org/)
- [PaySim Dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)

---

**Last Updated**: February 2026
