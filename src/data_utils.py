"""
Data preprocessing and feature engineering utilities for fraud detection
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import os


class FraudDataProcessor:
    """Handle data preprocessing for fraud detection"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        
    def load_and_preprocess(self, data_path: str = None, sample_size: int = None):
        """
        Load and preprocess fraud detection dataset
        
        Args:
            data_path: Path to CSV file (if None, generates synthetic data)
            sample_size: Number of samples to use (for faster training)
        
        Returns:
            X_train, X_test, y_train, y_test: Preprocessed data splits
        """
        if data_path and os.path.exists(data_path):
            df = pd.read_csv(data_path)
        else:
            # Generate synthetic financial transaction data
            print("Generating synthetic financial transaction data...")
            df = self._generate_synthetic_data(n_samples=100000 if sample_size is None else sample_size)
        
        # Feature engineering
        df = self._engineer_features(df)
        
        # Encode categorical variables
        if 'type' in df.columns:
            df['type_encoded'] = self.label_encoder.fit_transform(df['type'])
        
        # Select features
        feature_cols = ['amount', 'type_encoded', 'oldbalanceOrg', 'newbalanceOrig',
                       'oldbalanceDest', 'newbalanceDest']
        
        # Ensure all columns exist
        available_cols = [col for col in feature_cols if col in df.columns]
        X = df[available_cols].values
        y = df['isFraud'].values if 'isFraud' in df.columns else df['is_fraud'].values
        
        # Store feature names
        self.feature_names = available_cols
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y
        )
        
        print(f"Data loaded: {len(X_train)} training samples, {len(X_test)} test samples")
        print(f"Fraud rate: {y.sum() / len(y) * 100:.2f}%")
        
        return X_train, X_test, y_train, y_test
    
    def _generate_synthetic_data(self, n_samples: int = 100000):
        """Generate synthetic financial transaction data"""
        np.random.seed(42)
        
        data = {
            'step': np.random.randint(1, 744, n_samples),
            'type': np.random.choice(['PAYMENT', 'TRANSFER', 'CASH_OUT', 'DEBIT', 'CASH_IN'], 
                                    n_samples, p=[0.5, 0.2, 0.15, 0.1, 0.05]),
            'amount': np.random.lognormal(mean=8, sigma=1.5, size=n_samples),
            'nameOrig': [f'C{i}' for i in range(n_samples)],
            'oldbalanceOrg': np.random.lognormal(mean=9, sigma=1.5, size=n_samples),
            'newbalanceOrig': np.zeros(n_samples),
            'nameDest': [f'C{i+100000}' for i in range(n_samples)],
            'oldbalanceDest': np.random.lognormal(mean=9, sigma=1.5, size=n_samples),
            'newbalanceDest': np.zeros(n_samples),
            'isFraud': np.zeros(n_samples, dtype=int),
            'isFlaggedFraud': np.zeros(n_samples, dtype=int)
        }
        
        df = pd.DataFrame(data)
        
        # Calculate balances
        df['newbalanceOrig'] = df['oldbalanceOrg'] - df['amount']
        df['newbalanceDest'] = df['oldbalanceDest'] + df['amount']
        
        # Introduce fraud patterns
        fraud_indices = np.random.choice(n_samples, size=int(n_samples * 0.0012), replace=False)
        df.loc[fraud_indices, 'isFraud'] = 1
        
        # Fraud characteristics: high amounts, balance inconsistencies
        for idx in fraud_indices:
            if np.random.random() > 0.5:
                df.loc[idx, 'amount'] = np.random.lognormal(mean=12, sigma=1.5)
            if np.random.random() > 0.5:
                df.loc[idx, 'newbalanceOrig'] = df.loc[idx, 'oldbalanceOrg'] - df.loc[idx, 'amount'] + np.random.uniform(-1000, 1000)
        
        return df
    
    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineer additional features"""
        # Balance difference
        if 'oldbalanceOrg' in df.columns and 'newbalanceOrig' in df.columns:
            df['balanceDiffOrig'] = df['oldbalanceOrg'] - df['newbalanceOrig']
        
        if 'oldbalanceDest' in df.columns and 'newbalanceDest' in df.columns:
            df['balanceDiffDest'] = df['newbalanceDest'] - df['oldbalanceDest']
        
        # Transaction amount ratio
        if 'amount' in df.columns and 'oldbalanceOrg' in df.columns:
            df['amountRatio'] = df['amount'] / (df['oldbalanceOrg'] + 1)
        
        return df
    
    def save_preprocessors(self, save_dir: str):
        """Save scaler and label encoder"""
        os.makedirs(save_dir, exist_ok=True)
        
        with open(os.path.join(save_dir, 'scaler.pkl'), 'wb') as f:
            pickle.dump(self.scaler, f)
        
        with open(os.path.join(save_dir, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(self.label_encoder, f)
        
        with open(os.path.join(save_dir, 'feature_info.pkl'), 'wb') as f:
            pickle.dump({
                'feature_names': self.feature_names,
                'n_features': len(self.feature_names) if self.feature_names else 0
            }, f)
    
    def load_preprocessors(self, save_dir: str):
        """Load scaler and label encoder"""
        with open(os.path.join(save_dir, 'scaler.pkl'), 'rb') as f:
            self.scaler = pickle.load(f)
        
        with open(os.path.join(save_dir, 'label_encoder.pkl'), 'rb') as f:
            self.label_encoder = pickle.load(f)
        
        with open(os.path.join(save_dir, 'feature_info.pkl'), 'rb') as f:
            info = pickle.load(f)
            self.feature_names = info['feature_names']
    
    def transform_features(self, features: np.ndarray) -> np.ndarray:
        """Transform features using fitted scaler"""
        return self.scaler.transform(features)