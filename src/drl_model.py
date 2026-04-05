"""
DRL Model Wrapper for Fraud Detection
Handles model loading, inference, and threshold management
"""

import os
import numpy as np
import pickle
from typing import Tuple, Optional, List

# Try to import DRL dependencies, but allow fallback if not available
try:
    from stable_baselines3 import DQN
    from stable_baselines3.common.vec_env import DummyVecEnv
    DRL_AVAILABLE = True
except ImportError:
    DRL_AVAILABLE = False
    print("Warning: Stable-Baselines3 not available. Using rule-based fallback mode.")

try:
    from src.fraud_env import FraudDetectionEnv
    ENV_AVAILABLE = True
except ImportError:
    ENV_AVAILABLE = False

try:
    from src.data_utils import FraudDataProcessor
    PROCESSOR_AVAILABLE = True
except ImportError:
    PROCESSOR_AVAILABLE = False


class DRLFraudDetector:
    """
    Deep Reinforcement Learning Fraud Detection Model
    Wraps DQN model for real-time fraud detection
    """
    
    def __init__(self, model_path: str = None, preprocessor_dir: str = None):
        """
        Initialize DRL fraud detector
        
        Args:
            model_path: Path to trained DQN model
            preprocessor_dir: Directory containing preprocessors
        """
        self.model = None
        self.processor = FraudDataProcessor()
        self.threshold = 0.5
        self.recent_predictions = []
        self.window_size = 100
        
        # Load preprocessors if available
        if preprocessor_dir and os.path.exists(preprocessor_dir):
            try:
                self.processor.load_preprocessors(preprocessor_dir)
                print(f"✓ Preprocessors loaded from {preprocessor_dir}")
            except Exception as e:
                print(f"Warning: Could not load preprocessors: {e}")
        
        # Load model if available and DRL dependencies are installed
        if DRL_AVAILABLE and model_path and os.path.exists(model_path + ".zip"):
            try:
                self.model = DQN.load(model_path)
                print(f"✓ DRL model loaded from {model_path}")
            except Exception as e:
                print(f"Warning: Could not load DRL model: {e}")
                print("Using rule-based fallback")
        else:
            if not DRL_AVAILABLE:
                print("DRL dependencies not installed, using rule-based fallback")
            else:
                print("DRL model not found, using rule-based fallback")
    
    def predict(self, features: np.ndarray, use_drl: bool = True) -> Tuple[float, int, List[str]]:
        """
        Predict fraud probability, action, and explanation reasons.
        
        Args:
            features: Transaction features array
            use_drl: Whether to use DRL model (if available)
        
        Returns:
            fraud_probability: Probability of fraud (0-1)
            action: Recommended action (0=Approve, 1=Flag)
            reasons: List of human-readable reasons explaining the decision
        """
        if use_drl and self.model is not None:
            prob, action = self._predict_with_drl(features)
            reasons = self._explain(features, prob, action, use_drl=True)
            return prob, action, reasons
        else:
            prob, action, reasons = self._predict_rule_based(features)
            return prob, action, reasons
    
    def _predict_with_drl(self, features: np.ndarray) -> Tuple[float, int]:
        """Predict using DRL model"""
        try:
            # Prepare observation: features + threshold + fraud_rate + precision + recall
            fraud_rate = np.mean(self.recent_predictions) if len(self.recent_predictions) > 0 else 0.0
            precision = 0.8  # Placeholder - could track actual metrics
            recall = 0.7     # Placeholder
            
            # Create observation
            obs = np.concatenate([
                features.flatten(),
                [self.threshold],
                [fraud_rate],
                [precision],
                [recall]
            ]).astype(np.float32)
            
            # Reshape for model input
            obs = obs.reshape(1, -1)
            
            # Get action from DRL model
            action, _ = self.model.predict(obs, deterministic=True)
            action = int(action[0])
            
            # Map action to fraud probability
            if action == 1:  # Flag as fraud
                fraud_prob = 0.8  # High probability
            elif action == 0:  # Approve
                fraud_prob = 0.2  # Low probability
            else:  # Threshold adjustment actions
                fraud_prob = 0.5  # Medium probability
            
            # Store prediction
            self.recent_predictions.append(1 if action == 1 else 0)
            if len(self.recent_predictions) > self.window_size:
                self.recent_predictions.pop(0)
            
            return fraud_prob, action
            
        except Exception as e:
            print(f"DRL prediction error: {e}")
            return self._predict_rule_based(features)
    
    def _explain(self, features: np.ndarray, fraud_prob: float, action: int, use_drl: bool = False) -> List[str]:
        """
        Build human-readable reasons for the prediction (works for both rule-based and DRL).
        Uses the same rule logic as _predict_rule_based to explain why fraud/legitimate.
        """
        amount = float(features[0]) if len(features) > 0 else 0
        old_balance_orig = float(features[2]) if len(features) > 2 else 0
        new_balance_orig = float(features[3]) if len(features) > 3 else 0
        old_balance_dest = float(features[4]) if len(features) > 4 else 0
        new_balance_dest = float(features[5]) if len(features) > 5 else 0
        
        reasons = []
        is_fraud = action == 1 or fraud_prob >= self.threshold
        
        if use_drl and self.model is not None:
            reasons.append("Decision from Deep Q-Network (DQN) model.")
        
        if is_fraud:
            # Explain why it was flagged
            if amount > 200000:
                reasons.append(f"High transaction amount (${amount:,.0f}) exceeds typical threshold.")
            if old_balance_orig > 0:
                expected_new = old_balance_orig - amount
                if abs(new_balance_orig - expected_new) > 1.0:
                    reasons.append("Sender balance after transaction does not match expected value (possible manipulation).")
            if old_balance_dest > 0:
                expected_dest = old_balance_dest + amount
                if abs(new_balance_dest - expected_dest) > 1.0:
                    reasons.append("Receiver balance after transaction does not match expected value.")
            if new_balance_orig == 0 and old_balance_orig > 0:
                reasons.append("Sender account drained to zero in one transaction (common fraud pattern).")
            # If no specific rule fired, add confidence-based reason
            if len(reasons) <= 1:
                reasons.append(f"Fraud confidence ({fraud_prob*100:.1f}%) is above detection threshold ({self.threshold*100:.1f}%).")
        else:
            # Explain why it was approved
            reasons.append("Transaction appears consistent with legitimate patterns.")
            if amount <= 200000:
                reasons.append("Amount within normal range.")
            if old_balance_orig > 0:
                expected_new = old_balance_orig - amount
                if abs(new_balance_orig - expected_new) <= 1.0:
                    reasons.append("Sender balance change is consistent with transaction amount.")
            if new_balance_orig != 0 or old_balance_orig == 0:
                reasons.append("No zero-balance drain pattern detected.")
            reasons.append(f"Confidence ({fraud_prob*100:.1f}%) is below fraud threshold ({self.threshold*100:.1f}%).")
        
        return reasons
    
    def _predict_rule_based(self, features: np.ndarray) -> Tuple[float, int, List[str]]:
        """Fallback rule-based prediction with explanation."""
        amount = features[0]
        old_balance_orig = features[2] if len(features) > 2 else 0
        new_balance_orig = features[3] if len(features) > 3 else 0
        old_balance_dest = features[4] if len(features) > 4 else 0
        new_balance_dest = features[5] if len(features) > 5 else 0
        
        fraud_score = 0.0
        
        # High amount transactions
        if amount > 200000:
            fraud_score += 0.3
        
        # Balance inconsistencies
        if old_balance_orig > 0:
            expected_new_balance = old_balance_orig - amount
            if abs(new_balance_orig - expected_new_balance) > 1.0:
                fraud_score += 0.25
        
        # Destination balance anomalies
        if old_balance_dest > 0:
            expected_dest_balance = old_balance_dest + amount
            if abs(new_balance_dest - expected_dest_balance) > 1.0:
                fraud_score += 0.25
        
        # Zero balance flag
        if new_balance_orig == 0 and old_balance_orig > 0:
            fraud_score += 0.2
        
        # Add some randomness to simulate model uncertainty
        fraud_score += np.random.uniform(-0.1, 0.1)
        fraud_score = np.clip(fraud_score, 0.0, 1.0)
        
        # Determine action
        action = 1 if fraud_score >= self.threshold else 0
        
        reasons = self._explain(features, fraud_score, action, use_drl=False)
        return fraud_score, action, reasons
    
    def adjust_threshold_adaptive(self, recent_fraud_rate: float, 
                                  recent_precision: float = None,
                                  recent_recall: float = None) -> float:
        """
        Adaptively adjust threshold using DRL-based strategy
        
        Args:
            recent_fraud_rate: Recent fraud detection rate
            recent_precision: Recent precision score
            recent_recall: Recent recall score
        
        Returns:
            New threshold value
        """
        if self.model is None:
            # Rule-based threshold adjustment
            if recent_fraud_rate > 0.15:  # High fraud rate
                self.threshold = max(0.3, self.threshold - 0.05)
            elif recent_fraud_rate < 0.05:  # Low fraud rate
                self.threshold = min(0.7, self.threshold + 0.05)
        else:
            # DRL-based adaptive adjustment
            # Use model to decide threshold adjustment
            # This is a simplified version - full implementation would
            # use the DRL agent's threshold adjustment actions
            
            # Calculate adjustment based on performance metrics
            if recent_precision is not None and recent_recall is not None:
                f1_score = 2 * (recent_precision * recent_recall) / (recent_precision + recent_recall + 1e-8)
                
                # Adjust threshold to optimize F1 score
                if f1_score < 0.5:  # Poor performance
                    if recent_precision < recent_recall:
                        # Too many false positives, increase threshold
                        self.threshold = min(0.9, self.threshold + 0.05)
                    else:
                        # Too many false negatives, decrease threshold
                        self.threshold = max(0.1, self.threshold - 0.05)
            
            # Also consider fraud rate
            if recent_fraud_rate > 0.2:  # Very high fraud rate
                self.threshold = max(0.2, self.threshold - 0.03)
            elif recent_fraud_rate < 0.01:  # Very low fraud rate
                self.threshold = min(0.8, self.threshold + 0.03)
        
        return self.threshold
    
    def get_threshold(self) -> float:
        """Get current detection threshold"""
        return self.threshold
    
    def set_threshold(self, threshold: float):
        """Manually set detection threshold"""
        self.threshold = np.clip(threshold, 0.05, 0.95)
    
    def get_model_info(self) -> dict:
        """Get information about loaded model"""
        return {
            'model_loaded': self.model is not None,
            'current_threshold': self.threshold,
            'window_size': self.window_size,
            'recent_fraud_rate': np.mean(self.recent_predictions) if len(self.recent_predictions) > 0 else 0.0
        }