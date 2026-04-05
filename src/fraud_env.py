"""
Deep Reinforcement Learning Environment for Fraud Detection
Implements a custom Gymnasium environment for adaptive fraud detection
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Tuple, Dict, Any
import pandas as pd


class FraudDetectionEnv(gym.Env):
    """
    Custom Gymnasium Environment for Adaptive Fraud Detection using DRL
    
    State Space:
        - Transaction features (amount, type, balances, etc.)
        - Current detection threshold
        - Recent fraud rate (sliding window)
        - Historical performance metrics
    
    Action Space:
        - 0: Approve transaction (low risk)
        - 1: Flag as fraud (high risk)
        - 2: Increase threshold (reduce false positives)
        - 3: Decrease threshold (increase sensitivity)
    
    Reward Structure:
        - High reward for correctly detecting fraud
        - Penalty for false positives/negatives
        - Small reward for optimal threshold adjustments
    """
    
    metadata = {"render_modes": ["human"], "render_fps": 4}
    
    def __init__(
        self,
        X_data: np.ndarray,
        y_data: np.ndarray,
        initial_threshold: float = 0.5,
        window_size: int = 100,
        render_mode: Optional[str] = None
    ):
        """
        Initialize the fraud detection environment
        
        Args:
            X_data: Feature matrix (n_samples, n_features)
            y_data: Labels (0=legitimate, 1=fraud)
            initial_threshold: Starting detection threshold
            window_size: Size of sliding window for fraud rate calculation
            render_mode: Rendering mode (optional)
        """
        super(FraudDetectionEnv, self).__init__()
        
        self.X_data = X_data
        self.y_data = y_data
        self.num_transactions = len(X_data)
        self.current_idx = 0
        self.render_mode = render_mode
        
        # Monitoring parameters
        self.threshold = initial_threshold
        self.initial_threshold = initial_threshold
        self.fraud_window = []  # Track recent fraud detections
        self.window_size = window_size
        
        # Define action space: 0=Approve, 1=Flag, 2=Increase Threshold, 3=Decrease Threshold
        self.action_space = spaces.Discrete(4)
        
        # Define observation space: Transaction features + threshold + fraud_rate + performance metrics
        n_features = X_data.shape[1]
        # Features + threshold + fraud_rate + precision + recall
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(n_features + 4,),
            dtype=np.float32
        )
        
        # Performance tracking
        self.true_positives = 0
        self.false_positives = 0
        self.true_negatives = 0
        self.false_negatives = 0
        
        # Episode tracking
        self.episode_rewards = []
        self.episode_length = 0
        
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict] = None
    ) -> Tuple[np.ndarray, Dict]:
        """Reset the environment to initial state"""
        super().reset(seed=seed)
        
        self.current_idx = 0
        self.threshold = self.initial_threshold
        self.fraud_window = []
        
        # Reset performance metrics
        self.true_positives = 0
        self.false_positives = 0
        self.true_negatives = 0
        self.false_negatives = 0
        self.episode_rewards = []
        self.episode_length = 0
        
        observation = self._get_observation()
        info = self._get_info()
        
        return observation, info
    
    def _get_observation(self) -> np.ndarray:
        """Get current state observation"""
        if self.current_idx >= self.num_transactions:
            # Wrap around to beginning
            self.current_idx = 0
        
        # Get current transaction features
        transaction = self.X_data[self.current_idx].astype(np.float32)
        
        # Calculate recent fraud rate
        fraud_rate = np.mean(self.fraud_window) if len(self.fraud_window) > 0 else 0.0
        
        # Calculate performance metrics
        precision = self._calculate_precision()
        recall = self._calculate_recall()
        
        # Combine all features
        obs = np.concatenate([
            transaction,
            [self.threshold],
            [fraud_rate],
            [precision],
            [recall]
        ]).astype(np.float32)
        
        return obs
    
    def _calculate_precision(self) -> float:
        """Calculate precision score"""
        if self.true_positives + self.false_positives == 0:
            return 0.0
        return self.true_positives / (self.true_positives + self.false_positives)
    
    def _calculate_recall(self) -> float:
        """Calculate recall score"""
        if self.true_positives + self.false_negatives == 0:
            return 0.0
        return self.true_positives / (self.true_positives + self.false_negatives)
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        """
        Execute one step in the environment
        
        Args:
            action: Action to take (0-3)
        
        Returns:
            observation: New state observation
            reward: Reward for this step
            terminated: Whether episode is terminated
            truncated: Whether episode is truncated
            info: Additional information
        """
        if self.current_idx >= self.num_transactions:
            # Episode complete
            return self._get_observation(), 0.0, True, False, self._get_info()
        
        actual_label = self.y_data[self.current_idx]
        reward = 0.0
        terminated = False
        truncated = False
        
        # Process action
        if action == 0:  # Approve transaction
            if actual_label == 0:
                reward = 1.0  # Correct approval
                self.true_negatives += 1
            else:
                reward = -10.0  # Missed fraud (high penalty)
                self.false_negatives += 1
                self.fraud_window.append(0)
        
        elif action == 1:  # Flag as fraud
            if actual_label == 1:
                reward = 10.0  # Caught fraud (high reward)
                self.true_positives += 1
                self.fraud_window.append(1)
            else:
                reward = -2.0  # False alarm
                self.false_positives += 1
                self.fraud_window.append(0)
        
        elif action == 2:  # Increase threshold (reduce sensitivity)
            old_threshold = self.threshold
            self.threshold = min(0.95, self.threshold + 0.05)
            # Reward for adjusting threshold (encourages exploration)
            reward = 0.1 if self.threshold != old_threshold else -0.1
        
        elif action == 3:  # Decrease threshold (increase sensitivity)
            old_threshold = self.threshold
            self.threshold = max(0.05, self.threshold - 0.05)
            reward = 0.1 if self.threshold != old_threshold else -0.1
        
        # Maintain sliding window
        if len(self.fraud_window) > self.window_size:
            self.fraud_window.pop(0)
        
        # Move to next transaction
        self.current_idx += 1
        self.episode_length += 1
        self.episode_rewards.append(reward)
        
        # Check if episode is done
        if self.current_idx >= self.num_transactions:
            terminated = True
            # Bonus reward for good overall performance
            accuracy = self._calculate_accuracy()
            if accuracy > 0:
                reward += accuracy * 5.0
        
        observation = self._get_observation()
        info = self._get_info()
        info['reward'] = reward
        
        return observation, reward, terminated, truncated, info
    
    def _calculate_accuracy(self) -> float:
        """Calculate overall accuracy"""
        total = (self.true_positives + self.true_negatives + 
                self.false_positives + self.false_negatives)
        if total == 0:
            return 0.0
        return (self.true_positives + self.true_negatives) / total
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional information about current state"""
        return {
            'threshold': self.threshold,
            'current_idx': self.current_idx,
            'true_positives': self.true_positives,
            'false_positives': self.false_positives,
            'true_negatives': self.true_negatives,
            'false_negatives': self.false_negatives,
            'precision': self._calculate_precision(),
            'recall': self._calculate_recall(),
            'accuracy': self._calculate_accuracy(),
            'episode_length': self.episode_length,
            'total_reward': sum(self.episode_rewards) if self.episode_rewards else 0.0
        }
    
    def render(self):
        """Render the environment (optional)"""
        if self.render_mode == "human":
            print(f"Transaction {self.current_idx}/{self.num_transactions}")
            print(f"Threshold: {self.threshold:.3f}")
            print(f"Precision: {self._calculate_precision():.3f}, Recall: {self._calculate_recall():.3f}")
            print(f"TP: {self.true_positives}, FP: {self.false_positives}, "
                  f"TN: {self.true_negatives}, FN: {self.false_negatives}")
    
    def get_threshold(self) -> float:
        """Get current threshold"""
        return self.threshold
    
    def set_threshold(self, threshold: float):
        """Set detection threshold"""
        self.threshold = np.clip(threshold, 0.05, 0.95)