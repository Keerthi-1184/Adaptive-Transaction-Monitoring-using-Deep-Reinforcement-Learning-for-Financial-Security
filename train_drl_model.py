"""
Training script for Deep Q-Network (DQN) fraud detection model
Uses Stable-Baselines3 for DRL implementation
"""

import os
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
import matplotlib.pyplot as plt
import pickle
from datetime import datetime

from src.fraud_env import FraudDetectionEnv
from src.data_utils import FraudDataProcessor


def train_dqn_model(
    data_path: str = None,
    total_timesteps: int = 100000,
    learning_rate: float = 0.001,
    buffer_size: int = 100000,
    batch_size: int = 64,
    exploration_fraction: float = 0.1,
    exploration_initial_eps: float = 1.0,
    exploration_final_eps: float = 0.05,
    model_save_dir: str = "Models/trained_models",
    log_dir: str = "logs"
):
    """
    Train a DQN model for fraud detection
    
    Args:
        data_path: Path to dataset CSV file
        total_timesteps: Total training timesteps
        learning_rate: Learning rate for DQN
        buffer_size: Size of replay buffer
        batch_size: Batch size for training
        exploration_fraction: Fraction of timesteps for exploration
        exploration_initial_eps: Initial exploration epsilon
        exploration_final_eps: Final exploration epsilon
        model_save_dir: Directory to save trained model
        log_dir: Directory for training logs
    """
    print("=" * 60)
    print("Training DQN Model for Fraud Detection")
    print("=" * 60)
    
    # Create directories
    os.makedirs(model_save_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    
    # Load and preprocess data
    print("\n[1/5] Loading and preprocessing data...")
    processor = FraudDataProcessor()
    X_train, X_test, y_train, y_test = processor.load_and_preprocess(
        data_path=data_path,
        sample_size=50000  # Use subset for faster training
    )
    
    # Save preprocessors
    processor.save_preprocessors(model_save_dir)
    print(f"✓ Data loaded: {len(X_train)} training, {len(X_test)} test samples")
    
    # Create environment
    print("\n[2/5] Creating DRL environment...")
    env = FraudDetectionEnv(
        X_data=X_train,
        y_data=y_train,
        initial_threshold=0.5,
        window_size=100
    )
    
    # Wrap environment
    env = Monitor(env, log_dir)
    env = DummyVecEnv([lambda: env])
    
    # Create evaluation environment
    eval_env = FraudDetectionEnv(
        X_data=X_test[:5000],  # Use subset for evaluation
        y_data=y_test[:5000],
        initial_threshold=0.5,
        window_size=100
    )
    eval_env = Monitor(eval_env, os.path.join(log_dir, "eval"))
    eval_env = DummyVecEnv([lambda: eval_env])
    
    print("✓ Environment created")
    
    # Create DQN model
    print("\n[3/5] Initializing DQN model...")
    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=learning_rate,
        buffer_size=buffer_size,
        batch_size=batch_size,
        exploration_fraction=exploration_fraction,
        exploration_initial_eps=exploration_initial_eps,
        exploration_final_eps=exploration_final_eps,
        verbose=1,
        tensorboard_log=log_dir,
        device="cpu"  # Use "cuda" if GPU available
    )
    print("✓ DQN model initialized")
    
    # Setup callbacks
    print("\n[4/5] Setting up training callbacks...")
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=model_save_dir,
        log_path=log_dir,
        eval_freq=5000,
        deterministic=True,
        render=False
    )
    
    checkpoint_callback = CheckpointCallback(
        save_freq=10000,
        save_path=model_save_dir,
        name_prefix="dqn_fraud_checkpoint"
    )
    
    print("✓ Callbacks configured")
    
    # Train model
    print("\n[5/5] Training DQN model...")
    print(f"Training for {total_timesteps} timesteps...")
    print("This may take a while. Progress will be logged to tensorboard.")
    
    model.learn(
        total_timesteps=total_timesteps,
        callback=[eval_callback, checkpoint_callback],
        progress_bar=True
    )
    
    # Save final model
    final_model_path = os.path.join(model_save_dir, "dqn_fraud_detection_final")
    model.save(final_model_path)
    print(f"\n✓ Model saved to {final_model_path}")
    
    # Evaluate model
    print("\nEvaluating model performance...")
    mean_reward, std_reward = evaluate_model(model, eval_env, n_episodes=10)
    print(f"Mean reward: {mean_reward:.2f} +/- {std_reward:.2f}")
    
    # Save training metrics
    metrics = {
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'total_timesteps': total_timesteps,
        'training_date': datetime.now().isoformat()
    }
    
    with open(os.path.join(model_save_dir, "training_metrics.pkl"), 'wb') as f:
        pickle.dump(metrics, f)
    
    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model saved to: {model_save_dir}")
    print(f"Logs available at: {log_dir}")
    print("\nTo view training progress, run:")
    print(f"tensorboard --logdir {log_dir}")
    
    return model, processor


def evaluate_model(model, env, n_episodes: int = 10):
    """Evaluate trained model"""
    episode_rewards = []
    
    for episode in range(n_episodes):
        obs = env.reset()
        done = False
        episode_reward = 0
        
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            episode_reward += reward[0]
        
        episode_rewards.append(episode_reward)
    
    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    
    return mean_reward, std_reward


if __name__ == "__main__":
    # Train model
    model, processor = train_dqn_model(
        data_path=None,  # Use synthetic data
        total_timesteps=50000,  # Adjust based on your needs
        learning_rate=0.001,
        buffer_size=50000,
        batch_size=64
    )
    
    print("\nTraining script completed successfully!")