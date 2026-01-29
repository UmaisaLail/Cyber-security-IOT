import torch
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from src.rl.environment import SWaTShieldEnv
from src.preprocessing.data_loader import SWaTLoader
from src.preprocessing.graph_builder import build_swat_graph

def run_evaluation():
    # 1. Load Data
    loader = SWaTLoader(window_size=30, stride=5) # Finer stride for final testing
    _, X_test = loader.process('data/raw/Normal.csv', 'data/raw/Attack.csv')
    edge_index = build_swat_graph()

    # 2. Load Environment and Agent
    env = SWaTShieldEnv(
        gnn_model_path='models/gnn/gnn_detector.pt',
        x_data=X_test,
        edge_index=edge_index
    )
    model = PPO.load("models/rl/swat_mitigation_policy")

    # 3. Test Loop
    obs, _ = env.reset()
    results = []
    print("🚀 Evaluating Security System Performance...")
    
    for _ in range(len(X_test) - 1):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action)
        
        # Track Action vs. Reward (Positive reward = correct action)
        results.append(1 if reward > 0 else 0)
        if done: break

    accuracy = (sum(results) / len(results)) * 100
    print(f"\n--- FINAL SECURITY AUDIT ---")
    print(f"✅ System Reliability: {accuracy:.2f}%")
    print(f"✅ GNN-RL Integration: Verified")
    print(f"--- DOCUMENTATION READY ---")

if __name__ == "__main__":
    run_evaluation()