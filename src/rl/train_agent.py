import os
import sys
import torch
from stable_baselines3 import PPO
from src.rl.environment import SWaTShieldEnv
from src.preprocessing.data_loader import SWaTLoader
from src.preprocessing.graph_builder import build_swat_graph

# Setup Project Path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

def train_rl():
    os.makedirs('models/rl', exist_ok=True)
    
    # 1. Load Data for RL Training (Focus on Attack scenarios)
    loader = SWaTLoader(window_size=30, stride=10)
    print("Pre-processing datasets for RL environment...")
    _, X_test = loader.process('data/raw/Normal.csv', 'data/raw/Attack.csv')
    edge_index = build_swat_graph()

    # 2. Instantiate the Environment
    env = SWaTShieldEnv(
        gnn_model_path='models/gnn/gnn_detector.pt',
        x_data=X_test,
        edge_index=edge_index
    )

    # 3. Define the PPO Agent
    print("🚀 Initializing Phase 4: PPO Mitigation Policy...")
    model = PPO("MlpPolicy", env, verbose=1, device='cpu', learning_rate=0.0003)

    # 4. Train the Agent
    print("Agent is now learning to mitigate cyber-physical attacks...")
    model.learn(total_timesteps=30000)

    # 5. Final Save
    model.save("models/rl/swat_mitigation_policy")
    print("✅ Phase 4 Complete: RL Policy Saved.")

if __name__ == "__main__":
    train_rl()