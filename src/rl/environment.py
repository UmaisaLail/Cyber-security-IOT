import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import sys
import os

# Ensuring local imports resolve correctly
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))
from src.gnn.model import SpatioTemporalGNN

class SWaTShieldEnv(gym.Env):
    def __init__(self, gnn_model_path, x_data, edge_index):
        super().__init__()
        self.device = torch.device('cpu')
        
        # 1. Load Pre-trained GNN (The "Detection Engine")
        self.gnn = SpatioTemporalGNN(num_nodes=51, window_size=30).to(self.device)
        self.gnn.load_state_dict(torch.load(gnn_model_path))
        self.gnn.eval()
        
        self.data = x_data
        self.edge_index = edge_index
        self.current_step = 0
        
        # Action Space: 0 = Normal, 1 = Trigger Mitigation (Isolate)
        self.action_space = spaces.Discrete(2)
        
        # Observation Space: 51 (GNN Residuals) + 64 (Latent Embedding Placeholder)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(115,), dtype=np.float32)

    def _get_obs(self):
        # Slice the current window of sensor data
        window = self.data[self.current_step].unsqueeze(0).to(self.device)
        with torch.no_grad():
            reconstruction, embedding = self.gnn(window, self.edge_index)
            # Calculate Residuals (Anomaly Signal)
            error = torch.abs(reconstruction - window[:, -1, :]).squeeze().numpy()
            
            # Use actual latent embedding for state context
            embedding = embedding.squeeze().cpu().numpy()
            return np.concatenate([error, embedding]).astype(np.float32)

    def step(self, action):
        obs = self._get_obs()
        error_mean = np.mean(obs[:51])
        
        # Threshold Logic based on Phase 3 GNN Convergence (Loss was ~0.02)
        is_attack = error_mean > 0.05 
        
        reward = 0
        if action == 1 and is_attack:
            reward = 20  # Successful Defense
        elif action == 1 and not is_attack:
            reward = -5  # False Alarm (Costly Interruption)
        elif action == 0 and is_attack:
            reward = -50 # CRITICAL: Security Breach (High Penalty)
        else:
            reward = 1   # Baseline Safe Operation

        self.current_step += 1
        done = self.current_step >= len(self.data) - 1
        return obs, reward, done, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        return self._get_obs(), {}