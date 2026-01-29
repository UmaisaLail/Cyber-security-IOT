import time
import datetime
import pymongo
import torch
import numpy as np
import os
from stable_baselines3 import PPO
from src.rl.environment import SWaTShieldEnv
from src.preprocessing.data_loader import SWaTLoader
from src.preprocessing.graph_builder import build_swat_graph

def run_live_simulation():
    # 1. Database Setup
    mongo_uri = os.getenv("MONGO_URI", "mongodb://localhost:27017/")
    client = pymongo.MongoClient(mongo_uri)
    db = client["swat_security"]
    log_collection = db["security_logs"]
    
    # 2. Load Assets (GNN + RL)
    loader = SWaTLoader(window_size=30, stride=5)
    _, X_test = loader.process('data/raw/Normal.csv', 'data/raw/Attack.csv')
    edge_index = build_swat_graph()
    
    env = SWaTShieldEnv('models/gnn/gnn_detector.pt', X_test, edge_index)
    model = PPO.load("models/rl/swat_mitigation_policy")
    
    print("🚀 Starting Live Simulation. Pushing results to MongoDB...")

    # 3. Simulation Loop
    for i in range(len(X_test)):
        # Get current observation
        window = X_test[i].unsqueeze(0)
        
        with torch.no_grad():
            # Module 2: GNN Detection
            reconstruction, embedding = env.gnn(window, edge_index)
            error_vector = torch.abs(reconstruction - window[:, -1, :]).squeeze().numpy()
            anomaly_score = float(np.mean(error_vector))
            
            # Module 3: RL Mitigation
            # Use real embedding from GNN
            emb_np = embedding.squeeze().cpu().numpy()
            rl_obs = np.concatenate([error_vector, emb_np]).astype(np.float32)
            action, _ = model.predict(rl_obs, deterministic=True)
            
        # 4. Format the Data for MongoDB (The "Teeny Tiny" Detail: JSON compatible)
        log_entry = {
            "timestamp": datetime.datetime.now(),
            "simulation_step": i,
            "anomaly_score": anomaly_score,
            "action": int(action), # 0: Normal, 1: Mitigate
            "status": "🚨 ATTACK DETECTED" if action == 1 else "✅ SECURE",
            "top_anomalous_sensors": [int(idx) for idx in np.argsort(error_vector)[-3:][::-1]]
        }
        
        # 5. Push to Database
        log_collection.insert_one(log_entry)
        
        if i % 10 == 0:
            print(f"Step {i}: Score={anomaly_score:.4f} | Action={log_entry['status']}")
            
        # Slow down simulation to mimic real-time (optional)
        # time.sleep(0.1) 

if __name__ == "__main__":
    run_live_simulation()