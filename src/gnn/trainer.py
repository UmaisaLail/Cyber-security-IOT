import torch
import torch.optim as optim
import torch.nn as nn
import os
import sys

# Ensure local imports work
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.preprocessing.data_loader import SWaTLoader
from src.preprocessing.graph_builder import build_swat_graph
from src.gnn.model import SpatioTemporalGNN

def train_gnn():
    device = torch.device('cpu') 
    if not os.path.exists('models/gnn'):
        os.makedirs('models/gnn')
    
    # 1. Load Data
    loader = SWaTLoader(window_size=30, stride=50) # Stride 50 is faster/safer for testing
    X_train, _ = loader.process('data/raw/Normal.csv', 'data/raw/Attack.csv')
    edge_index = build_swat_graph().to(device)

    # 2. Initialize Model
    model = SpatioTemporalGNN(num_nodes=51, window_size=30).to(device)
    
    # 3. HARDENED Optimizer: Lower LR + Weight Decay to prevent explosion
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    criterion = nn.MSELoss()

    epochs = 10
    batch_size = 64
    
    print(f"🚀 Training Hardened GNN on {len(X_train)} windows...")
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0
        for i in range(0, len(X_train), batch_size):
            batch_x = X_train[i:i+batch_size].to(device)
            
            optimizer.zero_grad()
            output, _ = model(batch_x, edge_index)
            
            target = batch_x[:, -1, :] 
            loss = criterion(output, target)
            
            # Check for NaN during training
            if torch.isnan(loss):
                print(f"❌ NaN detected at batch {i}. Skipping...")
                continue

            loss.backward()
            
            # 4. GRADIENT CLIPPING: Prevents 'nan' explosion
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            epoch_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_loss/(len(X_train)/batch_size):.6f}")

    torch.save(model.state_dict(), 'models/gnn/gnn_detector.pt')
    print("✅ Hardened GNN Saved.")

if __name__ == "__main__":
    train_gnn()