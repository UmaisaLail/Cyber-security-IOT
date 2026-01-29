import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class SpatioTemporalGNN(nn.Module):
    def __init__(self, num_nodes=51, window_size=30, hidden_dim=64):
        super().__init__()
        # Spatial Layer
        self.conv1 = GCNConv(window_size, hidden_dim)
        
        # FIX: BatchNorm must match hidden_dim (64), not num_nodes (51)
        self.bn1 = nn.BatchNorm1d(hidden_dim)
        
        # Temporal Layer
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        
        # Output Reconstruction
        self.fc = nn.Linear(hidden_dim, num_nodes)

    def forward(self, x, edge_index):
        # x: [Batch, Window, Nodes] -> [Batch, Nodes, Window]
        x = x.permute(0, 2, 1)
        batch_size = x.size(0)
        
        # 1. Spatial Processing
        # Result of GCNConv is [Nodes, Hidden]
        embeddings = []
        for i in range(batch_size):
            out = F.relu(self.conv1(x[i], edge_index))
            embeddings.append(out)
        
        spatial_out = torch.stack(embeddings) # [Batch, Nodes, Hidden]
        
        # 2. Stabilization
        # Transpose to [Batch, Hidden, Nodes] so BatchNorm works on Hidden features
        spatial_out = spatial_out.transpose(1, 2) 
        spatial_out = self.bn1(spatial_out)
        spatial_out = spatial_out.transpose(1, 2) # Back to [Batch, Nodes, Hidden]
        
        # 3. Temporal Processing (GRU)
        # Input: [Batch, Seq(Nodes), Input(Hidden)]
        spatial_out, _ = self.gru(spatial_out)

        # 4. Global Pooling (Capturing Plant State)
        pooled = torch.mean(spatial_out, dim=1) 
        
        # 5. Reconstruction
        reconstruction = self.fc(pooled)
        
        return reconstruction, pooled