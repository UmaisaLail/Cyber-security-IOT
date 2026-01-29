import torch

def build_swat_graph():
    """
    Constructs an adjacency list for the 51 SWaT sensors based on 
    industrial process stages.
    """
    # Mapping sensor indices to stages (based on SWaT 2015 documentation)
    stages = {
        "P1": list(range(0, 11)),   # Raw water
        "P2": list(range(11, 21)),  # Pre-treatment
        "P3": list(range(21, 30)),  # Ultrafiltration
        "P4": list(range(30, 39)),  # De-chlorination
        "P5": list(range(39, 48)),  # Reverse Osmosis
        "P6": list(range(48, 51))   # Distribution
    }
    
    edges = []
    # Intra-stage: Connect all sensors within the same stage
    for sensors in stages.values():
        for i in sensors:
            for j in sensors:
                if i != j:
                    edges.append([i, j])
                    
    # Inter-stage: Connect the end of one stage to the start of the next
    stage_keys = list(stages.keys())
    for k in range(len(stage_keys) - 1):
        src = stages[stage_keys[k]][-1]
        dst = stages[stage_keys[k+1]][0]
        edges.append([src, dst])
        edges.append([dst, src]) # Bidirectional

    # Convert to PyTorch Geometric format (Edge Index)
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edge_index

if __name__ == "__main__":
    edge_index = build_swat_graph()
    print(f"✅ Graph Built. Edge Index Shape: {edge_index.shape}")