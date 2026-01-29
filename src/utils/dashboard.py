import streamlit as st
import pandas as pd
import numpy as np
import torch
import plotly.express as px
from stable_baselines3 import PPO
from src.rl.environment import SWaTShieldEnv
from src.preprocessing.data_loader import SWaTLoader
from src.preprocessing.graph_builder import build_swat_graph

# 1. Dashboard Configuration (Streamlit 2026 Standard)
st.set_page_config(page_title="SWaT GNN-RL Security SOC", layout="wide")

st.title("🛡️ SWaT Industrial Security Command Center")
st.subheader("Real-Time Spatio-Temporal GNN Detection & RL Mitigation")

# 2. Asset Loading Logic
@st.cache_resource
def load_assets():
    loader = SWaTLoader(window_size=30, stride=10)
    _, X_test = loader.process('data/raw/Normal.csv', 'data/raw/Attack.csv')
    edge_index = build_swat_graph()
    model = PPO.load("models/rl/swat_mitigation_policy")
    return X_test, edge_index, model

X_test, edge_index, model = load_assets()
env = SWaTShieldEnv('models/gnn/gnn_detector.pt', X_test, edge_index)

# 3. Simulation Sidebar
step = st.sidebar.slider("Simulation Step (Time)", 0, len(X_test)-1, 0)
st.sidebar.info("Simulating live industrial data flow from the SWaT facility.")

# 4. Inference Engine
obs = env.data[step].unsqueeze(0)
with torch.no_grad():
    # FIX: Handle tuple return (reconstruction, embedding)
    reconstruction, embedding = env.gnn(obs, edge_index)
    
    # Calculate Per-Sensor Error for Explainable AI (XAI)
    error_vector = torch.abs(reconstruction - obs[:, -1, :]).squeeze().numpy()
    error_mean = np.mean(error_vector)
    
    # RL Policy Decision
    # FIX: Use real 64-D embedding from GNN
    emb_np = embedding.squeeze().cpu().numpy()
    rl_obs = np.concatenate([error_vector, emb_np]).astype(np.float32)
    action, _ = model.predict(rl_obs, deterministic=True)

# 5. UI Layout - Detection & Mitigation
col_metrics, col_alert = st.columns([1, 1])

with col_metrics:
    st.metric("GNN Global Anomaly Signal", f"{error_mean:.4f}")
    # Using width='stretch' per 2026 Streamlit standard
    st.line_chart(error_vector, width='stretch')

with col_alert:
    if action == 1:
        st.error("🚨 MITIGATION ACTIVE: System Isolated")
        st.write("**Security Protocol:** RL Agent has overridden manual control to prevent physical damage.")
    else:
        st.success("✅ SYSTEM STATUS: Operational")
        st.write("**Security Protocol:** Monitoring spatio-temporal correlations.")

st.divider()

# 6. EXPLAINABLE AI (XAI) - Corrected Plotly Logic
st.write("### 🔍 Explainable AI: Sensor Localization")
xai_col1, xai_col2 = st.columns([2, 1])

with xai_col1:
    # Identify Top 5 contributing sensors
    sensor_indices = np.argsort(error_vector)[-5:][::-1]
    top_errors = error_vector[sensor_indices]
    
    # Corrected DataFrame mapping
    xai_df = pd.DataFrame({
        "Sensor": [f"Sensor {i}" for i in sensor_indices], 
        "Anomaly Score": top_errors
    })
    
    # FIX: Corrected px.bar arguments (removed loose 'x')
    fig = px.bar(
        xai_df, 
        x="Anomaly Score", 
        y="Sensor", 
        orientation='h', 
        title="Root Cause Analysis (Top 5 Sensors)",
        color="Anomaly Score", 
        color_continuous_scale='Reds'
    )
    st.plotly_chart(fig, width='stretch')

with xai_col2:
    st.write("#### Diagnostic Breakdown")
    for i, idx in enumerate(sensor_indices):
        st.warning(f"**#{i+1}: Sensor {idx}**")
        st.caption(f"Residual: {error_vector[idx]:.6f}")

st.divider()
st.write("### Raw Data Buffer")
st.dataframe(pd.DataFrame(obs[0, -1, :].numpy().reshape(1, -1)))