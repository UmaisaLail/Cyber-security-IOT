# Adaptive Spatio-Temporal GNN-RL Framework for Industrial Security
### A Physics-Aware Approach to Mitigating False Data Injection Attacks in Critical Infrastructure

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange) ![GNN](https://img.shields.io/badge/Architecture-GCN%20%2B%20GRU-purple) ![RL](https://img.shields.io/badge/RL-PPO-green)

---

## 1. Executive Summary

### The Problem: Vulnerabilities in Cyber-Physical Systems
Modern Industrial Control Systems (ICS), such as water treatment plants and power grids, are increasingly connected to the internet, exposing them to sophisticated cyber threats. The most critical of these is the **False Data Injection Attack (FDIA)**. In an FDIA, an attacker spoofs sensor readings (e.g., reporting a tank is empty when it is full) to trick the PLC logic into causing physical damage (e.g., turning on a pump effectively destroying it).

**Why Traditional Security Fails:** Standard firewalls and Intrusion Detection Systems (IDS) operate at the network layer. They inspect packet headers and signatures. They **do not understand physics**. If an attacker successfully injects a packet that says "Tank Level = 0", a traditional firewall sees a valid packet and lets it through, failing to recognize that the level physically could not have dropped that fast.

### The Solution: Physics-Aware AI
This project implements a **Digital Twin** security framework using **Geometric Deep Learning**. By mapping the 51 sensors and actuators of the **SWaT (Secure Water Treatment)** testbed into a graph structure, our system learns the complex physical correlations between components.

We employ a **Spatio-Temporal Graph Neural Network (GNN)** to predict the expected state of the plant based on physics. If the actual sensor data deviates significantly from this prediction, an anomaly is flagged. Furthermore, a **Deep Reinforcement Learning (DRL)** agent acts as an automated response system, making split-second mitigation decisions to isolate compromised components before physical damage occurs.

---

## 2. Technical Architecture

### Module 1: Physical Topology (Graph Construction)
Unlike standard Machine Learning approaches that treat sensor data as a flat table of isolated columns, we model the plant as a directed graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$.

*   **Nodes (\mathcal{V}):** The 51 sensors and actuators (Flow meters, Pumps, Valves) in the SWaT dataset.
*   **Edges (\mathcal{E}):** The physical connections (pipes, control loops) connecting them.
*   **Stages:** The graph respects the 6 distinct physical stages of water treatment:
    *   *P1: Raw Water Intake* $\rightarrow$ *P2: Pre-treatment* $\rightarrow$ *P3: Ultrafiltration* $\rightarrow$ *P4: De-chlorination* $\rightarrow$ *P5: Reverse Osmosis* $\rightarrow$ *P6: Distribution*.

By explicitly modeling these connections, the AI understands that a change in *P1* must eventually propagate to *P2*.

### Module 2: Detection (Spatio-Temporal GNN)
This module acts as the "Detection Engine." It predicts the next state of the system.

**1. Spatial Dependency (GCN):**
We utilize **Graph Convolutional Networks (GCN)** to aggregate information from neighboring sensors. For a sensor $v_i$, its feature vector $h_i$ is updated based on its neighbors $\mathcal{N}(i)$:

$$
h_i^{(l+1)} = \sigma \left( \sum_{j \in \mathcal{N}(i) \cup \{i\}} \frac{1}{c_{ij}} W^{(l)} h_j^{(l)} \right)
$$

This allows the model to detect "Spatial Inconsistencies" (e.g., Valve A is open, but Flow Meter B reads zero).

**2. Temporal Dependency (GRU):**
Industrial processes are time-dependent. We feed the spatial embeddings into a **Gated Recurrent Unit (GRU)** to capture historical context. This allows the model to detect "Temporal Inconsistencies" (e.g., Tank level dropping faster than the laws of physics allow).

**3. Anomaly Scoring:**
The model functions as a reconstruction autoencoder. The anomaly score is the deviation between the observed reality $X_t$ and the Digital Twin's prediction $\hat{X}_t$:

$$ 
\text{Anomaly Score} = || X_t - \hat{X}_t ||_2 
$$ 

### Module 3: Mitigation (Reinforcement Learning)
Detection is useless without reaction. We employ **Proximal Policy Optimization (PPO)** to train an autonomous mitigation agent.

*   **State Space (115-Dim):** The agent receives a comprehensive view of the system:
    *   *51-Dim Reconstruction Error:* The "Symptom" (Where is the attack?).
    *   *64-Dim Latent Embedding:* The "Context" (What is the plant's internal state?).
*   **Action Space:** Discrete actions {0: "Normal Operation", 1: "Emergency Isolation"}.
*   **Reward Function:**
    *   +20: Successfully blocking an attack.
    *   -50: Failing to block an attack (Security Breach).
    *   -5: False Positive (Interrupting operations unnecessarily).

---

## 3. Full-Stack Integration

The system is deployed as a cohesive application bridging Python research code with modern web technologies.

*   **MongoDB (Security Vault):**
    *   Acts as an immutable audit trail.
    *   Stores the Graph Topology (Nodes/Links) for visualization.
    *   Logs every detection event (`timestamp`, `anomaly_score`, `rl_action`, `top_anomalous_sensors`) for forensic analysis.

*   **Streamlit HMI (Human-Machine Interface):**
    *   Provides a real-time "Control Room" view for operators.
    *   Visualizes the live GNN error signal.
    *   Displays Explainable AI (XAI) charts identifying the root cause (specific sensors) of an attack.

---

## 4. Dashboard User Guide

When launching the simulation, the dashboard serves as the **Human-Machine Interface (HMI)**. Here is how to interpret the real-time data:

### 1. Global Status Indicators
*   **GNN Global Anomaly Signal:** The "Panic Meter." This metric (0.0 - 1.0+) represents the aggregate deviation between the **observed physics** and the **expected physics**.
    *   *Low (< 0.05):* Normal Operation.
    *   *High (> 0.05):* Potential FDIA Attack detected.
*   **System Status:**
    *   **✅ Operational (Green):** The RL Agent judges the system to be safe.
    *   **🚨 MITIGATION ACTIVE (Red):** The RL Agent has intervened. It detected a critical threat and automatically isolated the compromised subsystem to prevent physical damage.

### 2. Explainable AI (XAI) - The "Who Dunnit?" Chart
*   **Sensor Localization (Bar Chart):** This chart identifies the **Root Cause** of the anomaly.
    *   It ranks the 51 sensors by their individual reconstruction error.
    *   **Interpretation:** If `Sensor_10` shows a large red bar, it means that specific sensor is reporting physically impossible values (e.g., flow without pressure), indicating it is the target of the hacker.

### 3. Simulation Controls
*   **Time Slider:** The sidebar slider allows you to scrub through the simulation timeline, effectively "replaying" the attack scenarios from the SWaT dataset to observe how the AI responds to different attack stages.

---

## 5. Installation & Usage

### Prerequisites
*   Python 3.9+
*   MongoDB (Running locally on default port 27017)

### Step 1: Environment Setup
```bash
# Clone the repository
git clone https://github.com/your-repo/industrial-security-gnn-rl.git
cd industrial-security-gnn-rl

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Database Synchronization
Initialize the MongoDB topology vault. This maps the physics of the plant into the database.
```bash
python3 src/utils/db_sync.py
```
*Expected Output:* `✅ Topology sync complete!`

### Step 3: Run the Dashboard
Launch the Human-Machine Interface to view the simulation.
```bash
# Ensure PYTHONPATH is set to include the project root
PYTHONPATH=. streamlit run src/utils/dashboard.py
```

---

## 6. Project Structure
```
├── data/                   # SWaT Dataset (Normal & Attack CSVs)
├── models/                 # Pre-trained PyTorch weights
│   ├── gnn/gnn_detector.pt
│   └── rl/swat_mitigation_policy.zip
├── src/
│   ├── gnn/                # Graph Neural Network Source
│   ├── rl/                 # Reinforcement Learning Environment
│   ├── preprocessing/      # Graph Builders & Data Loaders
│   └── utils/              # Dashboard & Database Logic
└── README.md
```

## Contact
**Lead Architect:** [Your Name]
**Focus:** Industrial AI, Critical Infrastructure Protection