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

---

## 🪟 Windows Setup (Complete Beginner Guide)

This section provides **step-by-step instructions** for Windows users with **zero technical knowledge**. Follow each step carefully.

---

### 📋 Prerequisites - What You Need to Install First

Before running this project, you need to install 3 things on your computer:
1. **Python** (The programming language)
2. **Git** (To download the project)
3. **MongoDB** (The database)

---

### 🐍 Step 1: Install Python

1. **Open your web browser** and go to: https://www.python.org/downloads/
2. Click the big yellow button that says **"Download Python 3.xx.x"** (the latest version)
3. Once downloaded, **double-click the installer file** (it will be in your Downloads folder)
4. ⚠️ **IMPORTANT:** On the first screen, **CHECK THE BOX** that says:
   - ✅ **"Add Python to PATH"** (This is at the bottom of the installer window)
5. Click **"Install Now"**
6. Wait for installation to complete, then click **"Close"**

**✅ Verify Python is installed:**
1. Press `Windows Key + R` on your keyboard
2. Type `cmd` and press Enter (this opens Command Prompt)
3. Type the following and press Enter:
   ```
   python --version
   ```
4. You should see something like `Python 3.11.x` - this means it worked!

---

### 📦 Step 2: Install Git

1. Go to: https://git-scm.com/download/win
2. The download should start automatically. If not, click **"Click here to download manually"**
3. **Double-click the downloaded installer**
4. Click **"Next"** on every screen (keep all default options)
5. Click **"Install"**
6. Click **"Finish"** when done

**✅ Verify Git is installed:**
1. Open Command Prompt (Press `Windows Key + R`, type `cmd`, press Enter)
2. Type:
   ```
   git --version
   ```
3. You should see something like `git version 2.xx.x`

---

### 🍃 Step 3: Install MongoDB

1. Go to: https://www.mongodb.com/try/download/community
2. Under **"MongoDB Community Server"**, make sure:
   - Version: Select the latest version
   - Platform: **Windows**
   - Package: **msi**
3. Click **"Download"**
4. **Double-click the downloaded `.msi` file**
5. Click **"Next"**
6. Accept the license agreement, click **"Next"**
7. Choose **"Complete"** installation, click **"Next"**
8. ⚠️ **IMPORTANT:** Make sure **"Install MongoDB as a Service"** is checked
9. ✅ Check **"Install MongoDB Compass"** (this is a visual tool to see your data)
10. Click **"Next"**, then **"Install"**
11. Click **"Finish"**

**✅ Verify MongoDB is running:**
1. Press `Windows Key + R`
2. Type `services.msc` and press Enter
3. Scroll down and find **"MongoDB Server"**
4. It should say **"Running"** in the Status column
5. If it says "Stopped", right-click it and select **"Start"**

---

### 📥 Step 4: Download This Project

1. **Create a folder** where you want to store the project:
   - Open File Explorer
   - Go to `C:\` drive
   - Right-click → New → Folder
   - Name it `Projects`

2. **Open Command Prompt:**
   - Press `Windows Key + R`
   - Type `cmd` and press Enter

3. **Navigate to your Projects folder:**
   ```
   cd C:\Projects
   ```

4. **Download the project:**
   ```
   git clone https://github.com/UmaisaLail/Cyber-security-IOT.git
   ```
   Wait for it to finish (you'll see files being downloaded)

5. **Enter the project folder:**
   ```
   cd Cyber-security-IOT
   ```

---

### 🔧 Step 5: Create a Virtual Environment (Recommended)

A virtual environment keeps this project's files separate from other projects. This prevents conflicts.

1. **Make sure you're in the project folder** (from Step 4)

2. **Create the virtual environment:**
   ```
   python -m venv venv
   ```
   (Wait a few seconds - a new folder called `venv` will be created)

3. **Activate the virtual environment:**
   ```
   venv\Scripts\activate
   ```
   
   ✅ **Success indicator:** You should now see `(venv)` at the beginning of your command line, like this:
   ```
   (venv) C:\Projects\Cyber-security-IOT>
   ```

⚠️ **Note:** Every time you open a new Command Prompt to work on this project, you need to:
1. Navigate to the project folder: `cd C:\Projects\Cyber-security-IOT`
2. Activate the virtual environment: `venv\Scripts\activate`

---

### 📚 Step 6: Install Project Dependencies

With your virtual environment activated (you should see `(venv)` at the start of the line):

1. **Upgrade pip first** (pip is Python's package installer):
   ```
   python -m pip install --upgrade pip
   ```

2. **Install PyTorch** (the AI framework - this may take a few minutes):
   ```
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
   ```
   
   ⚠️ If you have an NVIDIA GPU and want faster performance, use this instead:
   ```
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. **Install PyTorch Geometric** (for graph neural networks):
   ```
   pip install torch-geometric
   ```

4. **Install all other required packages:**
   ```
   pip install -r requirements.txt
   ```
   (This will take a few minutes - you'll see many packages being downloaded)

**✅ Verify installation:**
```
pip list
```
You should see a long list of installed packages including `torch`, `streamlit`, `pymongo`, etc.

---

### 🗄️ Step 7: Initialize the Database

This step sets up the database with the plant's physical topology (how sensors connect to each other).

**Run this command:**
```
python src/utils/db_sync.py
```

**✅ Expected Output:**
```
✅ Topology sync complete!
```

If you see an error about MongoDB connection, make sure MongoDB is running (see Step 3 verification).

---

### 🚀 Step 8: Run the Dashboard

Now let's launch the main application!

1. **Set the Python path and run the dashboard:**
   ```
   set PYTHONPATH=.
   streamlit run src/utils/dashboard.py
   ```

2. **Wait a few seconds** - you'll see output like:
   ```
   You can now view your Streamlit app in your browser.

   Local URL: http://localhost:8501
   Network URL: http://192.168.x.x:8501
   ```

3. **Your web browser should open automatically** showing the dashboard. If it doesn't:
   - Open your web browser (Chrome, Firefox, Edge, etc.)
   - Go to: `http://localhost:8501`

4. **🎉 Congratulations!** You should now see the Industrial Security Dashboard!

---

### 🛑 How to Stop the Dashboard

When you're done using the dashboard:
1. Go back to the Command Prompt window where it's running
2. Press `Ctrl + C` on your keyboard
3. Type `Y` and press Enter if it asks for confirmation

---

### 🔄 Quick Start (After First-Time Setup)

Once you've completed the setup above, here's how to run the project in the future:

1. **Open Command Prompt** (`Windows Key + R`, type `cmd`, press Enter)

2. **Navigate to project and activate environment:**
   ```
   cd C:\Projects\Cyber-security-IOT
   venv\Scripts\activate
   ```

3. **Run the dashboard:**
   ```
   set PYTHONPATH=.
   streamlit run src/utils/dashboard.py
   ```

---

### ❓ Troubleshooting Common Issues

#### Issue: "python is not recognized as an internal or external command"
**Solution:** Python wasn't added to PATH. Reinstall Python and make sure to check "Add Python to PATH" during installation.

#### Issue: "pip is not recognized"
**Solution:** Same as above - reinstall Python with "Add Python to PATH" checked.

#### Issue: "No module named 'torch'" or similar
**Solution:** Make sure your virtual environment is activated (you should see `(venv)` at the start of the command line). Then run `pip install -r requirements.txt` again.

#### Issue: "Connection refused" or MongoDB errors
**Solution:** MongoDB is not running. Open Services (`Windows Key + R`, type `services.msc`), find "MongoDB Server", right-click and select "Start".

#### Issue: "PYTHONPATH" errors
**Solution:** Make sure you run `set PYTHONPATH=.` before running the streamlit command. The `.` means "current folder".

#### Issue: Virtual environment won't activate (PowerShell)
**Solution:** If using PowerShell instead of Command Prompt, you may need to run:
```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```
Then try activating again: `venv\Scripts\activate`

#### Issue: "torch-geometric" installation fails
**Solution:** Install it separately after PyTorch:
```
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cpu.html
pip install torch-geometric
```

---

## 🍎 Mac/Linux Setup

```bash
# Clone and enter project
git clone https://github.com/UmaisaLail/Cyber-security-IOT.git
cd Cyber-security-IOT

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install torch torchvision torchaudio
pip install torch-geometric
pip install -r requirements.txt

# Initialize database (make sure MongoDB is running)
python3 src/utils/db_sync.py

# Run dashboard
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

## 7. Contact
**Lead Architect:** Umaisa Lail  
**GitHub:** [@UmaisaLail](https://github.com/UmaisaLail)  
**Focus:** Industrial AI, Critical Infrastructure Protection

---

## 8. License

This project is for educational and research purposes.
