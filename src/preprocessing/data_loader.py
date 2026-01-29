import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
import os

class SWaTLoader:
    def __init__(self, window_size=30, stride=20):
        self.window_size = window_size
        self.stride = stride
        self.scaler = MinMaxScaler()

    def process(self, normal_path, attack_path):
        # Fallback to Lite versions if full files don't exist (for Cloud Deployment)
        if not os.path.exists(normal_path):
            print(f"⚠️ Warning: {normal_path} not found. Trying Lite version...")
            normal_path = normal_path.replace(".csv", "_Lite.csv")
        
        if not os.path.exists(attack_path):
            print(f"⚠️ Warning: {attack_path} not found. Trying Lite version...")
            attack_path = attack_path.replace(".csv", "_Lite.csv")

        if not os.path.exists(normal_path) or not os.path.exists(attack_path):
            raise FileNotFoundError(f"Verify CSV files are in data/raw/ (Checked {normal_path} and {attack_path})")

        df_n = pd.read_csv(normal_path)
        df_a = pd.read_csv(attack_path)

        # 1. Strip spaces from headers
        df_n.columns = df_n.columns.str.strip()
        df_a.columns = df_a.columns.str.strip()

        # 2. Drop metadata
        cols_to_drop = ['Timestamp', 'Normal/Attack', 'Label', 'status']
        df_n = df_n.drop(columns=[c for c in cols_to_drop if c in df_n.columns], errors='ignore')
        df_a = df_a.drop(columns=[c for c in cols_to_drop if c in df_a.columns], errors='ignore')

        # 3. FIX: Handle Missing Values (The 'NaN' prevention)
        df_n = df_n.ffill().bfill().fillna(0)
        df_a = df_a.ffill().bfill().fillna(0)

        # 4. Scaling
        self.scaler.fit(df_n)
        n_scaled = self.scaler.transform(df_n)
        a_scaled = self.scaler.transform(df_a)

        # 5. Windowing
        X_train = self._create_windows(n_scaled)
        X_test = self._create_windows(a_scaled)

        return X_train, X_test

    def _create_windows(self, data):
        X = []
        for i in range(0, len(data) - self.window_size, self.stride):
            X.append(data[i : i + self.window_size])
        return torch.tensor(np.array(X), dtype=torch.float32)