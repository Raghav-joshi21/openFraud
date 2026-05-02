from pyod.models.iforest import IForest
import pandas as pd
import numpy as np


class MLDetector:
    def __init__(self, contamination=0.1):
        self.model = IForest(contamination=contamination, random_state=42, n_jobs=-1)
        self.feature_cols = ['amount', 'amount_zscore', 'tx_count_1h']

    def train_and_score(self, df: pd.DataFrame, progress_callback=None):
        if progress_callback:
            progress_callback("Training Isolation Forest...")
        X = df[self.feature_cols].fillna(0)

        self.model.fit(X.values)

        df['anomaly_score'] = self.model.decision_function(X.values)

        min_s = df['anomaly_score'].min()
        max_s = df['anomaly_score'].max()
        if max_s > min_s:
            df['anomaly_score'] = (df['anomaly_score'] - min_s) / (max_s - min_s)
        else:
            df['anomaly_score'] = 0.0

        return df
