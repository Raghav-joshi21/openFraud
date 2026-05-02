import pandas as pd
import numpy as np
from src.engine.features import FeatureFactory
from src.engine.ml_detector import MLDetector
from src.engine.rules import RuleEngine
from pathlib import Path


class FraudRunner:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = dataset_dir
        self.factory = FeatureFactory(dataset_dir)
        self.ml_detector = MLDetector()
        self.rule_engine = RuleEngine(self.factory.locations)

    def run_pipeline(self, threshold=0.5, progress_callback=None):
        cb = progress_callback or (lambda x: print(f"  {x}"))

        # 1. Features
        df = self.factory.compute_features(progress_callback=cb)

        # 2. Rules
        df = self.rule_engine.compute_rule_scores(df, progress_callback=cb)

        # 3. ML anomaly
        df = self.ml_detector.train_and_score(df, progress_callback=cb)

        # 4. NLP risk from communications
        cb("Analyzing behavioral patterns...")
        df['behavioral_score'] = df.get('nlp_risk_score', 0.0)

        # 5. Audio score (Level 3 only)
        df['audio_score'] = 0.0

        # === FRAUD SCORING ===
        cb("Computing fraud scores...")

        # Transaction-level signals
        is_new_recipient = (df['recipient_rank'] == 0).astype(float) if 'recipient_rank' in df.columns else 0.0
        has_empty_desc = (df['description'].isna() | (df['description'].str.strip() == '')).astype(float)
        is_withdrawal = (df['recipient_iban'].isna() | (df['recipient_iban'] == '')).astype(float)

        # Recipient is one-off (appears only once for this sender)
        sender_recip_counts = df.groupby(['sender_iban', 'recipient_iban']).transform('size')
        is_oneoff_recipient = (sender_recip_counts == 1).astype(float)

        # Description risk keywords
        desc_lower = df['description'].fillna('').str.lower()
        is_salary = desc_lower.str.contains('salary|gehalt|salaire|stipend', na=False)
        is_rent = desc_lower.str.contains('rent payment|miete|loyer|affitto', na=False)
        is_known_legit = (is_salary | is_rent).astype(float)

        # User is phishing target
        is_phishing_target = (df['behavioral_score'] >= 0.3).astype(float)

        # === COMBINED SCORE ===
        df['final_score'] = 0.0

        # Base: rule + anomaly scores
        df['final_score'] += df['rule_score'] * 0.2
        df['final_score'] += df['anomaly_score'] * 0.1

        # Core fraud signal: empty desc + new/one-off recipient from phishing target
        df['final_score'] += has_empty_desc * is_new_recipient * is_phishing_target * 0.7
        df['final_score'] += has_empty_desc * is_oneoff_recipient * is_phishing_target * 0.3

        # Empty desc alone from phishing target (even recurring)
        df['final_score'] += has_empty_desc * is_phishing_target * 0.15

        # Withdrawal from phishing target
        df['final_score'] += is_withdrawal * is_phishing_target * 0.2

        # New recipient + phishing target (even with desc)
        df['final_score'] += is_new_recipient * is_phishing_target * 0.15

        # Impossible travel boost
        if 'speed_kmh' in df.columns:
            df.loc[df['speed_kmh'] > 800, 'final_score'] += 0.5
            df.loc[(df['speed_kmh'] > 200) & (df['speed_kmh'] <= 800), 'final_score'] += 0.2

        # Known legit suppression
        df.loc[is_known_legit > 0, 'final_score'] *= 0.2

        # Non-phishing target: only flag if strong rule signals
        df.loc[(is_phishing_target == 0) & (df['rule_score'] < 0.4), 'final_score'] *= 0.1

        # Threshold
        frauds = df[df['final_score'] >= threshold]
        cb(f"Detected {len(frauds)} suspicious transactions (threshold={threshold})")

        return frauds['transaction_id'].tolist(), df

    def optimize_threshold(self, progress_callback=None):
        results = {}
        _, df = self.run_pipeline(threshold=0.01, progress_callback=progress_callback)
        for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
            fraud_ids = df[df['final_score'] >= t]['transaction_id'].tolist()
            results[t] = fraud_ids
            print(f"    threshold={t}: {len(fraud_ids)} frauds")
        return results
