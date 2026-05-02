import pandas as pd


class RuleEngine:
    def __init__(self, locations_data):
        self.locations_data = locations_data

    def compute_rule_scores(self, df: pd.DataFrame, progress_callback=None):
        if progress_callback:
            progress_callback("Running rule engine...")
        df['rule_score'] = 0.0

        # Impossible travel
        if 'speed_kmh' in df.columns:
            df.loc[df['speed_kmh'] > 800, 'rule_score'] += 0.8
            df.loc[(df['speed_kmh'] > 200) & (df['speed_kmh'] <= 800), 'rule_score'] += 0.4

        # New recipient
        df['recipient_rank'] = df.groupby(['sender_id', 'recipient_id']).cumcount()
        df.loc[df['recipient_rank'] == 0, 'rule_score'] += 0.2

        # Transaction burst
        if 'tx_count_1h' in df.columns:
            df.loc[df['tx_count_1h'] > 5, 'rule_score'] += 0.3

        # Financial outlier
        if 'amount_zscore' in df.columns:
            df.loc[df['amount_zscore'] > 2.5, 'rule_score'] += 0.4

        return df
