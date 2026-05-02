import pandas as pd
import json
from pathlib import Path
from geopy.distance import geodesic
import numpy as np


class FeatureFactory:
    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self.users = self._load_json("users.json")
        self.locations = self._load_json("locations.json")
        self.transactions = pd.read_csv(self.dataset_dir / "transactions.csv")

        self.transactions['timestamp'] = pd.to_datetime(self.transactions['timestamp'])
        self.transactions = self.transactions.sort_values(['sender_id', 'timestamp'])

        self.user_risk_map = self._build_nlp_risk_map()
        self.biotag_map = self._build_biotag_map()

    def _load_json(self, filename: str):
        path = self.dataset_dir / filename
        if path.exists():
            with open(path, 'r') as f:
                return json.load(f)
        return {}

    def _build_biotag_map(self):
        mapping = {}
        if isinstance(self.locations, list):
            for entry in self.locations:
                bt = entry.get('biotag')
                if bt:
                    mapping[bt] = entry.get('city', 'Unknown')
        elif isinstance(self.locations, dict):
            for biotag, data in self.locations.items():
                mapping[biotag] = data.get('name', 'Unknown')
        return mapping

    def _build_nlp_risk_map(self):
        risk_map = {}
        risk_keywords = [
            "urgent", "bank", "verify", "password", "locked", "transfer",
            "leaked video", "mms", "release important content", "private photos",
            "social media", "embarrassing", "48 hr", "24 hr", "time limit",
            "do some task", "otherwise", "send money", "bitcoin", "crypto",
            "account suspended", "fraud", "unauthorized"
        ]

        sms_data = self._load_json("sms.json")
        mails_data = self._load_json("mails.json")

        name_to_iban = {}
        for u in self.users:
            name_to_iban[u.get('first_name', '').lower()] = u.get('iban')

        def scan_messages(messages, text_key):
            for msg in messages:
                content = msg.get(text_key, "").lower()
                matches = sum(1 for kw in risk_keywords if kw in content)
                if matches > 0:
                    for name, iban in name_to_iban.items():
                        if name in content:
                            weight = 0.5 if any(x in content for x in [
                                "leaked", "mms", "content", "48 hr", "24 hr", "urgent", "suspended"
                            ]) else 0.2
                            risk_map[iban] = risk_map.get(iban, 0.0) + (matches * weight)

        scan_messages(sms_data, "sms")
        scan_messages(mails_data, "mail")

        for iban in risk_map:
            risk_map[iban] = min(risk_map[iban], 1.0)

        return risk_map

    def compute_features(self, progress_callback=None):
        if progress_callback:
            progress_callback("Computing features...")
        df = self.transactions.copy()

        # Amount z-score per sender
        sender_avg = df.groupby('sender_id')['amount'].transform('mean')
        sender_std = df.groupby('sender_id')['amount'].transform('std').fillna(0)
        df['amount_zscore'] = (df['amount'] - sender_avg) / (sender_std + 1e-9)

        # Transaction frequency (1h rolling)
        df = df.set_index('timestamp')
        df['tx_count_1h'] = df.groupby('sender_id')['amount'].rolling('1h').count().values
        df = df.reset_index()

        # Impossible travel
        if progress_callback:
            progress_callback("Calculating impossible travel...")

        if isinstance(self.locations, list):
            loc_df = pd.DataFrame(self.locations)
            loc_df['timestamp'] = pd.to_datetime(loc_df['timestamp'])
            loc_df = loc_df.sort_values(['biotag', 'timestamp'])
        else:
            loc_df = pd.DataFrame()

        if not loc_df.empty:
            df = df.sort_values('timestamp')
            loc_df = loc_df.sort_values('timestamp')

            df = pd.merge_asof(
                df, loc_df[['biotag', 'timestamp', 'lat', 'lng']],
                left_on='timestamp', right_on='timestamp',
                left_by='sender_id', right_by='biotag',
                direction='backward'
            )

            df = df.sort_values(['sender_id', 'timestamp'])
            df['prev_lat'] = df.groupby('sender_id')['lat'].shift(1)
            df['prev_lng'] = df.groupby('sender_id')['lng'].shift(1)
            df['prev_time'] = df.groupby('sender_id')['timestamp'].shift(1)

            def get_speed(row):
                if pd.isna(row.get('prev_lat')) or pd.isna(row.get('lat')):
                    return 0.0
                try:
                    dist = geodesic(
                        (row['prev_lat'], row['prev_lng']),
                        (row['lat'], row['lng'])
                    ).km
                    hours = (row['timestamp'] - row['prev_time']).total_seconds() / 3600
                    return dist / hours if hours > 0 else 0.0
                except:
                    return 0.0

            df['speed_kmh'] = df.apply(get_speed, axis=1)
        else:
            df['speed_kmh'] = 0.0

        # NLP risk from SMS/mails
        if progress_callback:
            progress_callback("Mapping NLP risk scores...")
        df['nlp_risk_score'] = df['sender_iban'].map(self.user_risk_map).fillna(0.0)

        return df
