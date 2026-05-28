import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict
from collections import defaultdict


class FeatureEngineer:
    def __init__(self):
        self.user_txn_history = defaultdict(list)
        self.merchant_scores = defaultdict(lambda: 0.5)
        self.user_amounts = defaultdict(list)
        self.user_channels = defaultdict(list)
        self.velocity_window = timedelta(hours=1)

    def compute_velocity_1h(self, user_id: str, timestamp: datetime) -> int:
        cutoff = timestamp - self.velocity_window
        self.user_txn_history[user_id] = [
            t for t in self.user_txn_history[user_id] if t > cutoff
        ]
        return len(self.user_txn_history[user_id])

    def compute_merchant_risk(self, merchant: str, default: float = 0.5) -> float:
        return self.merchant_scores.get(merchant, default)

    def compute_geo_anomaly(self, lat: float, lng: float,
                            user_geo_history: List[tuple]) -> float:
        if not user_geo_history:
            return 0.0
        avg_lat = np.mean([g[0] for g in user_geo_history])
        avg_lng = np.mean([g[1] for g in user_geo_history])
        dist = np.sqrt((lat - avg_lat)**2 + (lng - avg_lng)**2)
        return min(1.0, dist / 50.0)

    def compute_time_since_last_txn(self, user_id: str,
                                    current_time: datetime) -> float:
        history = self.user_txn_history[user_id]
        if len(history) < 2:
            return 1.0
        last_txn = history[-2]
        seconds_since = (current_time - last_txn).total_seconds()
        return min(1.0, seconds_since / 86400.0)

    def compute_amount_vs_avg_30d(self, user_id: str,
                                   amount: float) -> float:
        history = self.user_amounts[user_id]
        if len(history) < 5:
            return 0.0
        avg_amount = np.mean(history)
        if avg_amount == 0:
            return 0.0
        return min(1.0, abs(amount - avg_amount) / avg_amount)

    def compute_channel_frequency(self, user_id: str,
                                   channel: str) -> float:
        history = self.user_channels[user_id]
        if not history:
            return 0.0
        channel_count = sum(1 for c in history if c == channel)
        return channel_count / len(history)

    def device_fingerprint_match(self, device_id: str,
                                 known_devices: set) -> float:
        return 0.0 if device_id in known_devices else 0.8

    def extract_features(self, txn: Dict) -> np.ndarray:
        timestamp = datetime.fromisoformat(txn["timestamp"])
        user_id = txn["user_id"]

        velocity = self.compute_velocity_1h(user_id, timestamp)
        merchant_risk = self.compute_merchant_risk(txn["merchant"])
        geo_anomaly = self.compute_geo_anomaly(txn["latitude"],
                                                txn["longitude"], [])
        time_since = self.compute_time_since_last_txn(user_id, timestamp)
        amount_ratio = self.compute_amount_vs_avg_30d(user_id, txn["amount"])
        channel_freq = self.compute_channel_frequency(user_id, txn["channel"])
        device_score = self.device_fingerprint_match(txn["device_id"], set())

        hour = timestamp.hour
        amount_high = 1.0 if txn["amount"] > 500 else 0.0
        cross_border = 1.0 if txn["region"] in ["APAC", "LATAM", "ME-AF"] else 0.0

        self.user_txn_history[user_id].append(timestamp)
        self.user_amounts[user_id].append(txn["amount"])
        self.user_channels[user_id].append(txn["channel"])

        return np.array([
            txn["amount"], velocity, merchant_risk,
            geo_anomaly, device_score,
            time_since, amount_ratio, channel_freq,
            hour, timestamp.weekday(), amount_high, cross_border
        ], dtype=np.float32)

    def paysim_extract_features(self, txn: Dict) -> np.ndarray:
        user_id = txn["nameOrig"]
        step = int(txn["step"])
        merchant = txn["nameDest"]
        channel = txn["type"]
        amount = float(txn["amount"])

        merchant_risk = self.compute_merchant_risk(merchant)

        history = self.user_txn_history[user_id]
        velocity = sum(1 for s in history if step - s <= 1)
        time_since = 1.0 if len(history) < 1 else min(1.0, (step - history[-1]) / 24.0)

        amt_hist = self.user_amounts[user_id]
        amount_ratio = 0.0
        if len(amt_hist) >= 5:
            avg_amt = np.mean(amt_hist)
            if avg_amt > 0:
                amount_ratio = min(1.0, abs(amount - avg_amt) / avg_amt)

        ch_hist = self.user_channels[user_id]
        channel_freq = 0.0
        if len(ch_hist) > 0:
            channel_freq = sum(1 for c in ch_hist if c == channel) / len(ch_hist)

        self.user_txn_history[user_id].append(step)
        self.user_amounts[user_id].append(amount)
        self.user_channels[user_id].append(channel)

        return np.array([
            amount, velocity, merchant_risk,
            0.0, 0.0,
            time_since, amount_ratio, channel_freq,
            step % 24, (step // 24) % 7,
            1.0 if amount > 500 else 0.0,
            0.0
        ], dtype=np.float32)

    def batch_transform(self, transactions: List[Dict]) -> pd.DataFrame:
        features = [self.extract_features(t) for t in transactions]
        cols = [
            "transaction_amount", "velocity_1h", "merchant_risk_score",
            "geo_anomaly_score", "device_fingerprint_match",
            "time_since_last_txn", "amount_vs_avg_30d", "channel_frequency_score",
            "hour_of_day", "day_of_week", "is_high_amount", "is_cross_border"
        ]
        return pd.DataFrame(features, columns=cols)

    def get_user_stats(self, user_id: str) -> dict:
        txn_count = len(self.user_txn_history[user_id])
        amounts = self.user_amounts[user_id]
        channels = self.user_channels[user_id]
        channels_used = {}
        if channels:
            unique, counts = np.unique(channels, return_counts=True)
            channels_used = {str(k): int(v) for k, v in zip(unique, counts)}
        return {
            "userId": user_id,
            "totalTxns": txn_count,
            "velocity": int(sum(1 for s in self.user_txn_history[user_id]
                           if txn_count > 0
                           and int(s) >= int(self.user_txn_history[user_id][-1]) - 1)),
            "avgAmount": float(round(float(np.mean(amounts)), 2)) if amounts else 0,
            "totalAmount": float(round(float(np.sum(amounts)), 2)) if amounts else 0,
            "channelsUsed": channels_used,
            "lastStep": int(self.user_txn_history[user_id][-1]) if txn_count > 0 else None,
        }

    def paysim_batch_transform(self, transactions: List[Dict]) -> pd.DataFrame:
        features = [self.paysim_extract_features(t) for t in transactions]
        cols = [
            "transaction_amount", "velocity_1h", "merchant_risk_score",
            "geo_anomaly_score", "device_fingerprint_match",
            "time_since_last_txn", "amount_vs_avg_30d", "channel_frequency_score",
            "hour_of_day", "day_of_week", "is_high_amount", "is_cross_border"
        ]
        return pd.DataFrame(features, columns=cols)
