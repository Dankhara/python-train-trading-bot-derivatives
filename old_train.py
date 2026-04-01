# train.py
# Run this once with your 15 weeks of data.
#
# Expected data files in data/ folder:
#
# snapshots.json:
#   [
#     {
#       "timestamp":   "2025-08-06 09:24:00",
#       "expiry_date": "2025-08-12",
#       "ce": [{"strike":20850,"ltp":2167.85,"vol":0,"dchange":-2839,
#               "tbuy":1560,"tsell":1560,"oi":0,"poi":0}, ...],
#       "pe": [{"strike":20850,"ltp":...}, ...]
#     }, ...
#   ]
#
# spot.json:
#   [{"open":26261.25,"high":26261.25,"low":26210.85,
#     "close":26236,"created_at":"2025-11-27 09:15:00"}, ...]
#
# participant.json:
#   [{"date":"2025-08-06","data":{...your participant dict...}}, ...]

import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from data_loader import parse_chain_snapshot, parse_spot_candles, parse_participant
from features import build_feature_vector, FEATURE_NAMES
from labeler import label_all_snapshots
from model import Ensemble


def load_snapshots(path="data/snapshots.json"):
    with open(path) as f:
        raw = json.load(f)

    all_ts, chain_by_ts, expiry_by_ts = [], {}, {}

    for snap in raw:
        ts     = pd.to_datetime(snap["created_at"])
        expiry = pd.to_datetime(snap["ex_date"])
        chain  = parse_chain_snapshot(snap["ce"], snap["pe"],
                                       snap["created_at"], snap["ex_date"])
        all_ts.append(ts)
        chain_by_ts[ts]  = chain
        expiry_by_ts[ts] = expiry

    all_ts.sort()
    print(f"Loaded {len(all_ts)} snapshots spanning "
          f"{all_ts[0].date()} → {all_ts[-1].date()}")
    return all_ts, chain_by_ts, expiry_by_ts


def load_participant(path="data/participant.json"):
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for item in raw:
        rec = parse_participant(item["data"], item["date"])
        out[rec["date"]] = rec
    print(f"Loaded participant data for {len(out)} days")
    return out


def build_all_features(all_ts, chain_by_ts, expiry_by_ts,
                       spot_df, participant):
    records = []
    prev_chain = None

    print(f"Building features for {len(all_ts)} snapshots...")
    for i, ts in enumerate(all_ts):
        chain  = chain_by_ts[ts]
        expiry = expiry_by_ts[ts]
        dow    = ts.weekday()

        try:
            vec = build_feature_vector(
                chain       = chain,
                prev_chain  = prev_chain,
                spot_df     = spot_df,
                timestamp   = ts,
                expiry_date = expiry,
                participant = participant,
                day_of_week = dow,
            )
            row = {name: float(vec[j]) for j, name in enumerate(FEATURE_NAMES)}
            row["timestamp"] = ts
            records.append(row)
        except Exception as e:
            print(f"  Skipped {ts}: {e}")

        prev_chain = chain
        if i % 300 == 0:
            print(f"  {i}/{len(all_ts)}")

    return pd.DataFrame(records)


def walk_forward_validate(feat_df, label_df, n_test_weeks=3):
    """
    Train on first N-3 weeks, test on last 3 weeks.
    This is the honest accuracy estimate.
    """
    merged = feat_df.merge(label_df[["timestamp","direction","sl_pct","target_pct",
                                      "actual_pnl"]], on="timestamp", how="inner")
    merged = merged.sort_values("timestamp")

    # Split by week
    merged["week"] = merged["timestamp"].dt.isocalendar().week
    weeks = sorted(merged["week"].unique())
    split_week = weeks[-n_test_weeks]

    train = merged[merged["week"] < split_week]
    test  = merged[merged["week"] >= split_week]

    print(f"\nWalk-forward validation:")
    print(f"  Train: {len(train)} bars  |  Test: {len(test)} bars")

    feat_cols = [c for c in FEATURE_NAMES if c in train.columns]
    X_train = train[feat_cols].values.astype(np.float32)
    y_train = train["direction"].values.astype(int)
    X_test  = test[feat_cols].values.astype(np.float32)
    y_test  = test["direction"].values.astype(int)

    import xgboost as xgb
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=5,
                             learning_rate=0.04, subsample=0.8,
                             use_label_encoder=False, eval_metric="mlogloss")
    clf.fit(X_train, y_train + 1, verbose=False)

    preds    = clf.predict(X_test) - 1
    non_zero = y_test != 0
    if non_zero.sum() > 0:
        acc = (preds[non_zero] == y_test[non_zero]).mean()
        print(f"  Directional accuracy on test set: {acc*100:.1f}%")

    # Simulate PnL on test signals
    test_copy = test.copy()
    test_copy["pred"] = preds
    traded = test_copy[(test_copy["pred"] != 0) & (test_copy["pred"] == test_copy["direction"])]
    print(f"  Correct signals in test: {len(traded)}")
    if len(traded) > 0:
        print(f"  Avg PnL on correct signals: {traded['actual_pnl'].mean():.1f}%")
        print(f"  Total test bars: {len(test_copy[test_copy['pred']!=0])} signals fired")
    return acc if non_zero.sum() > 0 else 0


def main():
    print("="*55)
    print("Nifty OI Trader — Training")
    print("="*55)

    # ── Load data ───────────────────────────────────────────────
    all_ts, chain_by_ts, expiry_by_ts = load_snapshots()

    print("Loading spot candles...")
    with open("data/spot.json") as f:
        spot_df = parse_spot_candles(json.load(f))
    print(f"  {len(spot_df)} 1-min candles")

    participant = load_participant()

    # ── Build features ──────────────────────────────────────────
    feat_df = build_all_features(all_ts, chain_by_ts, expiry_by_ts,
                                  spot_df, participant)
    feat_df.to_csv("data/features.csv", index=False)
    print(f"\nSaved features.csv ({len(feat_df)} rows, {len(feat_df.columns)} cols)")

    # ── Label with real option PnL ──────────────────────────────
    label_df = label_all_snapshots(all_ts, chain_by_ts, spot_df, expiry_by_ts)
    label_df.to_csv("data/labels.csv", index=False)
    print(f"Saved labels.csv")

    # ── Walk-forward validation (honest accuracy) ───────────────
    acc = walk_forward_validate(feat_df, label_df)
    if acc < 0.50:
        print("\n⚠  Accuracy below 50% on unseen data.")
        print("  DO NOT go live yet. Review features or get more data.")
    elif acc < 0.55:
        print("\n⚠  Accuracy borderline. Paper trade 2+ weeks first.")
    else:
        print(f"\n✅  Walk-forward accuracy: {acc*100:.1f}%. Looks promising.")
        print("   Still paper trade for 2 weeks before real capital.")

    # ── Train full model on all data ────────────────────────────
    print("\nTraining final model on full dataset...")
    merged = feat_df.merge(label_df[["timestamp","direction","sl_pct","target_pct"]],
                            on="timestamp", how="inner")
    ensemble = Ensemble()
    ensemble.train(merged)
    print("\nDone. Models saved to models/")
    print("Next: python live.py  +  python dashboard.py")


if __name__ == "__main__":
    main()