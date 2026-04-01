# train.py  (v2 — fixed split, poi-based features, snapshot-driven)

import json
import pandas as pd
import numpy as np
from pathlib import Path

from data_loader import parse_chain_snapshot, parse_spot_candles, parse_participant
from features import build_feature_vector, FEATURE_NAMES, oi_structure
from labeler import label_all_snapshots
from model import Ensemble
from config import MIN_CONFIDENCE


# ── Loaders ──────────────────────────────────────────────────────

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
    print(f"Snapshots : {len(all_ts)}  ({all_ts[0].date()} to {all_ts[-1].date()})")
    return all_ts, chain_by_ts, expiry_by_ts


def load_spot(path="data/spot.json"):
    if not Path(path).exists():
        print("spot.json not found — spot features will be zero")
        return None
    with open(path) as f:
        raw = json.load(f)
    df = parse_spot_candles(raw)
    # Only keep candles within snapshot date range (set after snapshots loaded)
    print(f"Spot      : {len(df)} 1-min candles")
    return df


def load_participant(path="data/participant.json"):
    if not Path(path).exists():
        print("participant.json not found — participant features will be zero")
        return {}
    with open(path) as f:
        raw = json.load(f)
    out = {}
    for item in raw:
        rec = parse_participant(item["data"], item["date"])
        out[rec["date"]] = rec
    print(f"Participant: {len(out)} days  "
          f"({min(out)} to {max(out)})")
    return out


# ── Feature builder ───────────────────────────────────────────────

def build_opening_lookup(all_ts, chain_by_ts, spot_df):
    """
    For each trading date, find the first 3 snapshots of that day.
    Returns: {date: {"chains": [...], "spot": float}}
    The first 3 snapshots = 9:15, 9:18, 9:21 captures overnight positioning.
    """
    from collections import defaultdict
    by_date = defaultdict(list)
    for ts in sorted(all_ts):
        by_date[ts.date()].append(ts)

    opening = {}
    for d, timestamps in by_date.items():
        first3_ts = sorted(timestamps)[:3]
        chains    = [chain_by_ts[ts] for ts in first3_ts if ts in chain_by_ts]

        # Opening spot: earliest available candle that day
        open_spot = 0.0
        if spot_df is not None:
            day_candles = spot_df[spot_df["timestamp"].dt.date == d]
            if len(day_candles) > 0:
                open_spot = float(day_candles.iloc[0]["close"])
        if open_spot == 0.0 and chains:
            # Fallback: ATM from first chain
            c = chains[0].copy()
            c["diff"] = abs(c["ce_ltp"] - c["pe_ltp"])
            open_spot = float(c.loc[c["diff"].idxmin(), "strike"])

        opening[d] = {"chains": chains, "spot": open_spot}

    print(f"  Opening snapshots built for {len(opening)} trading days")
    return opening


def build_all_features(all_ts, chain_by_ts, expiry_by_ts,
                       spot_df, participant):
    records  = []
    opening  = build_opening_lookup(all_ts, chain_by_ts, spot_df)
    print(f"\nBuilding features for {len(all_ts)} snapshots...")

    for i, ts in enumerate(all_ts):
        chain  = chain_by_ts[ts]
        expiry = expiry_by_ts[ts]

        # Spot from 1-min candles or ATM approximation
        chain_sorted = chain.copy()
        chain_sorted["ce_pe_diff"] = abs(chain_sorted["ce_ltp"] - chain_sorted["pe_ltp"])
        atm_approx = float(chain_sorted.loc[chain_sorted["ce_pe_diff"].idxmin(), "strike"])

        if spot_df is not None:
            mask = spot_df["timestamp"] <= ts
            spot = float(spot_df[mask].iloc[-1]["close"]) if mask.any() else atm_approx
        else:
            spot = atm_approx

        # Opening context for this day
        day_open  = opening.get(ts.date(), {})
        open_chains = day_open.get("chains", [])
        open_spot   = day_open.get("spot", spot)

        try:
            vec = build_feature_vector(
                chain          = chain,
                spot_df        = spot_df,
                timestamp      = ts,
                expiry         = expiry,
                participant    = participant,
                spot           = spot,
                opening_chains = open_chains,
                opening_spot   = open_spot,
            )
            row = {name: float(vec[j]) for j, name in enumerate(FEATURE_NAMES)}
            row["timestamp"] = ts
            row["spot"]      = spot
            records.append(row)
        except Exception as e:
            print(f"  Skipped {ts}: {e}")

        if i % 500 == 0 and i > 0:
            print(f"  {i}/{len(all_ts)}")

    df = pd.DataFrame(records)
    print(f"  Built {len(df)} feature rows")
    return df


# ── Walk-forward validation ───────────────────────────────────────

def walk_forward_validate(feat_df, label_df, test_pct=0.25):
    """
    Split by date: train on first 75%, test on last 25%.
    Driven entirely by snapshot timestamps — no week-number issues.
    """
    import xgboost as xgb

    merged = feat_df.merge(
        label_df[["timestamp", "direction", "sl_pct", "target_pct", "actual_pnl",
                   "ce_entry", "pe_entry"]],
        on="timestamp", how="inner"
    ).sort_values("timestamp").reset_index(drop=True)

    split_idx  = int(len(merged) * (1 - test_pct))
    split_date = merged.iloc[split_idx]["timestamp"]
    train = merged.iloc[:split_idx]
    test  = merged.iloc[split_idx:]

    print(f"\n{'='*55}")
    print(f"Walk-forward validation  (75% train / 25% test)")
    print(f"  Train : {len(train)} bars  "
          f"({train['timestamp'].min().date()} to {train['timestamp'].max().date()})")
    print(f"  Test  : {len(test)}  bars  "
          f"({test['timestamp'].min().date()} to {test['timestamp'].max().date()})")
    print(f"{'='*55}")

    feat_cols = [c for c in FEATURE_NAMES if c in merged.columns]
    X_train = train[feat_cols].fillna(0).values.astype(np.float32)
    y_train = train["direction"].values.astype(int)
    X_test  = test[feat_cols].fillna(0).values.astype(np.float32)
    y_test  = test["direction"].values.astype(int)

    clf = xgb.XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.03,
        subsample=0.8, colsample_bytree=0.8, min_child_weight=5,
        gamma=1.0, reg_alpha=0.1,
        eval_metric="mlogloss",
    )
    clf.fit(X_train, y_train + 1,
            eval_set=[(X_test, y_test + 1)], verbose=False)

    # Calibrate probabilities — fixes overconfident XGBoost scores
    # Uses isotonic regression on training set to map raw probs to real probs
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.base import clone
    cal_clf = CalibratedClassifierCV(
        clone(clf), method="isotonic", cv="prefit"
    )
    cal_clf.fit(X_train, y_train + 1)

    probs = cal_clf.predict_proba(X_test)
    preds = np.argmax(probs, axis=1) - 1
    confs = probs.max(axis=1)

    # Also get raw (uncalibrated) preds for accuracy check
    raw_preds = clf.predict(X_test) - 1
    non_zero  = y_test != 0
    acc = (raw_preds[non_zero] == y_test[non_zero]).mean() if non_zero.sum() > 0 else 0
    cal_acc = (preds[non_zero] == y_test[non_zero]).mean() if non_zero.sum() > 0 else 0
    print(f"\nDirectional accuracy  raw: {acc*100:.1f}%  calibrated: {cal_acc*100:.1f}%")

    # Feature importance
    imp = pd.Series(clf.feature_importances_, index=feat_cols).sort_values(ascending=False)
    print("\nTop 10 features:")
    for fname, fval in imp.head(10).items():
        bar = "█" * int(fval * 200)
        print(f"  {fname:<22} {fval:.4f}  {bar}")

    # Simulate 1-trade-per-day with strict time rules:
    #   Entry only between TRADE_START_TIME (09:24) and LAST_ENTRY_TIME (13:45)
    #   Tuesday (expiry day): last entry by TUESDAY_EXIT_TIME - 30min
    #   No carry forward: all positions must close same day
    from config import TRADE_START_TIME, LAST_ENTRY_TIME, FORCE_EXIT_TIME, TUESDAY_EXIT_TIME

    trade_start_h, trade_start_m = map(int, TRADE_START_TIME.split(":"))
    last_entry_h,  last_entry_m  = map(int, LAST_ENTRY_TIME.split(":"))
    force_exit_h,  force_exit_m  = map(int, FORCE_EXIT_TIME.split(":"))
    tue_exit_h,    tue_exit_m    = map(int, TUESDAY_EXIT_TIME.split(":"))

    test = test.copy()
    test["pred"]       = preds
    test["confidence"] = confs
    test["date"]       = test["timestamp"].dt.date
    test["hour"]       = test["timestamp"].dt.hour
    test["minute"]     = test["timestamp"].dt.minute
    test["dow"]        = test["timestamp"].dt.weekday   # 0=Mon, 1=Tue

    def in_trading_window(row):
        h, m, dow = row["hour"], row["minute"], row["dow"]
        mins = h * 60 + m
        start  = trade_start_h * 60 + trade_start_m   # 09:24

        # On Tuesday (expiry day) last entry is 30 min before forced exit
        if dow == 1:
            cutoff = tue_exit_h * 60 + tue_exit_m - 30
        else:
            cutoff = last_entry_h * 60 + last_entry_m  # 13:45

        # Also never enter within 30 min of forced market close
        hard_cutoff = force_exit_h * 60 + force_exit_m - 30  # 14:40

        return start <= mins <= min(cutoff, hard_cutoff)

    test["in_window"] = test.apply(in_trading_window, axis=1)

    fired = test[
        (test["pred"] != 0) &
        (test["confidence"] >= MIN_CONFIDENCE) &
        test["in_window"]
    ]
    daily = (fired.sort_values("timestamp")
                  .groupby("date").first().reset_index())

    total = len(daily)
    if total == 0:
        print(f"\n  No signals fired between {TRADE_START_TIME}–{LAST_ENTRY_TIME} above {MIN_CONFIDENCE:.0%} confidence.")
        print(f"  Try lowering MIN_CONFIDENCE in config.py")
        return acc

    # Compute entry and exit prices from labels
    # entry price = ce_entry or pe_entry depending on pred direction
    # exit price derived from actual_pnl
    entry_prices, exit_prices = [], []
    pnls = []
    for _, r in daily.iterrows():
        entry = r["ce_entry"] if r["pred"] == 1 else r["pe_entry"]
        if r["pred"] == r["direction"]:
            pnl   = r["actual_pnl"]
            exit_p = round(entry * (1 + pnl / 100), 2)
        else:
            pnl   = -r["sl_pct"]
            exit_p = round(entry * (1 - r["sl_pct"] / 100), 2)
        entry_prices.append(round(entry, 2))
        exit_prices.append(exit_p)
        pnls.append(pnl)

    pnl_s  = pd.Series(pnls)
    wins   = pnl_s[pnl_s > 0]
    losses = pnl_s[pnl_s <= 0]
    max_dd = (pnl_s.cumsum().cummax() - pnl_s.cumsum()).max()

    print(f"\n{'─'*55}")
    print(f"Simulated trades on test set (1/day, entry {TRADE_START_TIME}–{LAST_ENTRY_TIME}, no carry forward)")
    print(f"{'─'*55}")
    print(f"  Days with signal  : {total}")
    print(f"  Win rate          : {len(wins)/total*100:.1f}%  ({len(wins)}W / {len(losses)}L)")
    print(f"  Total P&L         : {pnl_s.sum():+.1f}%  (% of premium)")
    print(f"  Avg win           : {wins.mean():+.1f}%" if len(wins)   else "  Avg win  : n/a")
    print(f"  Avg loss          : {losses.mean():+.1f}%" if len(losses) else "  Avg loss : n/a")
    print(f"  Best trade        : {pnl_s.max():+.1f}%")
    print(f"  Worst trade       : {pnl_s.min():+.1f}%")
    print(f"  Max drawdown      : -{max_dd:.1f}%")

    # Day-wise trade detail with entry/exit price
    daily["entry_price"]   = entry_prices
    daily["exit_price"]    = exit_prices
    daily["simulated_pnl"] = pnls
    daily["opt_type"]      = daily["pred"].map({1: "CE", -1: "PE", 0: "—"})
    daily["result"]        = ["WIN" if p > 0 else "LOSS" for p in pnls]

    print(f"\n{'─'*55}")
    print(f"Day-wise trades:")
    print(f"  {'Date':<12}{'Time':<8}{'Type':<6}{'Entry':>8}{'Exit':>8}{'SL%':>6}{'Tgt%':>7}{'P&L%':>8}  Result")
    print(f"  {'─'*75}")
    cumulative = 0
    for _, r in daily.iterrows():
        cumulative += r["simulated_pnl"]
        sign  = "✓" if r["result"] == "WIN" else "✗"
        print(
            f"  {str(r['date']):<12}"
            f"{str(r['timestamp'])[11:16]:<8}"
            f"{r['opt_type']:<6}"
            f"{r['entry_price']:>8.2f}"
            f"{r['exit_price']:>8.2f}"
            f"{-r['sl_pct']:>6.1f}%"
            f"{r['target_pct']:>6.1f}%"
            f"{r['simulated_pnl']:>+8.1f}%"
            f"  {sign} {r['result']} (cum: {cumulative:+.1f}%)"
        )

    # Weekly breakdown
    daily["week"] = pd.to_datetime(daily["date"]).dt.to_period("W")
    weekly        = daily.groupby("week")["simulated_pnl"].sum()
    print(f"\nWeek-by-week P&L:")
    for week, wpnl in weekly.items():
        mark = "OK" if wpnl >= 0 else "XX"
        bar  = "+" * int(min(abs(wpnl) / 5, 20))
        print(f"  [{mark}] {str(week):<22}  {wpnl:+6.1f}%  {bar}")

    # Confidence threshold scan
    print(f"\nConfidence threshold scan:")
    for thr in [0.55, 0.58, 0.62, 0.65, 0.70]:
        hi = daily[daily["confidence"] >= thr]
        if len(hi) == 0:
            print(f"  >= {thr:.0%}   no signals")
            continue
        hi_pnls = list(hi["simulated_pnl"])
        hi_wr   = sum(1 for p in hi_pnls if p > 0) / len(hi_pnls) * 100
        print(f"  >= {thr:.0%}   {len(hi):3d} trades  "
              f"win {hi_wr:.0f}%  total {sum(hi_pnls):+.1f}%")

    daily[["date","timestamp","opt_type","pred","direction","confidence",
           "entry_price","exit_price","sl_pct","target_pct",
           "actual_pnl","simulated_pnl","result"]]\
        .to_csv("data/backtest_results.csv", index=False)
    print(f"\n  Saved → data/backtest_results.csv")

    return acc


# ── Main ─────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("Nifty OI Trader — Training  (v2)")
    print("=" * 55 + "\n")

    # Load — snapshots drive everything
    all_ts, chain_by_ts, expiry_by_ts = load_snapshots()
    snap_start = all_ts[0].date()
    snap_end   = all_ts[-1].date()

    spot_df     = load_spot()
    participant = load_participant()

    # Filter participant to snapshot date range only
    if participant:
        participant = {d: v for d, v in participant.items()
                       if snap_start <= d <= snap_end}
        print(f"  Participant filtered to snapshot range: {len(participant)} days")

    # Filter spot to snapshot date range only
    if spot_df is not None:
        spot_df = spot_df[
            (spot_df["timestamp"].dt.date >= snap_start) &
            (spot_df["timestamp"].dt.date <= snap_end)
        ].reset_index(drop=True)
        print(f"  Spot filtered to snapshot range: {len(spot_df)} candles")

    # Build features
    feat_df = build_all_features(all_ts, chain_by_ts, expiry_by_ts,
                                  spot_df, participant)
    feat_df.to_csv("data/features.csv", index=False)
    print(f"Saved features.csv  ({len(feat_df)} rows, {len(feat_df.columns)} cols)")

    # Label with real option PnL
    label_df = label_all_snapshots(all_ts, chain_by_ts, spot_df, expiry_by_ts)
    label_df.to_csv("data/labels.csv", index=False)
    print(f"Saved labels.csv")

    # Walk-forward validation
    acc = walk_forward_validate(feat_df, label_df)

    if acc < 0.50:
        print("\n  Accuracy below 50%. DO NOT go live yet.")
        print("  Check data/backtest_results.csv for patterns.")
    elif acc < 0.55:
        print("\n  Borderline accuracy. Paper trade 2+ weeks first.")
    else:
        print(f"\n  Walk-forward accuracy: {acc*100:.1f}%. Promising.")
        print("  Paper trade 1-2 weeks before real capital.")

    # Train final model on ALL snapshot data
    print("\nTraining final model on full dataset...")
    merged = feat_df.merge(
        label_df[["timestamp", "direction", "sl_pct", "target_pct"]],
        on="timestamp", how="inner"
    )
    ensemble = Ensemble()
    ensemble.train(merged)
    print("\nDone. Models saved to models/")
    print("Next: python live.py  +  python dashboard.py")


if __name__ == "__main__":
    main()
