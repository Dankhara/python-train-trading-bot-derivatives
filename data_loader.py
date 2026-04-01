# data_loader.py
# Parses YOUR exact data format into clean DataFrames.
#
# Your formats:
#   option chain : [{"strike":20850,"ltp":2167.85,"vol":0,"dchange":-2839,
#                    "tbuy":1560,"tsell":1560,"oi":0,"poi":0}, ...]
#   spot 1-min   : [{"open":26261.25,"high":26261.25,"low":26210.85,
#                    "close":26236,"created_at":"2025-11-27 09:15:00"}, ...]
#   participant  : {"index_futures":{...},"index_options":{...}, ...}
#   timestamps   : list of datetime strings, one per 3-min snapshot

import json
import pandas as pd
import numpy as np
from datetime import datetime, date
from pathlib import Path


# ── Option chain snapshot parser ────────────────────────────────
def parse_chain_snapshot(ce_array: list, pe_array: list,
                          timestamp: str, expiry_date: str) -> pd.DataFrame:
    """
    Convert your CE + PE arrays into a single chain DataFrame.
    One row per strike with both CE and PE data merged.
    """
    ce_df = pd.DataFrame(ce_array).rename(columns={
        "ltp":     "ce_ltp",
        "vol":     "ce_vol",
        "dchange": "ce_dchange",
        "tbuy":    "ce_tbuy",
        "tsell":   "ce_tsell",
        "oi":      "ce_oi",
        "poi":     "ce_poi",        # previous OI
    })
    pe_df = pd.DataFrame(pe_array).rename(columns={
        "ltp":     "pe_ltp",
        "vol":     "pe_vol",
        "dchange": "pe_dchange",
        "tbuy":    "pe_tbuy",
        "tsell":   "pe_tsell",
        "oi":      "pe_oi",
        "poi":     "pe_poi",
    })
    chain = ce_df.merge(pe_df, on="strike", how="outer").fillna(0)
    chain["timestamp"]   = pd.to_datetime(timestamp)
    chain["expiry_date"] = pd.to_datetime(expiry_date)
    chain = chain.sort_values("strike").reset_index(drop=True)
    return chain


# ── Spot 1-min parser ────────────────────────────────────────────
def parse_spot_candles(spot_array: list) -> pd.DataFrame:
    df = pd.DataFrame(spot_array)
    df["created_at"] = pd.to_datetime(df["created_at"])
    df = df.rename(columns={"created_at": "timestamp"})
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df[["timestamp", "open", "high", "low", "close"]]


# ── Participant data parser ──────────────────────────────────────
def parse_participant(data: dict, trade_date: str) -> dict:
    """
    Flatten the nested participant JSON into a single feature dict.
    Computes net buy-sell pressure for index options (most relevant).
    """
    def safe(d, key, sub="buy_crore"):
        try:
            return float(d.get(key, {}).get(sub, 0) or 0)
        except Exception:
            return 0.0

    idx_opt_buy  = safe(data, "index_options", "buy_crore")
    idx_opt_sell = safe(data, "index_options", "sell_crore")
    idx_fut_buy  = safe(data, "index_futures", "buy_crore")
    idx_fut_sell = safe(data, "index_futures", "sell_crore")
    stk_fut_oi   = safe(data, "stock_futures", "day_end_crore")
    idx_opt_oi   = safe(data, "index_options", "day_end_crore")

    return {
        "date":               pd.to_datetime(trade_date).date(),
        "idx_opt_net":        round(idx_opt_buy  - idx_opt_sell,  2),
        "idx_fut_net":        round(idx_fut_buy  - idx_fut_sell,  2),
        "idx_opt_oi_crore":   round(idx_opt_oi,  2),
        "stk_fut_oi_crore":   round(stk_fut_oi,  2),
        # Ratio: how aggressively options are being bought vs written
        "opt_buy_sell_ratio": round(idx_opt_buy / (idx_opt_sell + 1), 4),
        "fut_buy_sell_ratio": round(idx_fut_buy / (idx_fut_sell + 1), 4),
    }


# ── Load full historical dataset from your DB/files ─────────────
def load_historical_dataset(data_dir: str = "data") -> dict:
    """
    Expects the following files in data_dir:
      snapshots.json   — list of {timestamp, expiry_date, ce, pe}
      spot.json        — list of spot 1-min candles
      participant.json — list of {date, data: {...participant dict...}}

    Returns dict with keys: chains, spot, participant
    """
    p = Path(data_dir)

    print("Loading snapshots...")
    with open(p / "snapshots.json") as f:
        raw_snaps = json.load(f)

    chains = []
    for snap in raw_snaps:
        df = parse_chain_snapshot(
            ce_array    = snap["ce"],
            pe_array    = snap["pe"],
            timestamp   = snap["timestamp"],
            expiry_date = snap["expiry_date"],
        )
        chains.append(df)
    all_chains = pd.concat(chains, ignore_index=True)
    print(f"  {len(raw_snaps)} snapshots, {len(all_chains)} total strike rows")

    print("Loading spot candles...")
    with open(p / "spot.json") as f:
        spot_raw = json.load(f)
    spot_df = parse_spot_candles(spot_raw)
    print(f"  {len(spot_df)} 1-min candles")

    print("Loading participant data...")
    with open(p / "participant.json") as f:
        part_raw = json.load(f)
    participant = {}
    for item in part_raw:
        rec = parse_participant(item["data"], item["date"])
        participant[rec["date"]] = rec
    print(f"  {len(participant)} days of participant data")

    return {"chains": all_chains, "spot": spot_df, "participant": participant}


# ── Utility: get spot price closest to a timestamp ──────────────
def spot_at(spot_df: pd.DataFrame, ts: pd.Timestamp) -> float:
    idx = spot_df["timestamp"].searchsorted(ts, side="right") - 1
    idx = max(0, min(idx, len(spot_df) - 1))
    return float(spot_df.iloc[idx]["close"])


def spot_candles_before(spot_df: pd.DataFrame, ts: pd.Timestamp,
                        n: int = 45) -> pd.DataFrame:
    """Return last n 1-min candles before timestamp."""
    mask = spot_df["timestamp"] <= ts
    return spot_df[mask].tail(n).reset_index(drop=True)


# ── Option price approximation using Black-Scholes ───────────────
# We compute IV-implied theta so the model understands time decay
def bs_theta_approx(spot: float, strike: float, tte_days: float,
                    iv: float, opt_type: str = "CE") -> float:
    """
    Approximate 1-day theta for an option using simplified BS.
    Returns theta as % of premium per day (negative = decay).
    """
    if tte_days <= 0 or iv <= 0:
        return -99.0
    try:
        import math
        S, K, T, sigma = spot, strike, tte_days / 365, iv / 100
        d1 = (math.log(S / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
        # Simplified: theta ≈ -S*sigma*N'(d1) / (2*sqrt(T)*365)
        nd1 = math.exp(-0.5 * d1**2) / math.sqrt(2 * math.pi)
        theta_pts = -(S * sigma * nd1) / (2 * math.sqrt(T) * 365)
        # As % of ATM premium approximation
        atm_premium = S * sigma * math.sqrt(T / (2 * math.pi))
        return round(theta_pts / (atm_premium + 1) * 100, 3)
    except Exception:
        return 0.0


def estimate_iv(ltp: float, spot: float, strike: float,
                tte_days: float, opt_type: str = "CE") -> float:
    """
    Estimate IV from LTP using simple Newton-Raphson on BS price.
    Returns IV as percentage (e.g. 15.0 = 15%).
    Falls back to a rough approximation if it doesn't converge.
    """
    if ltp <= 0 or tte_days <= 0:
        return 0.0
    try:
        import math
        S, K = spot, strike
        T = max(tte_days / 365, 1/365)
        intrinsic = max(S - K, 0) if opt_type == "CE" else max(K - S, 0)
        time_val  = max(ltp - intrinsic, 0.01)
        # Rough starting guess: IV ≈ (2π/T)^0.5 * time_val/S
        iv = math.sqrt(2 * math.pi / T) * time_val / S
        iv = max(0.01, min(iv, 5.0))  # clamp 1% to 500%

        def bs_price(sigma):
            d1 = (math.log(S/K) + 0.5*sigma**2*T) / (sigma*math.sqrt(T))
            d2 = d1 - sigma*math.sqrt(T)
            from scipy.stats import norm
            if opt_type == "CE":
                return S*norm.cdf(d1) - K*norm.cdf(d2)
            else:
                return K*norm.cdf(-d2) - S*norm.cdf(-d1)

        try:
            from scipy.stats import norm
            for _ in range(20):
                price = bs_price(iv)
                d1    = (math.log(S/K) + 0.5*iv**2*T) / (iv*math.sqrt(T))
                vega  = S * norm.pdf(d1) * math.sqrt(T)
                diff  = price - ltp
                if abs(diff) < 0.01:
                    break
                iv -= diff / (vega + 1e-8)
                iv  = max(0.005, min(iv, 5.0))
            return round(iv * 100, 2)
        except ImportError:
            return round(iv * 100, 2)
    except Exception:
        return 0.0
