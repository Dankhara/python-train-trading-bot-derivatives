# features.py  (v2 — simplified, poi-based, snapshot-driven)
#
# Key changes from v1:
#  - OI change computed from poi field directly (no cross-snapshot join needed)
#  - Reduced to ~20 high-signal features (no noise drowning)
#  - Participant / spot used only where available, zero-filled otherwise
#  - No future data leakage: IV estimated only from current snapshot fields

import numpy as np
import pandas as pd
from config import STRIKE_STEP


# ── Core OI features from a single snapshot ─────────────────────
def oi_structure(chain: pd.DataFrame, spot: float) -> dict:
    df = chain.copy().sort_values("strike")
    total_ce = float(df["ce_oi"].sum())
    total_pe = float(df["pe_oi"].sum())
    pcr      = total_pe / (total_ce + 1)

    # Walls
    call_wall = float(df.loc[df["ce_oi"].idxmax(), "strike"])
    put_wall  = float(df.loc[df["pe_oi"].idxmax(), "strike"])

    # Max pain
    max_pain  = _max_pain(df)

    # ATM
    atm = round(spot / STRIKE_STEP) * STRIKE_STEP
    atm_row = df[df["strike"] == atm]

    atm_ce_ltp = float(atm_row["ce_ltp"].values[0]) if len(atm_row) > 0 else 0.0
    atm_pe_ltp = float(atm_row["pe_ltp"].values[0]) if len(atm_row) > 0 else 0.0
    straddle   = atm_ce_ltp + atm_pe_ltp

    # ── OI change using poi (built into your data) ───────────────
    # poi = previous snapshot OI — already stored per strike
    # This is more reliable than cross-snapshot joins
    if "ce_poi" in df.columns and "pe_poi" in df.columns:
        df["ce_oi_chg"] = df["ce_oi"] - df["ce_poi"]
        df["pe_oi_chg"] = df["pe_oi"] - df["pe_poi"]
    else:
        df["ce_oi_chg"] = 0.0
        df["pe_oi_chg"] = 0.0

    total_ce_chg = float(df["ce_oi_chg"].sum())
    total_pe_chg = float(df["pe_oi_chg"].sum())

    # OI change at ATM specifically (most sensitive signal)
    atm_ce_oi_chg = float(atm_row["ce_oi"].values[0] - atm_row["ce_poi"].values[0]) \
                    if len(atm_row) > 0 and "ce_poi" in atm_row.columns else 0.0
    atm_pe_oi_chg = float(atm_row["pe_oi"].values[0] - atm_row["pe_poi"].values[0]) \
                    if len(atm_row) > 0 and "pe_poi" in atm_row.columns else 0.0

    # Unwind at walls: OI dropping at call/put wall = wall breaking
    call_wall_row = df[df["strike"] == call_wall]
    put_wall_row  = df[df["strike"] == put_wall]
    call_wall_chg = float(call_wall_row["ce_oi_chg"].values[0]) if len(call_wall_row) > 0 else 0.0
    put_wall_chg  = float(put_wall_row["pe_oi_chg"].values[0])  if len(put_wall_row)  > 0 else 0.0

    # Buy pressure from tbuy/tsell (direct from your data)
    ce_tbuy  = float(df["ce_tbuy"].sum())  if "ce_tbuy"  in df.columns else 0.0
    ce_tsell = float(df["ce_tsell"].sum()) if "ce_tsell" in df.columns else 0.0
    pe_tbuy  = float(df["pe_tbuy"].sum())  if "pe_tbuy"  in df.columns else 0.0
    pe_tsell = float(df["pe_tsell"].sum()) if "pe_tsell" in df.columns else 0.0
    ce_pressure = ce_tbuy / (ce_tsell + 1)
    pe_pressure = pe_tbuy / (pe_tsell + 1)

    # dchange sum: your data's built-in delta change
    ce_dchg = float(df["ce_dchange"].sum()) if "ce_dchange" in df.columns else 0.0
    pe_dchg = float(df["pe_dchange"].sum()) if "pe_dchange" in df.columns else 0.0

    # IV skew: simple ratio of ATM CE ltp vs PE ltp
    # (avoids BS computation which can leak via TTE assumptions)
    iv_skew_raw = (atm_ce_ltp - atm_pe_ltp) / (straddle + 1)

    # OI concentration at walls (how strong is the wall?)
    top3_ce = float(df.nlargest(3, "ce_oi")["ce_oi"].sum()) / (total_ce + 1)
    top3_pe = float(df.nlargest(3, "pe_oi")["pe_oi"].sum()) / (total_pe + 1)

    return {
        # Positioning
        "pcr":              round(pcr, 4),
        "dist_call_wall":   (call_wall - spot) / 100,       # normalised to 100pts
        "dist_put_wall":    (spot - put_wall)  / 100,
        "dist_max_pain":    (spot - max_pain)  / 100,
        "top3_ce_conc":     round(top3_ce, 4),
        "top3_pe_conc":     round(top3_pe, 4),
        # OI flow (poi-based — no future leakage)
        "total_ce_chg":     round(total_ce_chg / (total_ce + 1), 4),
        "total_pe_chg":     round(total_pe_chg / (total_pe + 1), 4),
        "atm_ce_oi_chg":    round(atm_ce_oi_chg / (total_ce / len(df) + 1), 4),
        "atm_pe_oi_chg":    round(atm_pe_oi_chg / (total_pe / len(df) + 1), 4),
        "call_wall_chg":    round(call_wall_chg / (total_ce / len(df) + 1), 4),
        "put_wall_chg":     round(put_wall_chg  / (total_pe / len(df) + 1), 4),
        # Buy/sell pressure
        "ce_pressure":      round(ce_pressure, 4),
        "pe_pressure":      round(pe_pressure, 4),
        # Delta change
        "ce_dchange":       round(ce_dchg / (len(df) + 1), 4),
        "pe_dchange":       round(pe_dchg / (len(df) + 1), 4),
        # Premium
        "iv_skew":          round(iv_skew_raw, 4),
        "straddle_pct":     round(straddle / (spot + 1) * 100, 4),
        # Raw walls for strike selection (not used as features)
        "_call_wall":       call_wall,
        "_put_wall":        put_wall,
        "_max_pain":        max_pain,
        "_atm":             atm,
        "_atm_ce_ltp":      atm_ce_ltp,
        "_atm_pe_ltp":      atm_pe_ltp,
    }


# ── Spot momentum from 1-min candles ────────────────────────────
def spot_features(spot_df: pd.DataFrame, timestamp: pd.Timestamp,
                  spot: float) -> dict:
    """Uses spot candles only up to this timestamp — no future data."""
    zero = {"mom_5": 0.0, "mom_15": 0.0, "vwap_dev": 0.0,
            "range_pos": 0.0, "volatility": 0.0}
    if spot_df is None or len(spot_df) == 0:
        return zero
    past = spot_df[spot_df["timestamp"] <= timestamp].tail(30)
    if len(past) < 5:
        return zero

    closes = past["close"].values
    mom_5  = (spot - closes[-5])  / (closes[-5]  + 1) * 100 if len(closes) >= 5  else 0.0
    mom_15 = (spot - closes[-15]) / (closes[-15] + 1) * 100 if len(closes) >= 15 else 0.0

    typical = (past["high"] + past["low"] + past["close"]) / 3
    vwap    = float(typical.mean())
    vwap_dev = (spot - vwap) / (vwap + 1) * 100

    day_high = float(past["high"].max())
    day_low  = float(past["low"].min())
    rng      = day_high - day_low
    range_pos = (spot - day_low) / (rng + 1)

    rets = np.diff(closes[-16:]) / (closes[-16:-1] + 1) * 100 if len(closes) >= 16 else [0]
    vol  = float(np.std(rets))

    return {
        "mom_5":      round(mom_5,     3),
        "mom_15":     round(mom_15,    3),
        "vwap_dev":   round(vwap_dev,  3),
        "range_pos":  round(range_pos, 3),
        "volatility": round(vol,       4),
    }


# ── Time / expiry context ────────────────────────────────────────
def time_features(timestamp: pd.Timestamp, expiry: pd.Timestamp) -> dict:
    tte_hours    = max(0.0, (expiry - timestamp).total_seconds() / 3600)
    tte_days     = tte_hours / 6.25
    mins_from_open = (timestamp.hour * 60 + timestamp.minute) - (9 * 60 + 15)
    time_frac    = max(0.0, min(mins_from_open / 375.0, 1.0))
    dow          = timestamp.weekday()   # 0=Mon, 1=Tue(expiry)

    return {
        "tte_days":      round(tte_days,  3),
        "tte_urgency":   round(1.0 / (tte_days + 0.1), 3),  # spikes near expiry
        "time_frac":     round(time_frac, 3),
        "is_expiry_day": int(tte_days < 1.0),
        "dow":           dow / 4.0,
    }


# ── Participant features (zero-safe) ─────────────────────────────
def participant_features(participant: dict, trade_date) -> dict:
    zero = {"inst_opt_net": 0.0, "inst_fut_net": 0.0, "opt_buy_ratio": 1.0}
    if not participant:
        return zero

    # Use most recent available date on or before trade_date
    available = [d for d in participant if d <= trade_date]
    if not available:
        return zero
    rec = participant[max(available)]

    return {
        "inst_opt_net":  round(rec.get("idx_opt_net",  0) / 1000, 3),
        "inst_fut_net":  round(rec.get("idx_fut_net",  0) / 1000, 3),
        "opt_buy_ratio": round(rec.get("opt_buy_sell_ratio", 1.0), 4),
    }



# ── Opening snapshot features (first 3 bars of the day) ──────────
def opening_features(opening_chains: list, opening_spot: float) -> dict:
    """
    Computes OI positioning from the first 3 snapshots of the trading day.
    Captures overnight institutional positioning before retail joins.
    """
    zero = {
        "open_pcr": 1.0, "open_call_wall": 0.0, "open_put_wall": 0.0,
        "open_max_pain_dist": 0.0, "open_ce_pressure": 1.0,
        "open_pe_pressure": 1.0, "open_straddle_pct": 0.0,
        "open_iv_skew": 0.0, "open_total_ce_oi": 0.0,
        "open_total_pe_oi": 0.0, "open_oi_trend": 0.0,
    }
    if not opening_chains or opening_spot <= 0:
        return zero

    chain = opening_chains[-1].copy().sort_values("strike")
    spot  = opening_spot

    total_ce = float(chain["ce_oi"].sum())
    total_pe = float(chain["pe_oi"].sum())
    pcr      = total_pe / (total_ce + 1)

    call_wall = float(chain.loc[chain["ce_oi"].idxmax(), "strike"])
    put_wall  = float(chain.loc[chain["pe_oi"].idxmax(), "strike"])
    max_pain  = _max_pain(chain)

    atm     = round(spot / STRIKE_STEP) * STRIKE_STEP
    atm_row = chain[chain["strike"] == atm]
    ce_ltp  = float(atm_row["ce_ltp"].values[0]) if len(atm_row) > 0 else 0.0
    pe_ltp  = float(atm_row["pe_ltp"].values[0]) if len(atm_row) > 0 else 0.0
    straddle = ce_ltp + pe_ltp
    iv_skew  = (ce_ltp - pe_ltp) / (straddle + 1)

    ce_tbuy  = float(chain["ce_tbuy"].sum())  if "ce_tbuy"  in chain.columns else 0.0
    ce_tsell = float(chain["ce_tsell"].sum()) if "ce_tsell" in chain.columns else 0.0
    pe_tbuy  = float(chain["pe_tbuy"].sum())  if "pe_tbuy"  in chain.columns else 0.0
    pe_tsell = float(chain["pe_tsell"].sum()) if "pe_tsell" in chain.columns else 0.0

    oi_trend = 0.0
    if len(opening_chains) >= 2:
        first_ce = float(opening_chains[0]["ce_oi"].sum())
        last_ce  = total_ce
        first_pe = float(opening_chains[0]["pe_oi"].sum())
        last_pe  = total_pe
        ce_trend = (last_ce - first_ce) / (first_ce + 1)
        pe_trend = (last_pe - first_pe) / (first_pe + 1)
        oi_trend = pe_trend - ce_trend

    return {
        "open_pcr":           round(pcr, 4),
        "open_call_wall":     (call_wall - spot) / 100,
        "open_put_wall":      (spot - put_wall)  / 100,
        "open_max_pain_dist": (spot - max_pain)  / 100,
        "open_ce_pressure":   round(ce_tbuy / (ce_tsell + 1), 4),
        "open_pe_pressure":   round(pe_tbuy / (pe_tsell + 1), 4),
        "open_straddle_pct":  round(straddle / (spot + 1) * 100, 4),
        "open_iv_skew":       round(iv_skew, 4),
        "open_total_ce_oi":   round(total_ce / 1e6, 4),
        "open_total_pe_oi":   round(total_pe / 1e6, 4),
        "open_oi_trend":      round(oi_trend, 4),
    }


# ── Master builder ───────────────────────────────────────────────
def build_feature_vector(chain, spot_df, timestamp, expiry,
                         participant, spot,
                         opening_chains=None,
                         opening_spot=0.0) -> np.ndarray:
    oi   = oi_structure(chain, spot)
    sp   = spot_features(spot_df, timestamp, spot)
    tm   = time_features(timestamp, expiry)
    pt   = participant_features(participant, timestamp.date())
    op   = opening_features(opening_chains or [], opening_spot or spot)

    vec = np.array([
        oi["pcr"],
        oi["dist_call_wall"],
        oi["dist_put_wall"],
        oi["dist_max_pain"],
        oi["top3_ce_conc"],
        oi["top3_pe_conc"],
        oi["total_ce_chg"],
        oi["total_pe_chg"],
        oi["atm_ce_oi_chg"],
        oi["atm_pe_oi_chg"],
        oi["call_wall_chg"],
        oi["put_wall_chg"],
        oi["ce_pressure"],
        oi["pe_pressure"],
        oi["ce_dchange"],
        oi["pe_dchange"],
        oi["iv_skew"],
        oi["straddle_pct"],
        sp["mom_5"],
        sp["mom_15"],
        sp["vwap_dev"],
        sp["range_pos"],
        sp["volatility"],
        tm["tte_days"],
        tm["tte_urgency"],
        tm["time_frac"],
        tm["is_expiry_day"],
        tm["dow"],
        pt["inst_opt_net"],
        pt["inst_fut_net"],
        pt["opt_buy_ratio"],
        op["open_pcr"],
        op["open_call_wall"],
        op["open_put_wall"],
        op["open_max_pain_dist"],
        op["open_ce_pressure"],
        op["open_pe_pressure"],
        op["open_straddle_pct"],
        op["open_iv_skew"],
        op["open_total_ce_oi"],
        op["open_total_pe_oi"],
        op["open_oi_trend"],
    ], dtype=np.float32)

    return np.clip(vec, -10, 10)


FEATURE_NAMES = [
    "pcr", "dist_call_wall", "dist_put_wall", "dist_max_pain",
    "top3_ce_conc", "top3_pe_conc",
    "total_ce_chg", "total_pe_chg",
    "atm_ce_oi_chg", "atm_pe_oi_chg",
    "call_wall_chg", "put_wall_chg",
    "ce_pressure", "pe_pressure",
    "ce_dchange", "pe_dchange",
    "iv_skew", "straddle_pct",
    "mom_5", "mom_15", "vwap_dev", "range_pos", "volatility",
    "tte_days", "tte_urgency", "time_frac", "is_expiry_day", "dow",
    "inst_opt_net", "inst_fut_net", "opt_buy_ratio",
    # Opening snapshot context (first 3 bars of day)
    "open_pcr", "open_call_wall", "open_put_wall", "open_max_pain_dist",
    "open_ce_pressure", "open_pe_pressure",
    "open_straddle_pct", "open_iv_skew",
    "open_total_ce_oi", "open_total_pe_oi", "open_oi_trend",
]  # 42 features


# ── Helpers ──────────────────────────────────────────────────────
def _max_pain(df: pd.DataFrame) -> float:
    strikes = df["strike"].values
    pain = {}
    for s in strikes:
        above = df[df["strike"] > s]
        below = df[df["strike"] < s]
        cp = float(((above["strike"] - s) * above["ce_oi"]).sum())
        pp = float(((s - below["strike"]) * below["pe_oi"]).sum())
        pain[s] = cp + pp
    return float(min(pain, key=pain.get)) if pain else float(np.median(strikes))
