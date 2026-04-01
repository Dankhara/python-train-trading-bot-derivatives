# labeler.py
# This is the most critical file.
# Labels are computed from ACTUAL option price movements,
# accounting for theta decay, spread costs, and realistic entry/exit.
# The model learns what actually makes money — not just spot direction.

import pandas as pd
import numpy as np
from config import (STRIKE_STEP, FORWARD_BARS, MAX_SL_PCT, MAX_PROFIT_PCT,
                    MIN_SL_PCT, MIN_PROFIT_PCT, LAST_ENTRY_TIME, FORCE_EXIT_TIME,
                    TUESDAY_EXIT_TIME)
from data_loader import estimate_iv, spot_at


SPREAD_COST_PCT  = 0.5    # bid-ask spread cost as % of premium (conservative)
BROKERAGE_PCT    = 0.1    # brokerage per leg


def label_snapshot(
    snapshot_idx:   int,
    all_timestamps: list,
    chain_by_ts:    dict,     # {timestamp: chain_df}
    spot_df:        pd.DataFrame,
    tte_at_entry:   float,    # days to expiry at this bar
) -> dict:
    """
    For each 3-min bar, look forward FORWARD_BARS bars and compute:
    - Which option (CE/PE/none) would have been most profitable to buy
    - What was the optimal SL% and target% for that option
    - What was the actual PnL% at various exit points

    This gives the model REAL labeled examples of profitable trades,
    including the cost of theta decay over the holding period.
    """
    ts = all_timestamps[snapshot_idx]
    chain = chain_by_ts.get(ts)
    if chain is None:
        return None

    # ── Enforce entry time rules ─────────────────────────────────
    # No entries before 09:24 (first 3 snapshots are observation only)
    # No entries after LAST_ENTRY_TIME (no time to manage trade)
    # On Tuesday (expiry), use earlier cutoff
    is_tuesday = ts.weekday() == 1
    cutoff_str = TUESDAY_EXIT_TIME if is_tuesday else FORCE_EXIT_TIME
    last_entry_str = LAST_ENTRY_TIME

    def time_ok(t, time_str):
        h, m = map(int, time_str.split(":"))
        return (t.hour, t.minute) <= (h, m)

    def time_after(t, time_str):
        h, m = map(int, time_str.split(":"))
        return (t.hour, t.minute) >= (h, m)

    # Skip if before 09:24
    if not time_after(ts, "09:24"):
        return None

    # Skip if after last entry time
    if not time_ok(ts, last_entry_str):
        return None

    spot_entry = spot_at(spot_df, ts)
    atm = round(spot_entry / STRIKE_STEP) * STRIKE_STEP

    # ── Get ATM option prices at entry ──────────────────────────
    atm_row = chain[chain["strike"] == atm]
    if len(atm_row) == 0:
        return None

    ce_entry = float(atm_row["ce_ltp"].values[0])
    pe_entry = float(atm_row["pe_ltp"].values[0])

    if ce_entry < 2 or pe_entry < 2:
        return None   # too illiquid / near zero — skip

    # ── Simulate holding the option for next N bars ──────────────
    # CRITICAL: never look past same-day force-exit time or next day
    ce_pnls = []
    pe_pnls = []

    for fwd in range(1, FORWARD_BARS + 1):
        fidx = snapshot_idx + fwd
        if fidx >= len(all_timestamps):
            break

        fts   = all_timestamps[fidx]

        # Stop at day boundary — no overnight carry
        if fts.date() != ts.date():
            break

        # Stop at force-exit time for that day
        if not time_ok(fts, cutoff_str):
            break

        fchain = chain_by_ts.get(fts)
        if fchain is None:
            continue

        fatm_row = fchain[fchain["strike"] == atm]
        if len(fatm_row) == 0:
            continue

        ce_exit = float(fatm_row["ce_ltp"].values[0])
        pe_exit = float(fatm_row["pe_ltp"].values[0])

        # PnL% after spread costs
        ce_pnl = (ce_exit - ce_entry) / ce_entry * 100 - SPREAD_COST_PCT - BROKERAGE_PCT
        pe_pnl = (pe_exit - pe_entry) / pe_entry * 100 - SPREAD_COST_PCT - BROKERAGE_PCT

        ce_pnls.append(ce_pnl)
        pe_pnls.append(pe_pnl)

    if not ce_pnls or not pe_pnls:
        return None

    # ── Find optimal exit point for each option ──────────────────
    # "Optimal" = exit when PnL is highest before it reverses past SL

    def simulate_trade(pnls: list, entry_price: float) -> dict:
        """
        Given a sequence of PnL%s, simulate what a smart trailing SL would do.
        Returns: best_pnl, realistic_pnl, optimal_sl_pct, optimal_tgt_pct
        """
        peak = 0.0
        exit_pnl = pnls[-1]  # default: hold till last bar

        for i, p in enumerate(pnls):
            peak = max(peak, p)
            # SL: if drawdown from peak exceeds MAX_SL_PCT, exit
            if p <= -MAX_SL_PCT:
                exit_pnl = -MAX_SL_PCT
                break
            # Target hit
            if p >= MAX_PROFIT_PCT:
                exit_pnl = MAX_PROFIT_PCT
                break
            # Trailing: if we gave back more than 40% of peak, exit
            if peak > MIN_PROFIT_PCT and (peak - p) > peak * 0.40:
                exit_pnl = p
                break

        # Optimal SL: half of max adverse move, in limits
        worst      = min(pnls)
        opt_sl     = float(np.clip(abs(worst) * 0.6, MIN_SL_PCT, MAX_SL_PCT))
        opt_target = float(np.clip(peak * 0.8,       MIN_PROFIT_PCT, MAX_PROFIT_PCT))

        return {
            "exit_pnl":   round(exit_pnl, 2),
            "peak_pnl":   round(peak, 2),
            "opt_sl":     round(opt_sl, 1),
            "opt_target": round(opt_target, 1),
        }

    ce_result = simulate_trade(ce_pnls, ce_entry)
    pe_result = simulate_trade(pe_pnls, pe_entry)

    # ── Determine label ──────────────────────────────────────────
    # Only label as tradeable if realistic exit PnL is positive
    ce_viable = ce_result["exit_pnl"] > 5.0   # > 5% after costs
    pe_viable = pe_result["exit_pnl"] > 5.0

    if ce_viable and pe_viable:
        # Both viable: pick the better one
        if ce_result["exit_pnl"] >= pe_result["exit_pnl"]:
            direction = 1
            sl_pct, tgt_pct = ce_result["opt_sl"], ce_result["opt_target"]
            actual_pnl = ce_result["exit_pnl"]
        else:
            direction = -1
            sl_pct, tgt_pct = pe_result["opt_sl"], pe_result["opt_target"]
            actual_pnl = pe_result["exit_pnl"]
    elif ce_viable:
        direction = 1
        sl_pct, tgt_pct = ce_result["opt_sl"], ce_result["opt_target"]
        actual_pnl = ce_result["exit_pnl"]
    elif pe_viable:
        direction = -1
        sl_pct, tgt_pct = pe_result["opt_sl"], pe_result["opt_target"]
        actual_pnl = pe_result["exit_pnl"]
    else:
        direction  = 0
        sl_pct     = MAX_SL_PCT * 0.5
        tgt_pct    = MIN_PROFIT_PCT
        actual_pnl = max(ce_result["exit_pnl"], pe_result["exit_pnl"])

    return {
        "timestamp":    ts,
        "direction":    direction,
        "sl_pct":       sl_pct,
        "target_pct":   tgt_pct,
        "actual_pnl":   actual_pnl,
        "ce_entry":     ce_entry,
        "pe_entry":     pe_entry,
        "ce_peak":      ce_result["peak_pnl"],
        "pe_peak":      pe_result["peak_pnl"],
        "tte_days":     tte_at_entry,
    }


def label_all_snapshots(
    all_timestamps: list,
    chain_by_ts:    dict,
    spot_df:        pd.DataFrame,
    expiry_by_ts:   dict,    # {timestamp: expiry_date}
) -> pd.DataFrame:
    """
    Run labeling across all historical snapshots.
    Returns DataFrame with one row per bar + labels.
    """
    records = []
    print(f"Labeling {len(all_timestamps)} snapshots with real option PnL...")

    for i, ts in enumerate(all_timestamps):
        expiry   = expiry_by_ts.get(ts)
        if expiry is None:
            continue
        tte_days = max(0.0, (expiry - ts).total_seconds() / (6.25 * 3600))

        result = label_snapshot(i, all_timestamps, chain_by_ts, spot_df, tte_days)
        if result:
            records.append(result)

        if i % 200 == 0:
            print(f"  {i}/{len(all_timestamps)}")

    df = pd.DataFrame(records)
    print(f"\nLabel distribution:")
    print(df["direction"].value_counts())
    print(f"Mean PnL on tradeable signals: {df[df['direction']!=0]['actual_pnl'].mean():.1f}%")
    return df
