# ─── live.py ──────────────────────────────────────────────────
# Main live trading loop. Runs every 3 minutes during market hours.
# Plug in YOUR data feed by implementing fetch_snapshot() below.
# Usage:  python live.py

import time as time_module
import json
from datetime import datetime, time
import pandas as pd
import numpy as np

from config import *
from features import (compute_oi_levels, compute_oi_change_features,
                      build_feature_vector, FEATURE_NAMES)
from model import EnsembleModel, select_strike
from trade_engine import TradeEngine


# ═══════════════════════════════════════════════════════════════
# ▼  PLUG YOUR DATA FEED HERE  ▼
# ═══════════════════════════════════════════════════════════════

def fetch_snapshot() -> dict:
    """
    Returns a dict with:
      {
        "timestamp":    datetime,
        "spot":         float,       # Nifty spot price
        "futures":      float,       # Nifty futures price
        "vix":          float,       # India VIX
        "expiry_date":  datetime,    # This week's expiry (Tuesday)
        "chain":        pd.DataFrame # columns: strike, ce_oi, pe_oi,
                                     #   ce_iv, pe_iv, ce_volume, pe_volume
                                     #   ce_ltp, pe_ltp  (last traded price)
      }

    REPLACE this with your actual API call.
    Example for Upstox/Angel One/custom scraper:
      response = requests.get("your_api_url", headers={"Authorization": ...})
      data = response.json()
      ... parse into chain DataFrame ...
    """
    raise NotImplementedError(
        "Implement fetch_snapshot() with your data API.\n"
        "See docstring above for the required return format."
    )


def get_option_ltp(chain_df: pd.DataFrame, strike: int, option_type: str) -> float:
    """Get current last traded price for a specific strike."""
    row = chain_df[chain_df["strike"] == strike]
    if len(row) == 0:
        raise ValueError(f"Strike {strike} not found in chain")
    col = "ce_ltp" if option_type == "CE" else "pe_ltp"
    return float(row[col].values[0])

# ═══════════════════════════════════════════════════════════════


class LiveTrader:
    def __init__(self):
        self.model  = EnsembleModel()
        self.engine = TradeEngine()
        self.spot_history  = []
        self.prev_chain    = None
        self.feature_seq   = []   # rolling window for LSTM
        self.last_trade_date = None

        # Load trained model
        if not self.model.load():
            print("⚠ No trained model found. Run train.py first.")
            print("  Running in RULE-ONLY mode (no ML predictions).")

    def run(self):
        print("=" * 55)
        print("  Nifty OI Trader — LIVE")
        print(f"  Max SL: {MAX_SL_PCT}%  |  Max Target: {MAX_PROFIT_PCT}%")
        print(f"  Min confidence: {MIN_CONFIDENCE:.0%}")
        print("=" * 55)

        while True:
            now = datetime.now()
            current_time = now.time()

            # ── Daily reset ──────────────────────────────────
            if self.last_trade_date != now.date():
                self.engine.new_day()
                self.last_trade_date = now.date()
                print(f"\n📅 New trading day: {now.date()}")

            # ── Skip outside market hours ────────────────────
            market_open  = time(9, 15)
            market_close = time(15, 30)
            if current_time < market_open or current_time > market_close:
                print(f"Market closed. Sleeping 60s... ({now.strftime('%H:%M')})")
                time_module.sleep(60)
                continue

            # ── Fetch fresh data ──────────────────────────────
            try:
                snap = fetch_snapshot()
            except NotImplementedError:
                print("⚠  fetch_snapshot() not implemented. Sleeping 30s.")
                time_module.sleep(30)
                continue
            except Exception as e:
                print(f"Data fetch error: {e}. Retrying in 30s.")
                time_module.sleep(30)
                continue

            self._process_snapshot(snap, current_time, now)

            # ── Sleep until next 3-min bar ────────────────────
            time_module.sleep(SNAPSHOT_INTERVAL * 60)

    def _process_snapshot(self, snap: dict, current_time: time, now: datetime):
        chain     = snap["chain"]
        spot      = snap["spot"]
        vix       = snap["vix"]
        futures   = snap["futures"]
        basis     = futures - spot
        expiry    = snap["expiry_date"]
        dow       = now.weekday()
        t_frac    = (now.hour * 60 + now.minute - 9*60 - 15) / (6*60 + 15)
        bars_exp  = max(0, int((expiry - now).total_seconds() / 180))
        ts_str    = now.strftime("%Y-%m-%d %H:%M")

        self.spot_history.append(spot)
        if len(self.spot_history) > 50:
            self.spot_history = self.spot_history[-50:]

        # ── Compute features ──────────────────────────────────
        levels  = compute_oi_levels(chain, spot)
        changes = compute_oi_change_features(chain, self.prev_chain)
        self.prev_chain = chain

        feat_vec = build_feature_vector(
            snapshot=levels, oi_changes=changes, spot=spot,
            spot_history=self.spot_history, vix=vix,
            futures_basis=basis, bars_to_expiry=bars_exp,
            day_of_week=dow, time_fraction=t_frac
        )

        self.feature_seq.append(feat_vec)
        if len(self.feature_seq) > LOOKBACK_BARS:
            self.feature_seq = self.feature_seq[-LOOKBACK_BARS:]

        x_seq = np.array(self.feature_seq) if len(self.feature_seq) == LOOKBACK_BARS else None

        # ── Broadcast state to dashboard ──────────────────────
        self._write_state(snap, levels, changes, ts_str)

        # ── Exit check for open trade ─────────────────────────
        if self.engine.active_trade:
            trade = self.engine.active_trade
            try:
                current_option_price = get_option_ltp(chain, trade.strike, trade.option_type)
            except Exception:
                current_option_price = trade.entry_price

            oi_rev  = self.engine.detect_oi_reversal(changes)
            reason  = self.engine.check_exit(
                current_option_price, current_time, dow, levels, oi_rev
            )
            if reason:
                self.engine.close(current_option_price, reason, ts_str)
            return  # one trade at a time — don't look for entry while open

        # ── Entry check ───────────────────────────────────────
        can_enter, reason = self.engine.can_enter(current_time, dow)
        if not can_enter:
            return

        direction, confidence, sl_pct, tgt_pct = self.model.predict(feat_vec, x_seq)

        if direction == 0:
            return   # Model says no trade

        strike_info = select_strike(direction, spot, levels, confidence)
        strike      = strike_info["strike"]
        opt_type    = strike_info["option_type"]

        try:
            entry_price = get_option_ltp(chain, strike, opt_type)
        except Exception as e:
            print(f"Cannot get LTP for {strike}{opt_type}: {e}")
            return

        if entry_price < 5:
            print(f"Skipping {strike}{opt_type} — premium too low ({entry_price})")
            return

        self.engine.enter(
            strike=strike, option_type=opt_type, entry_price=entry_price,
            sl_pct=sl_pct, target_pct=tgt_pct, direction=direction,
            confidence=confidence, rationale=strike_info["rationale"],
            levels=levels, timestamp=ts_str
        )

    def _write_state(self, snap, levels, changes, ts_str):
        """Write current state to state.json for dashboard to read."""
        stats = self.engine.get_stats()
        state = {
            "timestamp":    ts_str,
            "spot":         snap["spot"],
            "vix":          snap["vix"],
            "levels":       {k: v for k, v in levels.items()
                             if isinstance(v, (int, float))},
            "active_trade": None,
            "stats":        stats,
        }
        if self.engine.active_trade:
            from dataclasses import asdict
            state["active_trade"] = asdict(self.engine.active_trade)

        with open("logs/state.json", "w") as f:
            json.dump(state, f, indent=2, default=str)


if __name__ == "__main__":
    trader = LiveTrader()
    trader.run()
