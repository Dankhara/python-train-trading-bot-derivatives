# config.py — All settings. Only file you need to edit.

# ── Your hard risk limits (AI stays inside these always) ────────
MAX_SL_PCT       = 40     # Never let SL exceed this % of premium
MAX_PROFIT_PCT   = 150    # Never let target exceed this %
MIN_SL_PCT       = 8      # Never set SL tighter than this
MIN_PROFIT_PCT   = 20     # Never set target lower than this
MIN_CONFIDENCE   = 0.58   # Skip trade if model < 58% confident

# ── Trade rules ─────────────────────────────────────────────────
MAX_TRADES_PER_DAY  = 1
BUY_ONLY            = True

# ── Timing (IST) ────────────────────────────────────────────────
TRADE_START_TIME    = "09:24"
LAST_ENTRY_TIME     = "13:45"
FORCE_EXIT_TIME     = "15:10"
TUESDAY_EXIT_TIME   = "13:15"   # Expiry day — exit much earlier

# ── Market structure ────────────────────────────────────────────
STRIKE_STEP         = 50
SNAPSHOT_INTERVAL   = 3         # minutes

# ── Model ────────────────────────────────────────────────────────
LOOKBACK_BARS       = 15        # 3-min bars the sequence model sees (45 min)
SPOT_LOOKBACK       = 45        # 1-min spot candles to look back
FORWARD_BARS        = 10        # bars ahead used to compute true option PnL label

# ── Paths ────────────────────────────────────────────────────────
MODEL_PATH   = "models/"
LOG_PATH     = "logs/trades.json"
STATE_PATH   = "logs/state.json"
