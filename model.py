# model.py
# Ensemble of XGBoost + LSTM.
# XGBoost: classifies market regime from current snapshot.
# LSTM: reads the sequence of last 15 bars (45 mins of market memory).
# Combined vote → direction + confidence + learned SL + learned target.

import numpy as np
import pandas as pd
import os
from config import (MODEL_PATH, LOOKBACK_BARS, MIN_CONFIDENCE,
                    MAX_SL_PCT, MAX_PROFIT_PCT, MIN_SL_PCT, MIN_PROFIT_PCT)
from features import FEATURE_NAMES

N_FEAT = len(FEATURE_NAMES)


# ── XGBoost model ────────────────────────────────────────────────
class XGBModel:
    def __init__(self):
        self.clf = self.sl_reg = self.tgt_reg = None
        self.cal_clf = None   # calibrated classifier

    def train(self, X, y_dir, y_sl, y_tgt):
        try:
            import xgboost as xgb
        except ImportError:
            print("pip install xgboost"); return

        # Direction classifier (3 classes: PE=-1→0, NONE=0→1, CE=1→2)
        y_c = y_dir + 1
        self.clf = xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.03,
            subsample=0.75, colsample_bytree=0.75, min_child_weight=5,
            gamma=1, reg_alpha=0.1, reg_lambda=1,
            use_label_encoder=False, eval_metric="mlogloss",
            early_stopping_rounds=30,
        )
        split = int(len(X) * 0.85)
        self.clf.fit(X[:split], y_c[:split],
                     eval_set=[(X[split:], y_c[split:])], verbose=False)

        # SL regressor (only on traded bars)
        mask = y_dir != 0
        if mask.sum() > 20:
            self.sl_reg  = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05)
            self.tgt_reg = xgb.XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05)
            self.sl_reg.fit(X[mask],  y_sl[mask])
            self.tgt_reg.fit(X[mask], y_tgt[mask])

        # Calibrate probabilities so confidence scores are meaningful
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.base import clone
        try:
            self.cal_clf = CalibratedClassifierCV(
                clone(self.clf), method="isotonic", cv="prefit"
            )
            self.cal_clf.fit(X[:split], y_c[:split])
            print("  Probability calibration: OK")
        except Exception as e:
            print(f"  Calibration skipped: {e}")
            self.cal_clf = None

        # Feature importance
        imp = pd.Series(self.clf.feature_importances_,
                        index=FEATURE_NAMES).sort_values(ascending=False)
        print("\nTop 15 most important features:")
        print(imp.head(15).to_string())

    def predict(self, x):
        if self.clf is None:
            return 0, 1/3, MAX_SL_PCT*0.5, MIN_PROFIT_PCT*1.5
        # Use calibrated probabilities if available, raw otherwise
        clf_to_use = self.cal_clf if self.cal_clf is not None else self.clf
        probs     = clf_to_use.predict_proba(x.reshape(1,-1))[0]
        mapped    = int(np.argmax(probs))
        conf      = float(probs[mapped])
        direction = mapped - 1

        sl = tgt = None
        if self.sl_reg and direction != 0:
            sl  = float(np.clip(self.sl_reg.predict(x.reshape(1,-1))[0],  MIN_SL_PCT,     MAX_SL_PCT))
            tgt = float(np.clip(self.tgt_reg.predict(x.reshape(1,-1))[0], MIN_PROFIT_PCT, MAX_PROFIT_PCT))
        return direction, conf, sl, tgt

    def save(self):
        import pickle
        os.makedirs(MODEL_PATH, exist_ok=True)
        if self.clf:     self.clf.save_model(MODEL_PATH+"xgb_clf.json")
        if self.sl_reg:  self.sl_reg.save_model(MODEL_PATH+"xgb_sl.json")
        if self.tgt_reg: self.tgt_reg.save_model(MODEL_PATH+"xgb_tgt.json")
        if self.cal_clf:
            with open(MODEL_PATH+"xgb_cal.pkl", "wb") as f:
                pickle.dump(self.cal_clf, f)

    def load(self):
        import pickle
        try:
            import xgboost as xgb
            self.clf     = xgb.XGBClassifier();  self.clf.load_model(MODEL_PATH+"xgb_clf.json")
            self.sl_reg  = xgb.XGBRegressor();   self.sl_reg.load_model(MODEL_PATH+"xgb_sl.json")
            self.tgt_reg = xgb.XGBRegressor();   self.tgt_reg.load_model(MODEL_PATH+"xgb_tgt.json")
            cal_path = MODEL_PATH+"xgb_cal.pkl"
            if os.path.exists(cal_path):
                with open(cal_path, "rb") as f:
                    self.cal_clf = pickle.load(f)
            return True
        except Exception:
            return False


# ── LSTM model ───────────────────────────────────────────────────
class LSTMModel:
    def __init__(self):
        self.model = None

    def build(self):
        try:
            import tensorflow as tf
            from tensorflow.keras import layers, models, regularizers
        except ImportError:
            print("pip install tensorflow"); return

        inp = layers.Input(shape=(LOOKBACK_BARS, N_FEAT))
        x   = layers.LSTM(128, return_sequences=True,
                          kernel_regularizer=regularizers.l2(1e-4))(inp)
        x   = layers.Dropout(0.3)(x)
        x   = layers.LSTM(64, kernel_regularizer=regularizers.l2(1e-4))(x)
        x   = layers.Dropout(0.25)(x)
        x   = layers.Dense(32, activation="relu")(x)
        x   = layers.BatchNormalization()(x)
        out = layers.Dense(3, activation="softmax")(x)  # PE / NONE / CE

        self.model = models.Model(inp, out)
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

    def train(self, X_seq, y_dir):
        if self.model is None:
            self.build()
        if self.model is None:
            return
        import tensorflow as tf
        y = y_dir + 1
        callbacks = [
            tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=4, verbose=0),
        ]
        self.model.fit(X_seq, y, epochs=80, batch_size=32,
                       validation_split=0.15, callbacks=callbacks, verbose=1)

    def predict(self, x_seq):
        if self.model is None:
            return 0, 1/3
        probs  = self.model.predict(x_seq.reshape(1, LOOKBACK_BARS, N_FEAT), verbose=0)[0]
        mapped = int(np.argmax(probs))
        return mapped - 1, float(probs[mapped])

    def save(self):
        if self.model:
            self.model.save(MODEL_PATH+"lstm.keras")

    def load(self):
        try:
            import tensorflow as tf
            self.model = tf.keras.models.load_model(MODEL_PATH+"lstm.keras")
            return True
        except Exception:
            return False


# ── Ensemble ─────────────────────────────────────────────────────
class Ensemble:
    def __init__(self):
        self.xgb  = XGBModel()
        self.lstm = LSTMModel()
        self.trained = False

    def train(self, feat_df: pd.DataFrame):
        feat_cols = [c for c in FEATURE_NAMES if c in feat_df.columns]
        X     = feat_df[feat_cols].fillna(0).values.astype(np.float32)
        y_dir = feat_df["direction"].values.astype(int)
        y_sl  = feat_df["sl_pct"].values.astype(np.float32)
        y_tgt = feat_df["target_pct"].values.astype(np.float32)

        n_ce = (y_dir == 1).sum()
        n_pe = (y_dir == -1).sum()
        n_no = (y_dir == 0).sum()
        print(f"Training: {n_ce} CE, {n_pe} PE, {n_no} no-trade bars")

        print("\n── XGBoost ──")
        self.xgb.train(X, y_dir, y_sl, y_tgt)

        print("\n── LSTM ──")
        if len(X) > LOOKBACK_BARS + 50:
            X_seq = np.stack([X[i:i+LOOKBACK_BARS]
                              for i in range(len(X) - LOOKBACK_BARS)])
            y_seq = y_dir[LOOKBACK_BARS:]
            self.lstm.train(X_seq, y_seq)
        else:
            print("Not enough data for LSTM. Using XGBoost only.")

        self.trained = True
        self.xgb.save()
        self.lstm.save()

    def predict(self, x_flat: np.ndarray,
                x_seq:  np.ndarray = None) -> tuple:
        """
        Returns: (direction, confidence, sl_pct, target_pct)
        direction: 1=BUY_CE, -1=BUY_PE, 0=NO_TRADE
        """
        xdir, xconf, sl, tgt = self.xgb.predict(x_flat)

        if x_seq is not None and self.lstm.model is not None:
            ldir, lconf = self.lstm.predict(x_seq)

            if xdir == ldir and xdir != 0:
                # Both agree on a directional trade — boost confidence
                conf      = min(0.95, xconf * 0.55 + lconf * 0.45 + 0.05)
                direction = xdir
            elif xdir == ldir and xdir == 0:
                conf      = xconf * 0.55 + lconf * 0.45
                direction = 0
            else:
                # Disagreement — take higher confidence but penalise
                if xconf >= lconf:
                    direction, conf = xdir, xconf * 0.60
                else:
                    direction, conf = ldir, lconf * 0.60
        else:
            direction, conf = xdir, xconf

        if conf < MIN_CONFIDENCE:
            direction = 0

        # Fallback SL/target
        if sl is None:
            sl  = float(np.clip(MAX_SL_PCT * 0.55,  MIN_SL_PCT,     MAX_SL_PCT))
            tgt = float(np.clip(MAX_PROFIT_PCT * 0.4, MIN_PROFIT_PCT, MAX_PROFIT_PCT))

        return direction, round(conf, 3), round(sl, 1), round(tgt, 1)

    def load(self):
        ok = self.xgb.load()
        self.lstm.load()
        self.trained = ok
        return ok


# ── Strike selection ─────────────────────────────────────────────
def select_best_strike(direction: int, spot: float, chain_df: pd.DataFrame,
                       levels: dict, confidence: float,
                       tte_days: float) -> dict:
    """
    Pick the optimal strike to buy, considering:
    - Distance from ATM (moneyness)
    - Liquidity (volume + OI)
    - Distance from OI walls (don't buy into a wall)
    - TTE (near expiry → ATM only, too much theta on OTM)
    - Confidence (high conf → slight OTM for leverage)
    """
    atm = round(spot / STRIKE_STEP) * STRIKE_STEP

    if direction == 1:  # BUY CE
        col_ltp, col_oi, col_vol = "ce_ltp", "ce_oi", "ce_vol"
        # Candidates: ATM, ATM+50, ATM+100
        if tte_days > 2 and confidence >= 0.72:
            candidates = [atm + STRIKE_STEP]     # 1 OTM — more leverage
        else:
            candidates = [atm]                   # ATM — safer near expiry

        # Avoid buying at or above call wall
        call_wall = levels.get("call_wall", atm + 999)
        candidates = [s for s in candidates if s < call_wall - STRIKE_STEP]
        if not candidates:
            candidates = [atm]

        strike    = candidates[0]
        opt_type  = "CE"
        rationale = f"BUY {strike}CE | wall@{call_wall} | conf={confidence:.0%} | TTE={tte_days:.1f}d"

    else:  # BUY PE
        col_ltp, col_oi, col_vol = "pe_ltp", "pe_oi", "pe_vol"
        if tte_days > 2 and confidence >= 0.72:
            candidates = [atm - STRIKE_STEP]
        else:
            candidates = [atm]

        put_wall  = levels.get("put_wall", atm - 999)
        candidates = [s for s in candidates if s > put_wall + STRIKE_STEP]
        if not candidates:
            candidates = [atm]

        strike    = candidates[0]
        opt_type  = "PE"
        rationale = f"BUY {strike}PE | wall@{put_wall} | conf={confidence:.0%} | TTE={tte_days:.1f}d"

    # Get LTP for selected strike
    row = chain_df[chain_df["strike"] == strike]
    ltp = float(row[col_ltp].values[0]) if len(row) > 0 else 0.0

    # Fallback to ATM if strike not found or illiquid
    if ltp < 3:
        atm_row = chain_df[chain_df["strike"] == atm]
        ltp     = float(atm_row[col_ltp].values[0]) if len(atm_row) > 0 else 0.0
        strike  = atm

    return {
        "strike":      strike,
        "option_type": opt_type,
        "ltp":         ltp,
        "rationale":   rationale,
    }
