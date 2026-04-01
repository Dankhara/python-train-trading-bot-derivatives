#!/usr/bin/env python3
"""
Gold & Silver Strategy Backtester
Features: Historical data, News score simulation, EMA/RSI/MACD signals,
          Equity curve, Trade analysis, Performance metrics
"""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import datetime
import random
import math
import csv
import io

try:
    import yfinance as yf
    YFINANCE_OK = True
except:
    YFINANCE_OK = False

try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.gridspec import GridSpec
    MPL_OK = True
except:
    MPL_OK = False

# ─── COLORS ──────────────────────────────────────────────────────────────────
BG      = "#0f0f13"
BG2     = "#16161e"
BG3     = "#1e1e2a"
BORDER  = "#2a2a38"
GOLD    = "#f5c842"
SILVER  = "#c0c0c0"
GREEN   = "#26a269"
RED     = "#e74c3c"
BLUE    = "#3b8beb"
AMBER   = "#e8a020"
MUTED   = "#7a7a9a"
WHITE   = "#eaeaf0"

FONT_SM = ("Segoe UI", 9)
FONT_MD = ("Segoe UI", 10)
FONT_H  = ("Segoe UI", 11, "bold")

# ─── NEWS SIMULATION ─────────────────────────────────────────────────────────
NEWS_EVENTS = [
    # (month, score_shift, description)
    (1,  +2, "Fed signals rate cuts ahead"),
    (2,  -2, "Strong US jobs data, dollar surges"),
    (3,  +3, "Geopolitical tensions spike"),
    (4,  +1, "CPI above expectations"),
    (5,  -1, "Fed hikes 25bps, hawkish tone"),
    (6,  +2, "China stimulus announced"),
    (7,  +1, "Gold ETF inflows surge"),
    (8,  -2, "Risk-on rally, metals sold"),
    (9,  +2, "Banking sector concerns"),
    (10, +1, "Dollar weakens on soft data"),
    (11, -1, "Strong PMI, industrial metals mixed"),
    (12, +2, "Year-end safe haven demand"),
]

def simulate_news_score(date, base=5.5, noise=1.2):
    """Simulate daily news sentiment score (1-10)."""
    month = date.month
    day   = date.day
    seasonal = next((s for m, s, _ in NEWS_EVENTS if m == month), 0)
    random.seed(date.toordinal())
    n = random.gauss(0, noise)
    score = base + seasonal * 0.3 + n
    return round(max(1, min(10, score)), 1)


# ─── INDICATORS ──────────────────────────────────────────────────────────────
def calc_ema(prices, period):
    if len(prices) < period:
        return [None] * len(prices)
    k = 2 / (period + 1)
    result = [None] * (period - 1)
    ema = sum(prices[:period]) / period
    result.append(ema)
    for p in prices[period:]:
        ema = p * k + ema * (1 - k)
        result.append(ema)
    return result

def calc_rsi(prices, period=14):
    result = [None] * period
    diffs  = [prices[i] - prices[i-1] for i in range(1, len(prices))]
    for i in range(period, len(prices)):
        window = diffs[i-period:i]
        gains  = [d for d in window if d > 0]
        losses = [-d for d in window if d < 0]
        ag = sum(gains)/period if gains else 0
        al = sum(losses)/period if losses else 0
        if al == 0:
            result.append(100.0)
        else:
            rs = ag / al
            result.append(round(100 - 100/(1+rs), 1))
    return result

def calc_macd(prices, fast=12, slow=26, signal_p=9):
    ema_fast   = calc_ema(prices, fast)
    ema_slow   = calc_ema(prices, slow)
    macd_line  = []
    for f, s in zip(ema_fast, ema_slow):
        if f is None or s is None:
            macd_line.append(None)
        else:
            macd_line.append(round(f - s, 4))
    valid = [v for v in macd_line if v is not None]
    sig_raw = calc_ema(valid, signal_p)
    signal_line = [None] * (len(macd_line) - len(sig_raw)) + sig_raw
    hist = []
    for m, s in zip(macd_line, signal_line):
        if m is None or s is None:
            hist.append(None)
        else:
            hist.append(round(m - s, 4))
    return macd_line, signal_line, hist


# ─── BACKTEST ENGINE ─────────────────────────────────────────────────────────
class BacktestEngine:
    def __init__(self):
        self.data = []

    def load_data(self, ticker, period, interval, progress_cb=None):
        """Load price data via yfinance or generate synthetic."""
        if YFINANCE_OK:
            try:
                raw = yf.download(ticker, period=period, interval=interval,
                                  progress=False, auto_adjust=True)
                if raw.empty:
                    raise ValueError("Empty data")
                closes = raw["Close"].dropna()
                dates  = closes.index.to_pydatetime()
                prices = closes.values.tolist()
                self.data = list(zip(
                    [d.date() if hasattr(d, "date") else d for d in dates],
                    [float(p) for p in prices]
                ))
                return True, f"Loaded {len(self.data)} bars from Yahoo Finance"
            except Exception as e:
                pass
        # Synthetic fallback
        self.data = self._generate_synthetic(ticker, period)
        return True, f"Generated {len(self.data)} synthetic bars (Yahoo unavailable)"

    def _generate_synthetic(self, ticker, period):
        base = 3042 if "GC" in ticker or "XAU" in ticker else 33.5
        days = {"1y": 252, "2y": 504, "5y": 1260, "6mo": 126, "3mo": 63}.get(period, 252)
        data = []
        price = base
        today = datetime.date.today()
        for i in range(days, 0, -1):
            d = today - datetime.timedelta(days=i)
            if d.weekday() >= 5:
                continue
            price += random.gauss(0.3, 3.5 if base > 100 else 0.12)
            price = max(price, base * 0.7)
            data.append((d, round(price, 2)))
        return data

    def run(self, params, progress_cb=None):
        """Run the backtest with given parameters."""
        if not self.data:
            return None

        prices = [p for _, p in self.data]
        dates  = [d for d, _ in self.data]

        ema_fast   = calc_ema(prices, params["ema_fast"])
        ema_slow   = calc_ema(prices, params["ema_slow"])
        rsi_vals   = calc_rsi(prices, params["rsi_period"])
        macd_l, macd_s, macd_h = calc_macd(prices)

        news_scores = [simulate_news_score(d) for d in dates]

        trades      = []
        equity      = [params["initial_balance"]]
        balance     = params["initial_balance"]
        position    = None  # {dir, entry, size, sl, tp, entry_idx}
        signals     = []    # per-bar signal

        for i in range(len(prices)):
            if progress_cb and i % 20 == 0:
                progress_cb(i / len(prices))

            p    = prices[i]
            rsi  = rsi_vals[i]
            ef   = ema_fast[i]
            es   = ema_slow[i]
            ml   = macd_l[i]
            ms   = macd_s[i]
            news = news_scores[i]

            if rsi is None or ef is None or es is None or ml is None:
                signals.append("NONE")
                equity.append(balance)
                continue

            # check SL/TP on open position
            if position:
                if position["dir"] == "BUY":
                    if p <= position["sl"]:
                        pnl = (p - position["entry"]) * position["size"]
                        balance += pnl
                        trades.append({**position, "exit": p, "exit_idx": i,
                                       "pnl": round(pnl, 2), "result": "SL"})
                        position = None
                    elif p >= position["tp"]:
                        pnl = (p - position["entry"]) * position["size"]
                        balance += pnl
                        trades.append({**position, "exit": p, "exit_idx": i,
                                       "pnl": round(pnl, 2), "result": "TP"})
                        position = None
                elif position["dir"] == "SELL":
                    if p >= position["sl"]:
                        pnl = (position["entry"] - p) * position["size"]
                        balance += pnl
                        trades.append({**position, "exit": p, "exit_idx": i,
                                       "pnl": round(pnl, 2), "result": "SL"})
                        position = None
                    elif p <= position["tp"]:
                        pnl = (position["entry"] - p) * position["size"]
                        balance += pnl
                        trades.append({**position, "exit": p, "exit_idx": i,
                                       "pnl": round(pnl, 2), "result": "TP"})
                        position = None

            equity.append(balance)

            # signal generation
            if position:
                signals.append("HOLD")
                continue

            bull_score = 0
            if p > ef:       bull_score += 2
            if ef > es:      bull_score += 1
            if rsi < params["rsi_oversold"]:  bull_score += 3
            elif rsi < 60:   bull_score += 1
            if ml > ms:      bull_score += 2
            if news >= params["news_min"]:     bull_score += 2

            bear_score = 0
            if p < ef:       bear_score += 2
            if ef < es:      bear_score += 1
            if rsi > params["rsi_overbought"]: bear_score += 3
            elif rsi > 55:   bear_score += 1
            if ml < ms:      bear_score += 2
            if news <= params["news_max_bear"]: bear_score += 2

            sl_pct = params["sl_pct"] / 100
            tp_pct = params["tp_pct"] / 100
            size   = params["risk_per_trade"] / (p * sl_pct)

            if bull_score >= params["min_score"] and not params["short_only"]:
                sl = p * (1 - sl_pct)
                tp = p * (1 + tp_pct)
                position = {"dir": "BUY", "entry": p, "entry_idx": i,
                            "size": size, "sl": sl, "tp": tp,
                            "news": news, "rsi": rsi}
                signals.append("BUY")
            elif bear_score >= params["min_score"] and params["allow_short"]:
                sl = p * (1 + sl_pct)
                tp = p * (1 - tp_pct)
                position = {"dir": "SELL", "entry": p, "entry_idx": i,
                            "size": size, "sl": sl, "tp": tp,
                            "news": news, "rsi": rsi}
                signals.append("SELL")
            else:
                signals.append("NONE")

        # close open position at end
        if position:
            p = prices[-1]
            if position["dir"] == "BUY":
                pnl = (p - position["entry"]) * position["size"]
            else:
                pnl = (position["entry"] - p) * position["size"]
            balance += pnl
            trades.append({**position, "exit": p, "exit_idx": len(prices)-1,
                           "pnl": round(pnl, 2), "result": "EOD"})

        return {
            "prices": prices, "dates": dates, "equity": equity,
            "ema_fast": ema_fast, "ema_slow": ema_slow,
            "rsi": rsi_vals, "macd": macd_l, "macd_sig": macd_s,
            "news_scores": news_scores, "signals": signals,
            "trades": trades, "final_balance": balance,
            "initial_balance": params["initial_balance"],
        }

    def calc_metrics(self, result):
        if not result:
            return {}
        trades  = result["trades"]
        equity  = result["equity"]
        initial = result["initial_balance"]
        final   = result["final_balance"]

        if not trades:
            return {"total_trades": 0, "win_rate": 0, "total_pnl": 0,
                    "max_dd": 0, "sharpe": 0, "profit_factor": 0,
                    "avg_win": 0, "avg_loss": 0, "return_pct": 0}

        wins    = [t for t in trades if t["pnl"] > 0]
        losses  = [t for t in trades if t["pnl"] <= 0]
        gross_p = sum(t["pnl"] for t in wins)
        gross_l = abs(sum(t["pnl"] for t in losses))

        # max drawdown
        peak = equity[0]
        max_dd = 0
        for e in equity:
            if e > peak:
                peak = e
            dd = (peak - e) / peak * 100
            if dd > max_dd:
                max_dd = dd

        # Sharpe (simplified daily returns)
        eq_arr = equity[1:]
        if len(eq_arr) > 1:
            rets = [(eq_arr[i]-eq_arr[i-1])/eq_arr[i-1] for i in range(1, len(eq_arr))]
            mean_r = sum(rets)/len(rets)
            std_r  = (sum((r-mean_r)**2 for r in rets)/len(rets))**0.5
            sharpe = (mean_r/std_r * (252**0.5)) if std_r > 0 else 0
        else:
            sharpe = 0

        return {
            "total_trades": len(trades),
            "win_rate": round(len(wins)/len(trades)*100, 1) if trades else 0,
            "total_pnl": round(final - initial, 2),
            "return_pct": round((final-initial)/initial*100, 2),
            "max_dd": round(max_dd, 2),
            "sharpe": round(sharpe, 2),
            "profit_factor": round(gross_p/gross_l, 2) if gross_l > 0 else float("inf"),
            "avg_win": round(sum(t["pnl"] for t in wins)/len(wins), 2) if wins else 0,
            "avg_loss": round(sum(t["pnl"] for t in losses)/len(losses), 2) if losses else 0,
            "tp_count": sum(1 for t in trades if t["result"]=="TP"),
            "sl_count": sum(1 for t in trades if t["result"]=="SL"),
        }


# ─── MAIN APP ────────────────────────────────────────────────────────────────
class BacktestApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Gold & Silver Strategy Backtester")
        self.configure(bg=BG)
        self.geometry("1280x860")
        self.minsize(1100, 720)

        self.engine   = BacktestEngine()
        self.result   = None
        self.metrics  = None
        self._running = False

        self._build_ui()

    # ── UI ───────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # header
        hdr = tk.Frame(self, bg=BG2, height=48)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)
        tk.Label(hdr, text="  STRATEGY BACKTESTER  — Gold & Silver",
                 bg=BG2, fg=GOLD, font=("Segoe UI",13,"bold")).pack(side="left", padx=12, pady=10)
        tk.Label(hdr, text="News-aware · EMA · RSI · MACD",
                 bg=BG2, fg=MUTED, font=("Segoe UI",9)).pack(side="left", padx=4)

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=6)

        # LEFT — controls
        left = tk.Frame(body, bg=BG, width=270)
        left.pack(side="left", fill="y", padx=(0,6))
        left.pack_propagate(False)
        self._build_controls(left)

        # RIGHT — charts + results
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True)
        self._build_results_area(right)

    def _section(self, parent, title):
        outer = tk.Frame(parent, bg=BORDER, pady=1, padx=1)
        outer.pack(fill="x", pady=(0,5))
        inner = tk.Frame(outer, bg=BG2)
        inner.pack(fill="both")
        hf = tk.Frame(inner, bg=BG3)
        hf.pack(fill="x")
        tk.Label(hf, text=f"  {title}", bg=BG3, fg=MUTED,
                 font=("Segoe UI",8,"bold")).pack(side="left", pady=4)
        body = tk.Frame(inner, bg=BG2, padx=8, pady=6)
        body.pack(fill="x")
        return body

    def _param(self, parent, label, var, row_n):
        f = tk.Frame(parent, bg=BG2)
        f.pack(fill="x", pady=2)
        tk.Label(f, text=label, bg=BG2, fg=MUTED, font=("Segoe UI",8),
                 width=16, anchor="w").pack(side="left")
        e = tk.Entry(f, textvariable=var, bg=BG3, fg=WHITE, font=FONT_MD,
                     insertbackground=WHITE, relief="flat", width=8,
                     highlightthickness=1, highlightcolor=BORDER, highlightbackground=BORDER)
        e.pack(side="left")
        return e

    def _build_controls(self, parent):
        # Data section
        ds = self._section(parent, "DATA")
        self.v_ticker = tk.StringVar(value="GC=F")
        self.v_period = tk.StringVar(value="1y")
        self.v_interval = tk.StringVar(value="1d")

        f = tk.Frame(ds, bg=BG2)
        f.pack(fill="x", pady=2)
        tk.Label(f, text="Asset", bg=BG2, fg=MUTED, font=("Segoe UI",8), width=10, anchor="w").pack(side="left")
        ttk.Combobox(f, textvariable=self.v_ticker,
                     values=["GC=F (Gold)", "SI=F (Silver)", "GC=F", "SI=F"],
                     width=14, state="readonly").pack(side="left")

        f2 = tk.Frame(ds, bg=BG2)
        f2.pack(fill="x", pady=2)
        tk.Label(f2, text="Period", bg=BG2, fg=MUTED, font=("Segoe UI",8), width=10, anchor="w").pack(side="left")
        ttk.Combobox(f2, textvariable=self.v_period,
                     values=["3mo","6mo","1y","2y","5y"],
                     width=8, state="readonly").pack(side="left")

        f3 = tk.Frame(ds, bg=BG2)
        f3.pack(fill="x", pady=2)
        tk.Label(f3, text="Interval", bg=BG2, fg=MUTED, font=("Segoe UI",8), width=10, anchor="w").pack(side="left")
        ttk.Combobox(f3, textvariable=self.v_interval,
                     values=["1d","1h"],
                     width=8, state="readonly").pack(side="left")

        # Strategy params
        sp = self._section(parent, "STRATEGY PARAMS")
        self.v_ema_fast    = tk.StringVar(value="50")
        self.v_ema_slow    = tk.StringVar(value="100")
        self.v_rsi_p       = tk.StringVar(value="14")
        self.v_rsi_ob      = tk.StringVar(value="70")
        self.v_rsi_os      = tk.StringVar(value="35")
        self.v_min_score   = tk.StringVar(value="5")
        self.v_news_min    = tk.StringVar(value="6")
        self.v_news_bear   = tk.StringVar(value="4")
        self._param(sp, "EMA fast",      self.v_ema_fast,  0)
        self._param(sp, "EMA slow",      self.v_ema_slow,  1)
        self._param(sp, "RSI period",    self.v_rsi_p,     2)
        self._param(sp, "RSI overbought",self.v_rsi_ob,    3)
        self._param(sp, "RSI oversold",  self.v_rsi_os,    4)
        self._param(sp, "Min signal score", self.v_min_score, 5)
        self._param(sp, "News min (bull)", self.v_news_min, 6)
        self._param(sp, "News max (bear)", self.v_news_bear, 7)

        # Risk params
        rp = self._section(parent, "RISK MANAGEMENT")
        self.v_balance  = tk.StringVar(value="10000")
        self.v_risk_pt  = tk.StringVar(value="200")
        self.v_sl       = tk.StringVar(value="1.5")
        self.v_tp       = tk.StringVar(value="3.0")
        self.v_short    = tk.BooleanVar(value=False)
        self._param(rp, "Initial balance", self.v_balance, 0)
        self._param(rp, "Risk/trade ($)",  self.v_risk_pt, 1)
        self._param(rp, "Stop loss %",     self.v_sl,      2)
        self._param(rp, "Take profit %",   self.v_tp,      3)
        cf = tk.Frame(rp, bg=BG2)
        cf.pack(fill="x", pady=2)
        tk.Checkbutton(cf, text="Allow short selling", variable=self.v_short,
                       bg=BG2, fg=WHITE, selectcolor=BG3, activebackground=BG2,
                       font=("Segoe UI",8)).pack(anchor="w")

        # Run button
        tk.Button(parent, text="▶  RUN BACKTEST", bg=GOLD, fg="#000",
                  font=("Segoe UI",10,"bold"), relief="flat", cursor="hand2",
                  pady=10, command=self._run_backtest).pack(fill="x", padx=1, pady=(0,5))

        self.progress = ttk.Progressbar(parent, mode="determinate", maximum=100)
        self.progress.pack(fill="x", padx=1, pady=(0,5))

        self.lbl_status = tk.Label(parent, text="Ready — configure params and run",
                                    bg=BG, fg=MUTED, font=("Segoe UI",8), wraplength=250)
        self.lbl_status.pack(fill="x", padx=4)

        # Export
        tk.Button(parent, text="Export trades CSV", bg=BG3, fg=MUTED,
                  font=("Segoe UI",8), relief="flat", cursor="hand2",
                  command=self._export_csv).pack(fill="x", padx=1, pady=(8,0))

    def _build_results_area(self, parent):
        # metrics strip
        self.metric_frame = tk.Frame(parent, bg=BG)
        self.metric_frame.pack(fill="x", pady=(0,6))
        self._build_metric_cards()

        # tabs
        tab_strip = tk.Frame(parent, bg=BG2)
        tab_strip.pack(fill="x")
        self.active_tab = tk.StringVar(value="chart")
        for label, key in [("Price & Signals","chart"),("Equity Curve","equity"),
                            ("RSI & News","rsi"),("Trade List","trades")]:
            tk.Radiobutton(tab_strip, text=label, variable=self.active_tab, value=key,
                           bg=BG2, fg=WHITE, selectcolor=BG3, activebackground=BG2,
                           font=("Segoe UI",9), indicatoron=False,
                           relief="flat", padx=12, pady=6,
                           command=self._switch_tab).pack(side="left")

        self.tab_container = tk.Frame(parent, bg=BG2)
        self.tab_container.pack(fill="both", expand=True, pady=(2,0))

        # placeholder
        tk.Label(self.tab_container, text="Run a backtest to see results",
                 bg=BG2, fg=MUTED, font=("Segoe UI",13)).pack(expand=True)

    def _build_metric_cards(self):
        for w in self.metric_frame.winfo_children():
            w.destroy()
        metrics = [
            ("Total return", "—", WHITE),
            ("Win rate",     "—", WHITE),
            ("Trades",       "—", WHITE),
            ("Profit factor","—", WHITE),
            ("Max drawdown", "—", WHITE),
            ("Sharpe ratio", "—", WHITE),
            ("Avg win",      "—", GREEN),
            ("Avg loss",     "—", RED),
        ]
        if self.metrics:
            m = self.metrics
            metrics = [
                ("Total return",  f"{m['return_pct']:+.1f}%",
                 GREEN if m['return_pct']>0 else RED),
                ("Win rate",      f"{m['win_rate']}%",
                 GREEN if m['win_rate']>55 else AMBER),
                ("Trades",        str(m['total_trades']), WHITE),
                ("Profit factor", str(m['profit_factor']),
                 GREEN if m['profit_factor']>1.5 else AMBER),
                ("Max drawdown",  f"{m['max_dd']:.1f}%",
                 GREEN if m['max_dd']<10 else RED),
                ("Sharpe ratio",  f"{m['sharpe']:.2f}",
                 GREEN if m['sharpe']>1 else AMBER),
                ("Avg win",       f"${m['avg_win']:.0f}", GREEN),
                ("Avg loss",      f"${m['avg_loss']:.0f}", RED),
            ]
        for label, val, color in metrics:
            f = tk.Frame(self.metric_frame, bg=BG3, padx=10, pady=6)
            f.pack(side="left", fill="x", expand=True, padx=2)
            tk.Label(f, text=label, bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack()
            tk.Label(f, text=val, bg=BG3, fg=color, font=("Segoe UI",11,"bold")).pack()

    # ── BACKTEST RUN ─────────────────────────────────────────────────────────
    def _run_backtest(self):
        if self._running:
            return
        self._running = True
        self.lbl_status.config(text="Loading data...", fg=AMBER)
        self.progress["value"] = 0
        threading.Thread(target=self._run_thread, daemon=True).start()

    def _run_thread(self):
        try:
            ticker = self.v_ticker.get().split()[0]
            ok, msg = self.engine.load_data(
                ticker, self.v_period.get(), self.v_interval.get())
            self.after(0, lambda: self.lbl_status.config(text=msg))

            params = {
                "ema_fast":      int(self.v_ema_fast.get()),
                "ema_slow":      int(self.v_ema_slow.get()),
                "rsi_period":    int(self.v_rsi_p.get()),
                "rsi_overbought":float(self.v_rsi_ob.get()),
                "rsi_oversold":  float(self.v_rsi_os.get()),
                "min_score":     int(self.v_min_score.get()),
                "news_min":      float(self.v_news_min.get()),
                "news_max_bear": float(self.v_news_bear.get()),
                "initial_balance": float(self.v_balance.get()),
                "risk_per_trade":  float(self.v_risk_pt.get()),
                "sl_pct":        float(self.v_sl.get()),
                "tp_pct":        float(self.v_tp.get()),
                "allow_short":   self.v_short.get(),
                "short_only":    False,
            }

            def prog(v):
                self.after(0, lambda: self.progress.configure(value=v*100))

            self.after(0, lambda: self.lbl_status.config(text="Running backtest..."))
            self.result  = self.engine.run(params, prog)
            self.metrics = self.engine.calc_metrics(self.result)

            self.after(0, self._on_complete)
        except Exception as e:
            self.after(0, lambda: self.lbl_status.config(
                text=f"Error: {e}", fg=RED))
        finally:
            self._running = False

    def _on_complete(self):
        self.progress["value"] = 100
        m = self.metrics
        self.lbl_status.config(
            text=f"Done! {m['total_trades']} trades · {m['win_rate']}% win rate · "
                 f"Return: {m['return_pct']:+.1f}%",
            fg=GREEN if m.get("return_pct",0)>0 else RED)
        self._build_metric_cards()
        self._switch_tab()

    def _switch_tab(self):
        for w in self.tab_container.winfo_children():
            w.destroy()
        tab = self.active_tab.get()
        if tab == "chart":   self._draw_price_chart()
        elif tab == "equity": self._draw_equity_chart()
        elif tab == "rsi":   self._draw_rsi_news_chart()
        elif tab == "trades": self._draw_trade_list()

    # ── CHARTS ───────────────────────────────────────────────────────────────
    def _mpl_frame(self, fig):
        canvas = FigureCanvasTkAgg(fig, master=self.tab_container)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)

    def _draw_price_chart(self):
        if not self.result or not MPL_OK:
            tk.Label(self.tab_container, text="No data yet" if not self.result else "matplotlib not available",
                     bg=BG2, fg=MUTED, font=FONT_MD).pack(expand=True)
            return
        r = self.result
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10,6), gridspec_kw={"height_ratios":[3,1]})
        fig.patch.set_facecolor("#16161e")
        for ax in [ax1, ax2]:
            ax.set_facecolor("#1e1e2a")
            ax.tick_params(colors=MUTED, labelsize=7)
            ax.spines[:].set_color(BORDER)

        xs = list(range(len(r["prices"])))
        ax1.plot(xs, r["prices"], color=GOLD, lw=1.2, label="Price")
        ef = [v for v in r["ema_fast"] if v is not None]
        es = [v for v in r["ema_slow"] if v is not None]
        start_f = len(r["prices"]) - len(ef)
        start_s = len(r["prices"]) - len(es)
        ax1.plot(xs[start_f:], ef, color=BLUE, lw=0.9, label=f"EMA {self.v_ema_fast.get()}", linestyle="--")
        ax1.plot(xs[start_s:], es, color=AMBER, lw=0.9, label=f"EMA {self.v_ema_slow.get()}", linestyle="--")

        # trade markers
        for t in r["trades"]:
            ei = t["entry_idx"]
            xi = t["exit_idx"]
            if t["dir"] == "BUY":
                ax1.scatter(ei, r["prices"][ei], marker="^", color=GREEN, s=60, zorder=5)
                ax1.scatter(xi, r["prices"][xi],
                            marker="v", color=GREEN if t["pnl"]>0 else RED, s=60, zorder=5)
            else:
                ax1.scatter(ei, r["prices"][ei], marker="v", color=RED, s=60, zorder=5)
                ax1.scatter(xi, r["prices"][xi],
                            marker="^", color=GREEN if t["pnl"]>0 else RED, s=60, zorder=5)

        ax1.set_ylabel("Price", color=WHITE, fontsize=8)
        ax1.legend(facecolor=BG3, edgecolor=BORDER, labelcolor=WHITE, fontsize=7)
        ax1.set_title("Price Chart with Entry/Exit Signals", color=WHITE, fontsize=9, pad=6)

        # MACD
        macd = [v for v in r["macd"] if v is not None]
        msig = [v for v in r["macd_sig"] if v is not None]
        ms   = min(len(macd), len(msig))
        xs2  = xs[-ms:]
        ax2.plot(xs2, macd[-ms:], color=BLUE, lw=1, label="MACD")
        ax2.plot(xs2, msig[-ms:], color=AMBER, lw=0.8, label="Signal", linestyle="--")
        ax2.axhline(0, color=BORDER, lw=0.8)
        hist = [m-s for m,s in zip(macd[-ms:], msig[-ms:])]
        colors_h = [GREEN if h>0 else RED for h in hist]
        ax2.bar(xs2, hist, color=colors_h, alpha=0.6, width=1)
        ax2.set_ylabel("MACD", color=WHITE, fontsize=8)
        ax2.legend(facecolor=BG3, edgecolor=BORDER, labelcolor=WHITE, fontsize=7)
        fig.tight_layout(pad=1.2)
        self._mpl_frame(fig)

    def _draw_equity_chart(self):
        if not self.result or not MPL_OK:
            tk.Label(self.tab_container, text="No data", bg=BG2, fg=MUTED).pack(expand=True)
            return
        r = self.result
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10,6), gridspec_kw={"height_ratios":[2,1]})
        fig.patch.set_facecolor("#16161e")
        for ax in [ax1, ax2]:
            ax.set_facecolor("#1e1e2a")
            ax.tick_params(colors=MUTED, labelsize=7)
            ax.spines[:].set_color(BORDER)

        eq = r["equity"]
        xs = list(range(len(eq)))
        ax1.plot(xs, eq, color=GREEN, lw=1.5, label="Equity")
        ax1.axhline(eq[0], color=MUTED, lw=0.8, linestyle="--")
        ax1.fill_between(xs, eq[0], eq,
                         where=[e>eq[0] for e in eq], alpha=0.2, color=GREEN)
        ax1.fill_between(xs, eq[0], eq,
                         where=[e<=eq[0] for e in eq], alpha=0.2, color=RED)
        ax1.set_title("Equity Curve", color=WHITE, fontsize=9)
        ax1.set_ylabel("Balance ($)", color=WHITE, fontsize=8)

        # drawdown
        peak = eq[0]
        dd   = []
        for e in eq:
            if e > peak: peak = e
            dd.append((peak - e) / peak * 100)
        ax2.fill_between(xs, dd, 0, color=RED, alpha=0.5)
        ax2.plot(xs, dd, color=RED, lw=0.8)
        ax2.set_ylabel("Drawdown %", color=WHITE, fontsize=8)
        ax2.invert_yaxis()
        ax2.set_title("Drawdown", color=WHITE, fontsize=8)
        fig.tight_layout(pad=1.2)
        self._mpl_frame(fig)

    def _draw_rsi_news_chart(self):
        if not self.result or not MPL_OK:
            tk.Label(self.tab_container, text="No data", bg=BG2, fg=MUTED).pack(expand=True)
            return
        r = self.result
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10,7),
                                              gridspec_kw={"height_ratios":[2,1,1]})
        fig.patch.set_facecolor("#16161e")
        for ax in [ax1, ax2, ax3]:
            ax.set_facecolor("#1e1e2a")
            ax.tick_params(colors=MUTED, labelsize=7)
            ax.spines[:].set_color(BORDER)

        xs = list(range(len(r["prices"])))
        ax1.plot(xs, r["prices"], color=GOLD, lw=1.2)
        ax1.set_ylabel("Price", color=WHITE, fontsize=8)
        ax1.set_title("Price", color=WHITE, fontsize=9)

        rsi = r["rsi"]
        xs_rsi = [i for i, v in enumerate(rsi) if v is not None]
        rsi_v  = [v for v in rsi if v is not None]
        ax2.plot(xs_rsi, rsi_v, color=PURPLE if True else BLUE, lw=1.2)
        ax2.axhline(70, color=RED, lw=0.8, linestyle="--")
        ax2.axhline(30, color=GREEN, lw=0.8, linestyle="--")
        ax2.axhline(50, color=BORDER, lw=0.5)
        ax2.fill_between(xs_rsi, 70, rsi_v, where=[v>70 for v in rsi_v],
                         color=RED, alpha=0.3)
        ax2.fill_between(xs_rsi, 30, rsi_v, where=[v<30 for v in rsi_v],
                         color=GREEN, alpha=0.3)
        ax2.set_ylim(0, 100)
        ax2.set_ylabel("RSI", color=WHITE, fontsize=8)

        news = r["news_scores"]
        colors_n = [GREEN if n>=6 else RED if n<=4 else AMBER for n in news]
        ax3.bar(xs[:len(news)], news, color=colors_n, width=1)
        ax3.axhline(6, color=GREEN, lw=0.8, linestyle="--")
        ax3.axhline(4, color=RED, lw=0.8, linestyle="--")
        ax3.set_ylim(0, 10)
        ax3.set_ylabel("News score", color=WHITE, fontsize=8)
        ax3.set_title("RSI + News Sentiment", color=WHITE, fontsize=9)
        fig.tight_layout(pad=1.0)
        self._mpl_frame(fig)

    def _draw_trade_list(self):
        if not self.result:
            tk.Label(self.tab_container, text="No trades", bg=BG2, fg=MUTED).pack(expand=True)
            return
        frame = tk.Frame(self.tab_container, bg=BG2)
        frame.pack(fill="both", expand=True)

        cols = ["#","Dir","Entry","Exit","P&L","Result","RSI@entry","News@entry"]
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=20)
        style = ttk.Style()
        style.theme_use("default")
        style.configure("Treeview", background=BG3, foreground=WHITE,
                        fieldbackground=BG3, rowheight=22, font=FONT_SM)
        style.configure("Treeview.Heading", background=BG2, foreground=MUTED,
                        font=("Segoe UI",8,"bold"))

        widths = [40,50,80,80,80,70,90,90]
        for c, w in zip(cols, widths):
            tree.heading(c, text=c)
            tree.column(c, width=w, anchor="center")

        tree.tag_configure("win",  background="#0e1f13")
        tree.tag_configure("loss", background="#1f0e0e")

        for t in self.result["trades"]:
            tag = "win" if t["pnl"]>0 else "loss"
            tree.insert("", "end", values=(
                t.get("entry_idx",0), t["dir"],
                f"{t['entry']:.2f}", f"{t['exit']:.2f}",
                f"${t['pnl']:+.2f}", t["result"],
                f"{t.get('rsi',0):.1f}", f"{t.get('news',0):.1f}"
            ), tags=(tag,))

        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=vsb.set)
        tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    def _export_csv(self):
        if not self.result or not self.result["trades"]:
            messagebox.showinfo("Export", "No trades to export. Run a backtest first.")
            return
        path = filedialog.asksaveasfilename(
            defaultextension=".csv", filetypes=[("CSV","*.csv")],
            initialfile="backtest_trades.csv")
        if not path:
            return
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["#","Direction","Entry","Exit","P&L","Result","RSI","News"])
            for t in self.result["trades"]:
                w.writerow([t.get("entry_idx"), t["dir"],
                             t["entry"], t["exit"], t["pnl"],
                             t["result"], round(t.get("rsi",0),1),
                             round(t.get("news",0),1)])
        messagebox.showinfo("Export", f"Exported {len(self.result['trades'])} trades to:\n{path}")


if __name__ == "__main__":
    app = BacktestApp()
    app.mainloop()
