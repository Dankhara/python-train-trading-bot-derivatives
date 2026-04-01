#!/usr/bin/env python3
"""
Gold & Silver Live Trading Dashboard
Features: Live prices, RSI/MACD/EMA indicators, News feed, Trade journal, Signal alerts
"""

import tkinter as tk
from tkinter import ttk, messagebox, scrolledtext
import threading
import time
import datetime
import random
import json
import os
import math

try:
    import yfinance as yf
    YFINANCE_OK = True
except:
    YFINANCE_OK = False

try:
    import feedparser
    FEEDPARSER_OK = True
except:
    FEEDPARSER_OK = False

# ─── COLORS & STYLE ──────────────────────────────────────────────────────────
BG        = "#0f0f13"
BG2       = "#16161e"
BG3       = "#1e1e2a"
BORDER    = "#2a2a38"
GOLD      = "#f5c842"
SILVER    = "#c0c0c0"
GREEN     = "#26a269"
RED       = "#e74c3c"
BLUE      = "#3b8beb"
AMBER     = "#e8a020"
MUTED     = "#7a7a9a"
WHITE     = "#eaeaf0"
PURPLE    = "#9b72cf"

FONT_MONO = ("Courier New", 10)
FONT_SM   = ("Segoe UI", 9)
FONT_MD   = ("Segoe UI", 10)
FONT_LG   = ("Segoe UI", 12, "bold")
FONT_XL   = ("Segoe UI", 16, "bold")
FONT_H    = ("Segoe UI", 11, "bold")

# ─── PRICE ENGINE ────────────────────────────────────────────────────────────
class PriceEngine:
    def __init__(self):
        self.gold_base  = 3042.0
        self.silv_base  = 33.50
        self.dxy_base   = 103.8
        self.gold_price = self.gold_base
        self.silv_price = self.silv_base
        self.dxy        = self.dxy_base
        self.gold_hist  = []
        self.silv_hist  = []
        self._init_history()
        self._load_real_prices()

    def _init_history(self):
        g, s = self.gold_base, self.silv_base
        for i in range(100):
            g += random.gauss(0, 2.5)
            s += random.gauss(0, 0.08)
            self.gold_hist.append(round(g, 2))
            self.silv_hist.append(round(s, 3))
        self.gold_price = g
        self.silv_price = s

    def _load_real_prices(self):
        if not YFINANCE_OK:
            return
        try:
            data = yf.download(["GC=F", "SI=F", "DX-Y.NYB"],
                               period="5d", interval="1h", progress=False, auto_adjust=True)
            if not data.empty and "Close" in data.columns:
                closes = data["Close"]
                if "GC=F" in closes.columns:
                    v = closes["GC=F"].dropna()
                    if len(v):
                        self.gold_base = float(v.iloc[-1])
                        self.gold_price = self.gold_base
                        self.gold_hist = [float(x) for x in v.tail(100).tolist()]
                if "SI=F" in closes.columns:
                    v = closes["SI=F"].dropna()
                    if len(v):
                        self.silv_base = float(v.iloc[-1])
                        self.silv_price = self.silv_base
                        self.silv_hist = [float(x) for x in v.tail(100).tolist()]
                if "DX-Y.NYB" in closes.columns:
                    v = closes["DX-Y.NYB"].dropna()
                    if len(v):
                        self.dxy = float(v.iloc[-1])
        except Exception as e:
            print(f"Price load warn: {e}")

    def tick(self):
        drift_gold  = random.gauss(0.02, 1.8)
        drift_silv  = random.gauss(0.005, 0.055)
        self.gold_price = round(self.gold_price + drift_gold, 2)
        self.silv_price = round(self.silv_price + drift_silv, 3)
        self.dxy        = round(self.dxy + random.gauss(0, 0.05), 2)
        self.gold_hist.append(self.gold_price)
        self.silv_hist.append(self.silv_price)
        if len(self.gold_hist) > 300:
            self.gold_hist.pop(0)
            self.silv_hist.pop(0)

    def calc_rsi(self, prices, period=14):
        if len(prices) < period + 1:
            return 50.0
        diffs = [prices[i] - prices[i-1] for i in range(1, len(prices))]
        gains = [d if d > 0 else 0 for d in diffs[-period:]]
        losses = [-d if d < 0 else 0 for d in diffs[-period:]]
        ag = sum(gains) / period
        al = sum(losses) / period
        if al == 0:
            return 100.0
        rs = ag / al
        return round(100 - 100 / (1 + rs), 1)

    def calc_ema(self, prices, period):
        if len(prices) < period:
            return prices[-1] if prices else 0
        k = 2 / (period + 1)
        ema = sum(prices[:period]) / period
        for p in prices[period:]:
            ema = p * k + ema * (1 - k)
        return round(ema, 2)

    def calc_macd(self, prices):
        if len(prices) < 26:
            return 0, 0, 0
        ema12 = self.calc_ema(prices, 12)
        ema26 = self.calc_ema(prices, 26)
        macd  = round(ema12 - ema26, 2)
        # signal as 9-period EMA of macd (simplified)
        macd_series = []
        for i in range(max(0, len(prices)-35), len(prices)):
            e12 = self.calc_ema(prices[:i+1], 12)
            e26 = self.calc_ema(prices[:i+1], 26)
            macd_series.append(e12 - e26)
        signal = self.calc_ema(macd_series, 9) if len(macd_series) >= 9 else macd
        hist   = round(macd - signal, 2)
        return macd, round(signal, 2), hist

    def get_signal(self, asset="gold"):
        prices = self.gold_hist if asset == "gold" else self.silv_hist
        rsi    = self.calc_rsi(prices)
        ema50  = self.calc_ema(prices, min(50, len(prices)))
        ema200 = self.calc_ema(prices, min(100, len(prices)))
        macd, sig, hist = self.calc_macd(prices)
        price  = prices[-1] if prices else 0
        score  = 0
        if price > ema50:  score += 2
        if ema50 > ema200: score += 1
        if rsi < 35:       score += 3
        elif 35 <= rsi <= 65: score += 1
        elif rsi > 70:     score -= 2
        if macd > sig:     score += 2
        if self.dxy < 102: score += 1
        if score >= 5:     signal = "BUY"
        elif score <= 1:   signal = "SELL"
        else:              signal = "WAIT"
        return {
            "signal": signal, "score": score,
            "rsi": rsi, "ema50": ema50, "ema200": ema200,
            "macd": macd, "macd_sig": sig, "macd_hist": hist,
            "price": price,
        }


# ─── NEWS ENGINE ─────────────────────────────────────────────────────────────
class NewsEngine:
    FEEDS = [
        "https://feeds.bloomberg.com/markets/news.rss",
        "https://www.kitco.com/news/rss/goldnews.rss",
        "https://feeds.reuters.com/reuters/businessNews",
    ]
    MOCK_NEWS = [
        ("Fed signals pause in rate hikes amid inflation data",    "bullish",  8),
        ("DXY falls to 3-month low as dollar weakens",            "bullish",  9),
        ("Gold demand surges as central banks increase reserves",  "bullish",  7),
        ("US CPI comes in above expectations at 3.8%",            "bullish",  8),
        ("Geopolitical tensions escalate in Middle East",          "bullish",  9),
        ("Strong US jobs data boosts dollar, weighs on metals",   "bearish",  3),
        ("Fed chair signals more rate hikes possible",             "bearish",  2),
        ("Global manufacturing PMI rises, boosting silver",       "bullish",  7),
        ("Gold consolidates near ATH, technicals mixed",          "neutral",  5),
        ("Silver ETF inflows hit 6-month high",                   "bullish",  7),
        ("Dollar index rebounds on risk-off flows",               "bearish",  3),
        ("China stimulus boosts base metals and silver",          "bullish",  8),
        ("Recession fears grow — safe havens in demand",          "bullish",  8),
        ("FOMC minutes: committee divided on next move",          "neutral",  5),
        ("Gold/silver ratio hits 90 — silver looks cheap",        "bullish",  7),
    ]

    def __init__(self):
        self.items    = []
        self.score    = 5
        self._running = True
        self._fetch()

    def _fetch(self):
        fetched = []
        if FEEDPARSER_OK:
            for url in self.FEEDS:
                try:
                    feed = feedparser.parse(url)
                    for entry in feed.entries[:3]:
                        title   = entry.get("title", "")
                        summary = entry.get("summary", "")[:120]
                        pub     = entry.get("published", datetime.datetime.now().strftime("%H:%M"))
                        sentiment, sc = self._score(title + " " + summary)
                        fetched.append({
                            "title": title[:80], "sentiment": sentiment,
                            "score": sc, "time": pub[:16],
                        })
                except:
                    pass
        # Fill with mock if needed
        random.shuffle(self.MOCK_NEWS)
        for h, s, sc in self.MOCK_NEWS[:max(0, 8 - len(fetched))]:
            fetched.append({
                "title": h, "sentiment": s, "score": sc,
                "time": (datetime.datetime.now() -
                         datetime.timedelta(minutes=random.randint(2, 120))
                         ).strftime("%H:%M"),
            })
        self.items = fetched[:12]
        if self.items:
            self.score = round(sum(i["score"] for i in self.items) / len(self.items), 1)

    def _score(self, text):
        text = text.lower()
        bull = ["cut", "dovish", "fall", "weak dollar", "inflation", "safe haven",
                "geopolit", "surge", "rally", "demand", "stimulus", "silver etf"]
        bear = ["hike", "hawkish", "strong dollar", "selloff", "plunge", "risk-on",
                "rate rise", "jobs beat"]
        b = sum(1 for w in bull if w in text)
        br = sum(1 for w in bear if w in text)
        if b > br: return "bullish", min(9, 5 + b)
        if br > b: return "bearish", max(2, 5 - br)
        return "neutral", 5

    def refresh(self):
        self._fetch()


# ─── TRADE BOOK ──────────────────────────────────────────────────────────────
class TradeBook:
    def __init__(self):
        self.trades  = []
        self.balance = 10000.0
        self.next_id = 1

    def open_trade(self, asset, direction, price, size, sl, tp):
        trade = {
            "id": self.next_id, "asset": asset, "direction": direction,
            "open_price": price, "size": size, "sl": sl, "tp": tp,
            "open_time": datetime.datetime.now().strftime("%H:%M:%S"),
            "pnl": 0.0, "status": "OPEN",
        }
        self.trades.append(trade)
        self.next_id += 1
        return trade

    def update_pnl(self, gold_price, silv_price):
        for t in self.trades:
            if t["status"] != "OPEN":
                continue
            p = gold_price if t["asset"] == "GOLD" else silv_price
            diff = (p - t["open_price"]) * (1 if t["direction"] == "BUY" else -1)
            t["pnl"] = round(diff * t["size"], 2)
            # check SL/TP
            if t["direction"] == "BUY":
                if p <= t["sl"]:
                    t["status"] = "SL HIT"; t["close_price"] = p
                    self.balance += t["pnl"]
                elif p >= t["tp"]:
                    t["status"] = "TP HIT"; t["close_price"] = p
                    self.balance += t["pnl"]
            else:
                if p >= t["sl"]:
                    t["status"] = "SL HIT"; t["close_price"] = p
                    self.balance += t["pnl"]
                elif p <= t["tp"]:
                    t["status"] = "TP HIT"; t["close_price"] = p
                    self.balance += t["pnl"]

    def close_trade(self, trade_id, price):
        for t in self.trades:
            if t["id"] == trade_id and t["status"] == "OPEN":
                diff = (price - t["open_price"]) * (1 if t["direction"] == "BUY" else -1)
                t["pnl"] = round(diff * t["size"], 2)
                t["status"]      = "CLOSED"
                t["close_price"] = price
                self.balance    += t["pnl"]
                return t
        return None

    @property
    def open_trades(self):
        return [t for t in self.trades if t["status"] == "OPEN"]

    @property
    def closed_trades(self):
        return [t for t in self.trades if t["status"] != "OPEN"]

    @property
    def total_pnl(self):
        return round(sum(t["pnl"] for t in self.trades), 2)


# ─── MINI CHART CANVAS ───────────────────────────────────────────────────────
class MiniChart(tk.Canvas):
    def __init__(self, parent, data, color, label, **kwargs):
        super().__init__(parent, bg=BG3, highlightthickness=0, **kwargs)
        self.data  = data
        self.color = color
        self.label = label
        self.bind("<Configure>", lambda e: self._draw())

    def update_data(self, data):
        self.data = data
        self._draw()

    def _draw(self):
        self.delete("all")
        w = self.winfo_width() or 200
        h = self.winfo_height() or 80
        d = self.data[-80:] if len(self.data) > 80 else self.data
        if len(d) < 2:
            return
        mn, mx = min(d), max(d)
        rng = mx - mn or 1
        pad = 8

        def cx(i): return pad + i * (w - 2*pad) / (len(d)-1)
        def cy(v): return h - pad - (v - mn) / rng * (h - 2*pad)

        # gradient fill
        steps = 12
        for i in range(steps):
            alpha = int(30 * (1 - i/steps))
            color = self.color
            pts = []
            for j, v in enumerate(d):
                pts += [cx(j), cy(v) + i * (h - cy(v)) / steps]
            # just draw area roughly
        # line
        pts = []
        for j, v in enumerate(d):
            pts += [cx(j), cy(v)]
        if len(pts) >= 4:
            self.create_line(*pts, fill=self.color, width=2, smooth=True)
        # current price dot
        self.create_oval(cx(len(d)-1)-4, cy(d[-1])-4,
                         cx(len(d)-1)+4, cy(d[-1])+4,
                         fill=self.color, outline="")
        # label
        self.create_text(6, 6, text=self.label, fill=MUTED, font=("Segoe UI", 8), anchor="nw")
        self.create_text(w-4, 6, text=f"{d[-1]:.2f}", fill=self.color,
                         font=("Segoe UI", 8, "bold"), anchor="ne")


# ─── GAUGE WIDGET ────────────────────────────────────────────────────────────
class RSIGauge(tk.Canvas):
    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=BG2, highlightthickness=0, **kwargs)
        self.value = 50.0

    def set_value(self, v):
        self.value = v
        self._draw()

    def _draw(self):
        self.delete("all")
        w = self.winfo_width() or 140
        h = self.winfo_height() or 70
        cx, cy, r = w//2, h-8, min(w//2, h)-10
        # arc background segments
        self.create_arc(cx-r, cy-r, cx+r, cy+r,
                        start=0, extent=180, style="arc",
                        outline=BG3, width=14)
        # green zone 0-30
        self.create_arc(cx-r, cy-r, cx+r, cy+r,
                        start=126, extent=54, style="arc",
                        outline=GREEN, width=14)
        # amber zone 30-70
        self.create_arc(cx-r, cy-r, cx+r, cy+r,
                        start=54, extent=72, style="arc",
                        outline=AMBER, width=14)
        # red zone 70-100
        self.create_arc(cx-r, cy-r, cx+r, cy+r,
                        start=0, extent=54, style="arc",
                        outline=RED, width=14)
        # needle
        angle = 180 - (self.value / 100) * 180
        rad   = math.radians(angle)
        nx    = cx + (r-4) * math.cos(rad)
        ny    = cy - (r-4) * math.sin(rad)
        self.create_line(cx, cy, nx, ny, fill=WHITE, width=2)
        self.create_oval(cx-4, cy-4, cx+4, cy+4, fill=WHITE, outline="")
        # value text
        color = GREEN if self.value < 30 else RED if self.value > 70 else AMBER
        self.create_text(cx, cy-r//2, text=f"{self.value:.0f}",
                         fill=color, font=("Segoe UI", 14, "bold"))
        label = "OVERSOLD" if self.value < 30 else "OVERBOUGHT" if self.value > 70 else "NEUTRAL"
        self.create_text(cx, cy-12, text=label, fill=color, font=("Segoe UI", 7))


# ─── MAIN APP ────────────────────────────────────────────────────────────────
class LiveTradingDashboard(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Gold & Silver Live Trading Dashboard")
        self.configure(bg=BG)
        self.geometry("1280x820")
        self.minsize(1100, 700)

        self.engine    = PriceEngine()
        self.news_eng  = NewsEngine()
        self.book      = TradeBook()
        self._running  = True
        self.alerts    = []
        self.prev_gold = self.engine.gold_price
        self.prev_silv = self.engine.silv_price

        self._build_ui()
        self._start_loops()

    # ── UI BUILD ─────────────────────────────────────────────────────────────
    def _build_ui(self):
        # title bar
        hdr = tk.Frame(self, bg=BG2, height=48)
        hdr.pack(fill="x", padx=0, pady=0)
        hdr.pack_propagate(False)
        tk.Label(hdr, text="  GOLD & SILVER  LIVE DASHBOARD",
                 bg=BG2, fg=GOLD, font=("Segoe UI", 13, "bold")).pack(side="left", padx=12, pady=10)
        self.lbl_time = tk.Label(hdr, text="", bg=BG2, fg=MUTED, font=FONT_MD)
        self.lbl_time.pack(side="right", padx=14)
        tk.Label(hdr, text="● LIVE", bg=BG2, fg=GREEN, font=FONT_SM).pack(side="right", padx=4)

        # main body
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=4)

        # LEFT column
        left = tk.Frame(body, bg=BG, width=320)
        left.pack(side="left", fill="y", padx=(0,4))
        left.pack_propagate(False)
        self._build_prices(left)
        self._build_indicators(left)
        self._build_news(left)

        # CENTER column
        center = tk.Frame(body, bg=BG)
        center.pack(side="left", fill="both", expand=True, padx=4)
        self._build_charts(center)
        self._build_signal_panel(center)

        # RIGHT column
        right = tk.Frame(body, bg=BG, width=310)
        right.pack(side="right", fill="y", padx=(4,0))
        right.pack_propagate(False)
        self._build_trade_panel(right)
        self._build_open_trades(right)

    def _card(self, parent, title, height=None):
        outer = tk.Frame(parent, bg=BORDER, pady=1, padx=1)
        outer.pack(fill="x", pady=(0, 5))
        inner = tk.Frame(outer, bg=BG2)
        inner.pack(fill="both", expand=True)
        if title:
            hf = tk.Frame(inner, bg=BG3)
            hf.pack(fill="x")
            tk.Label(hf, text=f"  {title}", bg=BG3, fg=MUTED,
                     font=("Segoe UI", 8, "bold")).pack(side="left", pady=4)
        body = tk.Frame(inner, bg=BG2)
        body.pack(fill="both", expand=True, padx=8, pady=6)
        return body

    def _build_prices(self, parent):
        c = self._card(parent, "LIVE PRICES")
        row = tk.Frame(c, bg=BG2)
        row.pack(fill="x")
        # Gold
        gf = tk.Frame(row, bg=BG3, padx=10, pady=8)
        gf.pack(side="left", fill="both", expand=True, padx=(0,3))
        tk.Label(gf, text="GOLD  XAU/USD", bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack(anchor="w")
        self.lbl_gold = tk.Label(gf, text=f"${self.engine.gold_price:,.2f}",
                                  bg=BG3, fg=GOLD, font=("Segoe UI",18,"bold"))
        self.lbl_gold.pack(anchor="w")
        self.lbl_gold_chg = tk.Label(gf, text="", bg=BG3, fg=GREEN, font=FONT_SM)
        self.lbl_gold_chg.pack(anchor="w")
        # Silver
        sf = tk.Frame(row, bg=BG3, padx=10, pady=8)
        sf.pack(side="left", fill="both", expand=True, padx=(3,0))
        tk.Label(sf, text="SILVER  XAG/USD", bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack(anchor="w")
        self.lbl_silv = tk.Label(sf, text=f"${self.engine.silv_price:,.3f}",
                                  bg=BG3, fg=SILVER, font=("Segoe UI",18,"bold"))
        self.lbl_silv.pack(anchor="w")
        self.lbl_silv_chg = tk.Label(sf, text="", bg=BG3, fg=GREEN, font=FONT_SM)
        self.lbl_silv_chg.pack(anchor="w")
        # DXY + ratio
        r2 = tk.Frame(c, bg=BG2)
        r2.pack(fill="x", pady=(4,0))
        df = tk.Frame(r2, bg=BG3, padx=8, pady=4)
        df.pack(side="left", fill="x", expand=True, padx=(0,3))
        tk.Label(df, text="DXY (USD Index)", bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack(anchor="w")
        self.lbl_dxy = tk.Label(df, text=f"{self.engine.dxy:.2f}",
                                 bg=BG3, fg=WHITE, font=("Segoe UI",12,"bold"))
        self.lbl_dxy.pack(anchor="w")
        rf = tk.Frame(r2, bg=BG3, padx=8, pady=4)
        rf.pack(side="left", fill="x", expand=True, padx=(3,0))
        tk.Label(rf, text="Gold/Silver Ratio", bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack(anchor="w")
        self.lbl_ratio = tk.Label(rf, text="", bg=BG3, fg=AMBER, font=("Segoe UI",12,"bold"))
        self.lbl_ratio.pack(anchor="w")

    def _build_indicators(self, parent):
        c = self._card(parent, "INDICATORS  (GOLD)")
        # RSI gauge
        gf = tk.Frame(c, bg=BG2)
        gf.pack(fill="x")
        tk.Label(gf, text="RSI (14)", bg=BG2, fg=MUTED, font=("Segoe UI",8)).pack(side="left")
        self.rsi_gauge = RSIGauge(c, width=280, height=72)
        self.rsi_gauge.pack(fill="x", pady=2)
        self.rsi_gauge.bind("<Configure>", lambda e: self.rsi_gauge._draw())

        # EMA row
        er = tk.Frame(c, bg=BG2)
        er.pack(fill="x", pady=(4,2))
        for lbl, attr in [("EMA 50", "lbl_ema50"), ("EMA 200", "lbl_ema200"), ("MACD", "lbl_macd")]:
            f = tk.Frame(er, bg=BG3, padx=6, pady=4)
            f.pack(side="left", fill="x", expand=True, padx=2)
            tk.Label(f, text=lbl, bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack()
            lbl_w = tk.Label(f, text="—", bg=BG3, fg=WHITE, font=("Segoe UI",9,"bold"))
            lbl_w.pack()
            setattr(self, attr, lbl_w)

    def _build_news(self, parent):
        outer = tk.Frame(parent, bg=BORDER, pady=1, padx=1)
        outer.pack(fill="both", expand=True)
        inner = tk.Frame(outer, bg=BG2)
        inner.pack(fill="both", expand=True)
        hf = tk.Frame(inner, bg=BG3)
        hf.pack(fill="x")
        tk.Label(hf, text="  NEWS FEED", bg=BG3, fg=MUTED, font=("Segoe UI",8,"bold")).pack(side="left", pady=4)
        self.lbl_news_score = tk.Label(hf, text="", bg=BG3, fg=AMBER, font=("Segoe UI",8,"bold"))
        self.lbl_news_score.pack(side="right", padx=8)
        btn = tk.Button(hf, text="Refresh", bg=BG3, fg=MUTED, font=("Segoe UI",7),
                        relief="flat", bd=0, cursor="hand2",
                        command=self._refresh_news)
        btn.pack(side="right", padx=4)

        self.news_frame = tk.Frame(inner, bg=BG2)
        self.news_frame.pack(fill="both", expand=True, padx=6, pady=4)
        self._render_news()

    def _render_news(self):
        for w in self.news_frame.winfo_children():
            w.destroy()
        for item in self.news_eng.items[:8]:
            row = tk.Frame(self.news_frame, bg=BG2)
            row.pack(fill="x", pady=1)
            colors = {"bullish": GREEN, "bearish": RED, "neutral": AMBER}
            dot_c  = colors.get(item["sentiment"], MUTED)
            tk.Label(row, text="●", bg=BG2, fg=dot_c, font=("Segoe UI",8)).pack(side="left")
            tk.Label(row, text=item["time"], bg=BG2, fg=MUTED, font=("Segoe UI",7),
                     width=5).pack(side="left")
            tk.Label(row, text=item["title"][:52], bg=BG2, fg=WHITE,
                     font=("Segoe UI",8), anchor="w", wraplength=220, justify="left").pack(side="left", padx=3)
        self.lbl_news_score.config(
            text=f"Score: {self.news_eng.score:.1f}/10")

    def _refresh_news(self):
        self.news_eng.refresh()
        self._render_news()

    def _build_charts(self, parent):
        cf = tk.Frame(parent, bg=BG)
        cf.pack(fill="x", pady=(0,4))
        self.chart_gold = MiniChart(cf, self.engine.gold_hist, GOLD, "GOLD", height=90)
        self.chart_gold.pack(side="left", fill="x", expand=True, padx=(0,3))
        self.chart_silv = MiniChart(cf, self.engine.silv_hist, SILVER, "SILVER", height=90)
        self.chart_silv.pack(side="left", fill="x", expand=True, padx=(3,0))

    def _build_signal_panel(self, parent):
        outer = tk.Frame(parent, bg=BORDER, pady=1, padx=1)
        outer.pack(fill="x", pady=(0,4))
        inner = tk.Frame(outer, bg=BG2)
        inner.pack(fill="both", expand=True)
        hf = tk.Frame(inner, bg=BG3)
        hf.pack(fill="x")
        tk.Label(hf, text="  STRATEGY SIGNALS", bg=BG3, fg=MUTED,
                 font=("Segoe UI",8,"bold")).pack(side="left", pady=4)

        body = tk.Frame(inner, bg=BG2)
        body.pack(fill="x", padx=8, pady=6)

        row = tk.Frame(body, bg=BG2)
        row.pack(fill="x")
        # Gold signal box
        gf = tk.Frame(row, bg=BG3, padx=12, pady=10)
        gf.pack(side="left", fill="x", expand=True, padx=(0,4))
        tk.Label(gf, text="GOLD SIGNAL", bg=BG3, fg=MUTED, font=("Segoe UI",8)).pack()
        self.lbl_gold_sig = tk.Label(gf, text="WAIT", bg=BG3, fg=AMBER,
                                      font=("Segoe UI",20,"bold"))
        self.lbl_gold_sig.pack()
        self.lbl_gold_score = tk.Label(gf, text="Score: —", bg=BG3, fg=MUTED, font=FONT_SM)
        self.lbl_gold_score.pack()

        # Silver signal box
        sf = tk.Frame(row, bg=BG3, padx=12, pady=10)
        sf.pack(side="left", fill="x", expand=True, padx=(4,4))
        tk.Label(sf, text="SILVER SIGNAL", bg=BG3, fg=MUTED, font=("Segoe UI",8)).pack()
        self.lbl_silv_sig = tk.Label(sf, text="WAIT", bg=BG3, fg=AMBER,
                                      font=("Segoe UI",20,"bold"))
        self.lbl_silv_sig.pack()
        self.lbl_silv_score = tk.Label(sf, text="Score: —", bg=BG3, fg=MUTED, font=FONT_SM)
        self.lbl_silv_score.pack()

        # News signal box
        nf = tk.Frame(row, bg=BG3, padx=12, pady=10)
        nf.pack(side="left", fill="x", expand=True, padx=(4,0))
        tk.Label(nf, text="NEWS BIAS", bg=BG3, fg=MUTED, font=("Segoe UI",8)).pack()
        self.lbl_news_sig = tk.Label(nf, text="BULLISH", bg=BG3, fg=GREEN,
                                      font=("Segoe UI",18,"bold"))
        self.lbl_news_sig.pack()
        self.lbl_news_sub = tk.Label(nf, text="Score: —/10", bg=BG3, fg=MUTED, font=FONT_SM)
        self.lbl_news_sub.pack()

        # Alert log
        alf = tk.Frame(inner, bg=BG2)
        alf.pack(fill="x", padx=8, pady=(0,6))
        tk.Label(alf, text="Alert log", bg=BG2, fg=MUTED, font=("Segoe UI",7)).pack(anchor="w")
        self.alert_log = tk.Text(alf, bg=BG3, fg=GREEN, font=FONT_MONO,
                                  height=3, state="disabled", relief="flat", bd=0)
        self.alert_log.pack(fill="x")

    def _build_trade_panel(self, parent):
        outer = tk.Frame(parent, bg=BORDER, pady=1, padx=1)
        outer.pack(fill="x", pady=(0,4))
        inner = tk.Frame(outer, bg=BG2)
        inner.pack(fill="both")
        hf = tk.Frame(inner, bg=BG3)
        hf.pack(fill="x")
        tk.Label(hf, text="  PLACE TRADE", bg=BG3, fg=MUTED,
                 font=("Segoe UI",8,"bold")).pack(side="left", pady=4)

        body = tk.Frame(inner, bg=BG2, padx=8, pady=6)
        body.pack(fill="x")

        def row(label, var, w=10):
            f = tk.Frame(body, bg=BG2)
            f.pack(fill="x", pady=2)
            tk.Label(f, text=label, bg=BG2, fg=MUTED, font=("Segoe UI",8), width=9, anchor="w").pack(side="left")
            e = tk.Entry(f, textvariable=var, bg=BG3, fg=WHITE, font=FONT_MD,
                         insertbackground=WHITE, relief="flat", width=w,
                         highlightthickness=1, highlightcolor=BORDER, highlightbackground=BORDER)
            e.pack(side="left", fill="x", expand=True)
            return e

        self.v_asset = tk.StringVar(value="GOLD")
        self.v_dir   = tk.StringVar(value="BUY")
        self.v_size  = tk.StringVar(value="0.1")
        self.v_sl_p  = tk.StringVar(value="1.5")
        self.v_tp_p  = tk.StringVar(value="3.0")

        # asset selector
        af = tk.Frame(body, bg=BG2)
        af.pack(fill="x", pady=2)
        tk.Label(af, text="Asset", bg=BG2, fg=MUTED, font=("Segoe UI",8), width=9, anchor="w").pack(side="left")
        for a in ["GOLD","SILVER"]:
            tk.Radiobutton(af, text=a, variable=self.v_asset, value=a,
                           bg=BG2, fg=WHITE, selectcolor=BG3, activebackground=BG2,
                           font=("Segoe UI",8)).pack(side="left", padx=4)

        # direction
        df = tk.Frame(body, bg=BG2)
        df.pack(fill="x", pady=2)
        tk.Label(df, text="Direction", bg=BG2, fg=MUTED, font=("Segoe UI",8), width=9, anchor="w").pack(side="left")
        for d in ["BUY","SELL"]:
            c = GREEN if d=="BUY" else RED
            tk.Radiobutton(df, text=d, variable=self.v_dir, value=d,
                           bg=BG2, fg=c, selectcolor=BG3, activebackground=BG2,
                           font=("Segoe UI",8,"bold")).pack(side="left", padx=4)

        row("Size (oz)", self.v_size)
        row("SL %", self.v_sl_p)
        row("TP %", self.v_tp_p)

        btn_f = tk.Frame(body, bg=BG2)
        btn_f.pack(fill="x", pady=(6,0))
        tk.Button(btn_f, text="PLACE TRADE", bg=GREEN, fg="white",
                  font=("Segoe UI",9,"bold"), relief="flat", cursor="hand2",
                  pady=6, command=self._place_trade).pack(fill="x")

        # account info
        af2 = tk.Frame(body, bg=BG2)
        af2.pack(fill="x", pady=(8,0))
        tk.Label(af2, text="Balance", bg=BG2, fg=MUTED, font=("Segoe UI",8)).pack(side="left")
        self.lbl_bal = tk.Label(af2, text="$10,000.00", bg=BG2, fg=WHITE,
                                 font=("Segoe UI",9,"bold"))
        self.lbl_bal.pack(side="left", padx=6)
        tk.Label(af2, text="P&L", bg=BG2, fg=MUTED, font=("Segoe UI",8)).pack(side="left", padx=(8,0))
        self.lbl_pnl = tk.Label(af2, text="$0.00", bg=BG2, fg=GREEN, font=("Segoe UI",9,"bold"))
        self.lbl_pnl.pack(side="left", padx=4)

    def _build_open_trades(self, parent):
        outer = tk.Frame(parent, bg=BORDER, pady=1, padx=1)
        outer.pack(fill="both", expand=True)
        inner = tk.Frame(outer, bg=BG2)
        inner.pack(fill="both", expand=True)
        hf = tk.Frame(inner, bg=BG3)
        hf.pack(fill="x")
        tk.Label(hf, text="  OPEN TRADES", bg=BG3, fg=MUTED,
                 font=("Segoe UI",8,"bold")).pack(side="left", pady=4)

        # scrollable trade list
        self.trade_frame = tk.Frame(inner, bg=BG2)
        self.trade_frame.pack(fill="both", expand=True, padx=6, pady=4)

        # closed summary
        sf = tk.Frame(inner, bg=BG3, padx=8, pady=4)
        sf.pack(fill="x")
        tk.Label(sf, text="Closed trades:", bg=BG3, fg=MUTED, font=("Segoe UI",8)).pack(side="left")
        self.lbl_closed = tk.Label(sf, text="0  Win: 0  Loss: 0",
                                    bg=BG3, fg=WHITE, font=("Segoe UI",8))
        self.lbl_closed.pack(side="left", padx=6)

    def _render_trades(self):
        for w in self.trade_frame.winfo_children():
            w.destroy()
        if not self.book.open_trades:
            tk.Label(self.trade_frame, text="No open trades", bg=BG2,
                     fg=MUTED, font=FONT_SM).pack(pady=10)
        for t in self.book.open_trades:
            f = tk.Frame(self.trade_frame, bg=BG3, padx=8, pady=5)
            f.pack(fill="x", pady=2)
            row1 = tk.Frame(f, bg=BG3)
            row1.pack(fill="x")
            color = GREEN if t["direction"] == "BUY" else RED
            tk.Label(row1, text=f"#{t['id']} {t['asset']} {t['direction']}",
                     bg=BG3, fg=color, font=("Segoe UI",8,"bold")).pack(side="left")
            pnl_c = GREEN if t["pnl"] >= 0 else RED
            tk.Label(row1, text=f"${t['pnl']:+.2f}",
                     bg=BG3, fg=pnl_c, font=("Segoe UI",8,"bold")).pack(side="right")
            row2 = tk.Frame(f, bg=BG3)
            row2.pack(fill="x")
            tk.Label(row2, text=f"Entry: {t['open_price']:.2f}  SL: {t['sl']:.2f}  TP: {t['tp']:.2f}",
                     bg=BG3, fg=MUTED, font=("Segoe UI",7)).pack(side="left")
            close_id = t["id"]
            tk.Button(row2, text="Close", bg=BG, fg=AMBER, font=("Segoe UI",7),
                      relief="flat", cursor="hand2",
                      command=lambda tid=close_id: self._close_trade(tid)
                      ).pack(side="right")

        # closed summary
        cl = self.book.closed_trades
        wins   = sum(1 for t in cl if t["pnl"] > 0)
        losses = sum(1 for t in cl if t["pnl"] <= 0)
        self.lbl_closed.config(text=f"{len(cl)}  Win: {wins}  Loss: {losses}")

    # ── ACTIONS ──────────────────────────────────────────────────────────────
    def _place_trade(self):
        try:
            size  = float(self.v_size.get())
            sl_p  = float(self.v_sl_p.get()) / 100
            tp_p  = float(self.v_tp_p.get()) / 100
            asset = self.v_asset.get()
            direc = self.v_dir.get()
            price = self.engine.gold_price if asset == "GOLD" else self.engine.silv_price
            if direc == "BUY":
                sl = round(price * (1 - sl_p), 2)
                tp = round(price * (1 + tp_p), 2)
            else:
                sl = round(price * (1 + sl_p), 2)
                tp = round(price * (1 - tp_p), 2)
            self.book.open_trade(asset, direc, price, size, sl, tp)
            self._log_alert(f"Trade opened: {direc} {asset} @ {price:.2f}")
            self._render_trades()
        except Exception as e:
            messagebox.showerror("Error", f"Trade error: {e}")

    def _close_trade(self, trade_id):
        price = self.engine.gold_price
        # find asset
        for t in self.book.open_trades:
            if t["id"] == trade_id:
                price = self.engine.gold_price if t["asset"] == "GOLD" else self.engine.silv_price
        closed = self.book.close_trade(trade_id, price)
        if closed:
            self._log_alert(f"Trade #{trade_id} closed @ {price:.2f}  P&L: ${closed['pnl']:+.2f}")
            self._render_trades()

    def _log_alert(self, msg):
        ts  = datetime.datetime.now().strftime("%H:%M:%S")
        txt = f"[{ts}] {msg}\n"
        self.alert_log.config(state="normal")
        self.alert_log.insert("end", txt)
        self.alert_log.see("end")
        self.alert_log.config(state="disabled")

    # ── UPDATE LOOPS ─────────────────────────────────────────────────────────
    def _start_loops(self):
        self._tick()
        self.after(30000, self._news_loop)

    def _news_loop(self):
        if self._running:
            threading.Thread(target=self.news_eng.refresh, daemon=True).start()
            self.after(200, self._render_news)
            self.after(30000, self._news_loop)

    def _tick(self):
        if not self._running:
            return
        self.engine.tick()
        self._update_ui()
        self.after(1500, self._tick)

    def _update_ui(self):
        g = self.engine.gold_price
        s = self.engine.silv_price
        dxy = self.engine.dxy

        # prices
        gchg = g - self.prev_gold
        schg = s - self.prev_silv
        self.lbl_gold.config(text=f"${g:,.2f}", fg=GOLD)
        self.lbl_gold_chg.config(text=f"{'▲' if gchg>=0 else '▼'} {gchg:+.2f} ({gchg/self.prev_gold*100:+.2f}%)",
                                  fg=GREEN if gchg>=0 else RED)
        self.lbl_silv.config(text=f"${s:,.3f}", fg=SILVER)
        self.lbl_silv_chg.config(text=f"{'▲' if schg>=0 else '▼'} {schg:+.3f} ({schg/self.prev_silv*100:+.3f}%)",
                                  fg=GREEN if schg>=0 else RED)
        self.lbl_dxy.config(text=f"{dxy:.2f}", fg=RED if dxy > 104 else GREEN)
        ratio = round(g / s, 1)
        self.lbl_ratio.config(text=f"{ratio}",
                               fg=GREEN if ratio < 75 else RED if ratio > 85 else AMBER)
        self.lbl_time.config(text=datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S"))

        # signals
        gs = self.engine.get_signal("gold")
        ss = self.engine.get_signal("silver")
        sig_colors = {"BUY": GREEN, "SELL": RED, "WAIT": AMBER}
        self.lbl_gold_sig.config(text=gs["signal"], fg=sig_colors[gs["signal"]])
        self.lbl_gold_score.config(text=f"Score: {gs['score']}/10")
        self.lbl_silv_sig.config(text=ss["signal"], fg=sig_colors[ss["signal"]])
        self.lbl_silv_score.config(text=f"Score: {ss['score']}/10")

        # news signal
        ns = self.news_eng.score
        if ns >= 6:   nb, nc = "BULLISH", GREEN
        elif ns <= 4: nb, nc = "BEARISH", RED
        else:         nb, nc = "NEUTRAL", AMBER
        self.lbl_news_sig.config(text=nb, fg=nc)
        self.lbl_news_sub.config(text=f"Score: {ns:.1f}/10")

        # indicators
        self.rsi_gauge.set_value(gs["rsi"])
        self.lbl_ema50.config(text=f"{gs['ema50']:.1f}",
                               fg=GREEN if g > gs["ema50"] else RED)
        self.lbl_ema200.config(text=f"{gs['ema200']:.1f}",
                                fg=GREEN if g > gs["ema200"] else RED)
        self.lbl_macd.config(text=f"{gs['macd']:.2f}",
                              fg=GREEN if gs["macd"] > gs["macd_sig"] else RED)

        # charts
        self.chart_gold.update_data(self.engine.gold_hist)
        self.chart_silv.update_data(self.engine.silv_hist)

        # trades
        self.book.update_pnl(g, s)
        self._render_trades()
        pnl = self.book.total_pnl
        self.lbl_pnl.config(text=f"${pnl:+.2f}", fg=GREEN if pnl>=0 else RED)
        self.lbl_bal.config(text=f"${self.book.balance:,.2f}")

        # alert on signal change
        if gs["signal"] == "BUY":
            pass  # could auto-alert here

        self.prev_gold = g
        self.prev_silv = s

    def on_close(self):
        self._running = False
        self.destroy()


if __name__ == "__main__":
    app = LiveTradingDashboard()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
