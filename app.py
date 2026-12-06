"""
Alpha VP-ICT Fusion Strategy v3.2 – Fixed & Multi-Exchange
===========================================================
Fixes applied vs v3.1:
  - Removed duplicate fetch_ohlcv definition.
  - Implemented missing mtf_summary() function.
  - Fixed boolean DataFrame indexing in build_price_chart.
  - Fixed _parse_zone_price float detection.
  - Fixed detect_fvg scalar-vs-Series comparison.
  - Fixed VA expansion infinite-loop guard.
  - Fixed scan_gate_proximity zone label tuple.
  - Added rate limiting between MTF fetches.
  - Added signal deduplication.
  - Replaced O(n²) ATR percentile with vectorised approach.
  - Python 3.8-compatible type hints.
  - Cache strategy separated: resource cache for exchange,
    data cache keyed by exchange id string.
"""

import time
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import ccxt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import sqlite3
import os
from pathlib import Path

import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots
from scipy.signal import find_peaks

warnings.filterwarnings("ignore")

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Alpha VP-ICT Fusion v3.2",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# DATABASE
# ═══════════════════════════════════════════════════════════════════════════════
APP_DIR = Path(__file__).resolve().parent
DB_NAME = os.getenv("ALPHA_VP_DB", str(APP_DIR / "alpha_vp_ict_v32.db"))


def init_db() -> None:
    conn = sqlite3.connect(DB_NAME)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS journal (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            ts              TEXT,
            symbol          TEXT,
            strategy        TEXT,
            direction       TEXT,
            entry           REAL,
            stop_loss       REAL,
            tp1             REAL,
            tp2             REAL,
            tp3             REAL,
            rr              REAL,
            first_test      INTEGER DEFAULT 0,
            zone_tests      INTEGER DEFAULT 0,
            prof_shape      TEXT    DEFAULT '',
            manip_candle    INTEGER DEFAULT 0,
            gate1_level     INTEGER DEFAULT 0,
            gate2_firsttest INTEGER DEFAULT 0,
            gate3_manip     INTEGER DEFAULT 0,
            gate4_of        INTEGER DEFAULT 0,
            regime          TEXT    DEFAULT '',
            notes           TEXT    DEFAULT ''
        )
    """)
    conn.commit()
    conn.close()


def save_trade(data: dict) -> None:
    conn = sqlite3.connect(DB_NAME)
    conn.execute(
        """INSERT INTO journal
           (ts, symbol, strategy, direction, entry, stop_loss, tp1, tp2, tp3,
            rr, first_test, zone_tests, prof_shape, manip_candle,
            gate1_level, gate2_firsttest, gate3_manip, gate4_of, regime, notes)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (
            data["ts"], data["symbol"], data["strategy"], data["direction"],
            data["entry"], data["stop_loss"], data["tp1"], data["tp2"],
            data["tp3"], data["rr"],
            int(data.get("first_test", 0)), int(data.get("zone_tests", 0)),
            data.get("prof_shape", ""), int(data.get("manip_candle", 0)),
            int(data.get("gate1_level", 0)), int(data.get("gate2_firsttest", 0)),
            int(data.get("gate3_manip", 0)), int(data.get("gate4_of", 0)),
            data.get("regime", ""), data.get("notes", ""),
        ),
    )
    conn.commit()
    conn.close()


def load_journal() -> pd.DataFrame:
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM journal ORDER BY id DESC", conn)
    conn.close()
    return df


def journal_stats() -> dict:
    conn = sqlite3.connect(DB_NAME)
    df = pd.read_sql_query("SELECT * FROM journal", conn)
    conn.close()
    if df.empty:
        return {}
    total = len(df)
    long_count = (df["direction"] == "LONG").sum()
    return {
        "total": total,
        "avg_rr": round(df["rr"].mean(), 2),
        # FIX: avoid division by zero on direction stats
        "long_pct": round(long_count / max(total, 1) * 100, 1),
        "first_test_pct": round(df["first_test"].mean() * 100, 1),
        "manip_candle_pct": round(df["manip_candle"].mean() * 100, 1),
    }


init_db()

# ═══════════════════════════════════════════════════════════════════════════════
# EXCHANGE  — cache the object by id string, not the object itself
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_exchange(exchange_id: str = "bybit"):
    """
    Return a CCXT exchange instance.
    Cached as a resource (not hashed) using exchange_id string as key.
    """
    constructors = {
        "binance": ccxt.binance,
        "bybit": ccxt.bybit,
        "kucoin": ccxt.kucoin,
        "okx": ccxt.okx,
    }
    if exchange_id not in constructors:
        st.error(f"Unsupported exchange: {exchange_id}")
        return None
    try:
        return constructors[exchange_id]({"enableRateLimit": True})
    except Exception as exc:
        st.error(f"Exchange init error ({exchange_id}): {exc}")
        return None


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════
TIMEFRAMES = ["5m", "15m", "1h", "4h", "1d", "1w"]
TF_LABELS: Dict[str, str] = {
    "5m": "5 Min", "15m": "15 Min", "1h": "1 Hour",
    "4h": "4 Hour", "1d": "Daily", "1w": "Weekly",
}
TF_LIMITS: Dict[str, int] = {
    "5m": 500, "15m": 500, "1h": 500,
    "4h": 300, "1d": 300, "1w": 150,
}
SYMBOLS = [
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
    "XRP/USDT", "AVAX/USDT", "DOGE/USDT",
]

COLORS: Dict[str, str] = {
    "bull": "#16a34a", "bear": "#dc2626",
    "poc": "#f59e0b", "va": "#3b82f6",
    "hvn": "#8b5cf6", "hvz": "#f97316", "lvn": "#ef4444",
    "ma20": "#3b82f6", "ma50": "#f59e0b",
    "vwap": "#0ea5e9", "vwap_sd": "rgba(14,165,233,0.10)",
    "cvd": "#8b5cf6",
    "delta_b": "#16a34a", "delta_s": "#dc2626",
    "manip": "#ef4444",
    "grid": "#f1f5f9",
    "gate_pass": "#16a34a", "gate_fail": "#dc2626", "gate_near": "#f59e0b",
}

PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="#fafafa",
    font=dict(family="Inter, sans-serif", size=11, color="#334155"),
    margin=dict(l=4, r=4, t=36, b=4),
    xaxis_rangeslider_visible=False,
    hovermode="x unified",
)

SHAPE_META: Dict[str, dict] = {
    "P-shape": {
        "color": "#dcfce7", "border": "#16a34a", "text": "#166534",
        "bias": "Bullish",
        "desc": "High volume at top — institutions accumulating highs. "
                "Long bias. Buy pullbacks to lower HVZ.",
    },
    "b-shape": {
        "color": "#fee2e2", "border": "#dc2626", "text": "#991b1b",
        "bias": "Bearish",
        "desc": "High volume at bottom — distribution at lows. "
                "Short bias. Sell rallies into upper HVZ.",
    },
    "D-shape": {
        "color": "#dbeafe", "border": "#3b82f6", "text": "#1e40af",
        "bias": "Neutral",
        "desc": "Balanced bell curve — fair value accepted. "
                "Trade VA boundaries only; avoid midpoint.",
    },
    "B-shape": {
        "color": "#f3e8ff", "border": "#8b5cf6", "text": "#6b21a8",
        "bias": "Mixed",
        "desc": "Bimodal — two-sided auction. "
                "Wait for confirmed breakout direction before committing.",
    },
    "Unknown": {
        "color": "#f1f5f9", "border": "#94a3b8", "text": "#475569",
        "bias": "-",
        "desc": "Insufficient data to classify profile shape.",
    },
}

REGIME_META: Dict[str, dict] = {
    "NORMAL": {
        "badge": "badge-green",
        "desc": "Normal volatility — standard sizing, full strategy suite.",
        "size_mult": 1.0,
    },
    "VOLATILE": {
        "badge": "badge-red",
        "desc": "High volatility — 50% size, widen stops to 2× ATR.",
        "size_mult": 0.5,
    },
    "QUIET": {
        "badge": "badge-gray",
        "desc": "Low volatility — tight stops may fail; reduce targets.",
        "size_mult": 0.75,
    },
    "EXTREME": {
        "badge": "badge-red",
        "desc": "⛔ EXTREME — NO NEW TRADES. Close existing positions.",
        "size_mult": 0.0,
    },
}

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Inter',sans-serif;}

.fusion-header{font-size:1.7rem;font-weight:800;color:#0f172a;
               letter-spacing:-.02em;line-height:1.2;}
.fusion-sub   {font-size:.82rem;color:#64748b;margin-top:2px;margin-bottom:6px;}

.badge{display:inline-block;padding:3px 10px;border-radius:99px;font-size:.72rem;
       font-weight:600;letter-spacing:.03em;margin:1px 2px;}
.badge-green {background:#dcfce7;color:#166534;}
.badge-red   {background:#fee2e2;color:#991b1b;}
.badge-blue  {background:#dbeafe;color:#1e40af;}
.badge-orange{background:#ffedd5;color:#9a3412;}
.badge-gray  {background:#f1f5f9;color:#475569;}
.badge-purple{background:#f3e8ff;color:#6b21a8;}
.badge-yellow{background:#fef9c3;color:#854d0e;}

.signal-box{border-radius:10px;padding:12px 16px;margin:6px 0;border-left:4px solid;}
.sig-long  {background:#f0fdf4;border-color:#16a34a;}
.sig-short {background:#fff1f2;border-color:#dc2626;}
.sig-none  {background:#f8fafc;border-color:#94a3b8;}

.gate-row   {display:flex;align-items:stretch;gap:10px;margin:10px 0;}
.gate-card  {flex:1;border-radius:10px;padding:14px 12px;border:2px solid;
             text-align:center;min-width:0;}
.gate-pass  {background:#f0fdf4;border-color:#16a34a;}
.gate-fail  {background:#fef2f2;border-color:#dc2626;}
.gate-near  {background:#fffbeb;border-color:#f59e0b;}
.gate-icon  {font-size:1.6rem;line-height:1;margin-bottom:4px;}
.gate-title {font-weight:700;font-size:.82rem;color:#1e293b;margin-bottom:2px;}
.gate-sub   {font-size:.74rem;color:#64748b;line-height:1.3;}
.gate-pct   {font-size:.85rem;font-weight:700;margin-top:4px;}
.gate-pct-pass{color:#16a34a;}
.gate-pct-fail{color:#dc2626;}
.gate-pct-near{color:#d97706;}

.step-card  {border-radius:10px;padding:10px 14px;margin:4px 0;
             border:1px solid #e2e8f0;background:white;
             display:flex;align-items:flex-start;gap:10px;}
.step-done  {border-color:#22c55e;background:#f0fdf4;}
.step-active{border-color:#3b82f6;background:#eff6ff;}
.step-wait  {border-color:#f59e0b;background:#fffbeb;}
.step-skip  {border-color:#94a3b8;background:#f8fafc;opacity:.6;}
.step-num   {display:inline-flex;align-items:center;justify-content:center;
             width:26px;height:26px;border-radius:50%;font-size:.78rem;
             font-weight:700;flex-shrink:0;}
.step-num-done  {background:#22c55e;color:white;}
.step-num-active{background:#3b82f6;color:white;}
.step-num-wait  {background:#f59e0b;color:white;}
.step-num-skip  {background:#cbd5e1;color:#475569;}

.guide-block{background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;
             padding:14px 16px;margin-bottom:12px;}
.inv-box{border-radius:8px;padding:10px 14px;margin:4px 0;
         border-left:4px solid;background:#fff8f8;}

div[data-testid="stMetricValue"]{font-size:1.05rem!important;font-weight:600;}
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════
def badge(label: str, color: str = "gray") -> str:
    return f'<span class="badge badge-{color}">{label}</span>'


def zone_test_badge(n: int) -> str:
    if n <= 1:
        return badge("1st test ✓", "green")
    if n == 2:
        return badge("2nd test", "orange")
    return badge(f"test #{n}", "gray")


# ═══════════════════════════════════════════════════════════════════════════════
# DATA FETCHING  — FIX: single definition, keyed cache by exchange_id string
# ═══════════════════════════════════════════════════════════════════════════════
@st.cache_data(ttl=60, show_spinner=False)
def fetch_ohlcv(
    exchange_id: str,
    symbol: str,
    timeframe: str,
    limit: int = 300,
) -> pd.DataFrame:
    """
    Fetch OHLCV data.  Keyed by exchange_id string (hashable) rather than
    the CCXT object itself.  Falls back to Yahoo Finance on failure.

    FIX: was defined twice; second definition clobbered first.
    FIX: CCXT objects are not hashable → use string id as cache key.
    """
    exchange = get_exchange(exchange_id)

    # ── Try CCXT ──────────────────────────────────────────────────────────────
    if exchange is not None:
        try:
            raw = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
            df = pd.DataFrame(
                raw, columns=["ts", "open", "high", "low", "close", "volume"]
            )
            df["ts"] = pd.to_datetime(df["ts"], unit="ms")
            df.set_index("ts", inplace=True)
            df = df.astype(float)
            if not df.empty:
                return df
        except Exception as exc:
            st.warning(
                f"{exchange_id} failed ({exc}). Falling back to Yahoo Finance."
            )

    # ── Fallback: Yahoo Finance ───────────────────────────────────────────────
    interval_map = {
        "5m": "5m", "15m": "15m", "1h": "60m",
        "4h": "60m",   # resample below
        "1d": "1d", "1w": "1wk",
    }
    period_map = {
        "5m": "60d", "15m": "60d", "1h": "730d",
        "4h": "730d", "1d": "max", "1w": "max",
    }
    try:
        base = symbol.split("/")[0]
        ticker = yf.Ticker(f"{base}-USD")
        df_yf = ticker.history(
            period=period_map.get(timeframe, "1y"),
            interval=interval_map.get(timeframe, "1d"),
        )
        if df_yf.empty:
            st.error(f"Yahoo Finance returned no data for {symbol}.")
            return pd.DataFrame()

        df_yf = df_yf[["Open", "High", "Low", "Close", "Volume"]].copy()
        df_yf.columns = ["open", "high", "low", "close", "volume"]
        df_yf.index.name = "ts"
        # Remove timezone info so downstream code doesn't break
        if hasattr(df_yf.index, "tz") and df_yf.index.tz is not None:
            df_yf.index = df_yf.index.tz_convert("UTC").tz_localize(None)
        df_yf = df_yf.astype(float)

        if timeframe == "4h":
            df_yf = (
                df_yf.resample("4h")
                .agg({"open": "first", "high": "max",
                      "low": "min", "close": "last", "volume": "sum"})
                .dropna()
            )

        return df_yf.tail(limit)

    except Exception as exc:
        st.error(f"Yahoo Finance fallback failed: {exc}")
        return pd.DataFrame()


# ═══════════════════════════════════════════════════════════════════════════════
# VOLUME PROFILE  (vectorised)
# ═══════════════════════════════════════════════════════════════════════════════
def compute_vp(df: pd.DataFrame, bins: int = 100) -> dict:
    if df.empty:
        return {}

    p_min = float(df["low"].min())
    p_max = float(df["high"].max())
    if p_min >= p_max:
        return {}

    edges = np.linspace(p_min, p_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    bin_w = (p_max - p_min) / bins

    lows = df["low"].values[:, None]
    highs = df["high"].values[:, None]
    vols = df["volume"].values[:, None]
    ranges = np.where(highs - lows > 1e-9, highs - lows, 1e-9)

    overlap = (
        np.clip(highs, None, edges[1:]) - np.clip(lows, edges[:-1], None)
    ).clip(min=0)

    profile = (vols * overlap / ranges).sum(axis=0)

    poc_idx = int(np.argmax(profile))
    poc = float(centers[poc_idx])

    # FIX: guard against infinite loop when all remaining bins are zero
    target = profile.sum() * 0.70
    lo, hi = poc_idx, poc_idx
    va_vol = float(profile[poc_idx])
    iterations = 0
    max_iter = bins * 2
    while va_vol < target and iterations < max_iter:
        iterations += 1
        up = float(profile[hi + 1]) if hi < bins - 1 else 0.0
        dn = float(profile[lo - 1]) if lo > 0 else 0.0
        if up == 0.0 and dn == 0.0:
            break
        if up >= dn and hi < bins - 1:
            hi += 1
            va_vol += profile[hi]
        elif lo > 0:
            lo -= 1
            va_vol += profile[lo]
        else:
            break

    vah, val = float(centers[hi]), float(centers[lo])

    hvn_idx, _ = find_peaks(
        profile, height=np.percentile(profile, 65), distance=3
    )
    lvn_idx, _ = find_peaks(
        -profile, height=-np.percentile(profile, 50), distance=3
    )

    hvz_thresh = np.percentile(profile, 95)
    hvz_mask = profile >= hvz_thresh

    shape_result = _detect_profile_shape(profile)

    return dict(
        centers=centers, profile=profile,
        poc=poc, vah=vah, val=val,
        hvn=centers[hvn_idx], hvn_vol=profile[hvn_idx],
        lvn=centers[lvn_idx],
        hvz=centers[hvz_mask], hvz_vol=profile[hvz_mask],
        p_min=p_min, p_max=p_max, bin_w=bin_w,
        shape=shape_result["shape"],
        shape_confidence=shape_result["confidence"],
        shape_pct=shape_result["pct"],
    )


def _detect_profile_shape(profile: np.ndarray) -> dict:
    n = len(profile)
    if n < 6:
        return {"shape": "Unknown", "confidence": 0.0,
                "pct": {"lower": 0, "mid": 0, "upper": 0}}

    total = profile.sum()
    if total == 0:
        return {"shape": "Unknown", "confidence": 0.0,
                "pct": {"lower": 0, "mid": 0, "upper": 0}}

    third = n // 3
    u_pct = float(profile[2 * third:].sum() / total)
    l_pct = float(profile[:third].sum() / total)
    m_pct = float(profile[third:2 * third].sum() / total)
    pcts = {
        "lower": round(l_pct * 100, 1),
        "mid": round(m_pct * 100, 1),
        "upper": round(u_pct * 100, 1),
    }

    if u_pct > 0.40:
        conf = min(0.95, 0.60 + (u_pct - 0.40) * 3.5)
        return {"shape": "P-shape", "confidence": round(conf, 2), "pct": pcts}
    if l_pct > 0.40:
        conf = min(0.95, 0.60 + (l_pct - 0.40) * 3.5)
        return {"shape": "b-shape", "confidence": round(conf, 2), "pct": pcts}
    if u_pct > 0.28 and l_pct > 0.28 and m_pct < 0.30:
        conf = min(0.90, 0.50 + (u_pct + l_pct - 0.56) * 2.0)
        return {"shape": "B-shape", "confidence": round(conf, 2), "pct": pcts}
    conf = min(0.90, 0.50 + max(m_pct - 0.25, 0) * 2.5)
    return {"shape": "D-shape", "confidence": round(conf, 2), "pct": pcts}


# ═══════════════════════════════════════════════════════════════════════════════
# ORDER FLOW
# ═══════════════════════════════════════════════════════════════════════════════
def compute_order_flow(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    rng = (df["high"] - df["low"]).replace(0, 1e-9)

    df["buy_vol"] = (df["close"] - df["low"]) / rng * df["volume"]
    df["sell_vol"] = (df["high"] - df["close"]) / rng * df["volume"]
    df["delta"] = df["buy_vol"] - df["sell_vol"]
    df["cvd"] = df["delta"].cumsum()
    df["imb_ratio"] = (
        df["buy_vol"] / df["sell_vol"].replace(0, 1e-9)
    ).clip(0, 10)

    hl = df["high"] - df["low"]
    hcp = (df["high"] - df["close"].shift()).abs()
    lcp = (df["low"] - df["close"].shift()).abs()
    df["atr"] = pd.concat([hl, hcp, lcp], axis=1).max(axis=1).rolling(14).mean()

    # FIX: vectorised ATR percentile — O(n log n) instead of O(n²)
    win = 50
    atr_arr = df["atr"].values.astype(float)
    atr_pct = np.full(len(atr_arr), 0.5)
    for i in range(1, len(atr_arr)):
        start = max(0, i - win + 1)
        window = atr_arr[start : i + 1]
        finite = window[np.isfinite(window)]
        if len(finite) > 1:
            atr_pct[i] = float(np.searchsorted(np.sort(finite), finite[-1])) / (
                len(finite) - 1
            )
    df["atr_pct"] = atr_pct

    typ = (df["high"] + df["low"] + df["close"]) / 3
    cum_tv = (typ * df["volume"]).cumsum()
    cum_v = df["volume"].cumsum().replace(0, 1e-9)
    df["vwap"] = cum_tv / cum_v
    cum_tv2 = ((typ ** 2) * df["volume"]).cumsum()
    vwap_var = (cum_tv2 / cum_v) - df["vwap"] ** 2
    df["vwap_sd"] = vwap_var.clip(lower=0).pow(0.5)
    df["vwap_u1"] = df["vwap"] + df["vwap_sd"]
    df["vwap_l1"] = df["vwap"] - df["vwap_sd"]

    dpc = df["close"].pct_change().abs() * 100
    avg_dpc = dpc.rolling(20).mean()
    df["absorption"] = (
        (df["delta"].abs() / df["volume"].replace(0, 1e-9) > 0.25)
        & (dpc < avg_dpc * 0.5)
    )

    df["stk_bid"] = (
        (df["imb_ratio"] > 3)
        & (df["imb_ratio"].shift(1) > 3)
        & (df["imb_ratio"].shift(2) > 3)
    )
    df["stk_ask"] = (
        (df["imb_ratio"] < 0.33)
        & (df["imb_ratio"].shift(1) < 0.33)
        & (df["imb_ratio"].shift(2) < 0.33)
    )

    w = 15
    df["bull_div"] = (
        (df["close"] == df["close"].rolling(w).min())
        & (df["cvd"] > df["cvd"].rolling(w).min())
    )
    df["bear_div"] = (
        (df["close"] == df["close"].rolling(w).max())
        & (df["cvd"] < df["cvd"].rolling(w).max())
    )

    df["delta_shift_up"] = (df["delta"] > 0) & (df["delta"].shift(1) < 0)
    df["delta_shift_down"] = (df["delta"] < 0) & (df["delta"].shift(1) > 0)

    df["ma20"] = df["close"].rolling(20).mean()
    df["ma50"] = df["close"].rolling(50).mean()

    return df.dropna()


# ═══════════════════════════════════════════════════════════════════════════════
# ICT / SMC CONCEPTS
# ═══════════════════════════════════════════════════════════════════════════════
def detect_manipulation_candles(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    atr = df["atr"]
    body = (df["close"] - df["open"]).abs()
    upper_wick = df["high"] - df[["open", "close"]].max(axis=1)
    lower_wick = df[["open", "close"]].min(axis=1) - df["low"]
    avg_vol = df["volume"].rolling(20).mean()
    body_safe = body.clip(lower=1e-9)
    lower_safe = lower_wick.clip(lower=1e-9)
    upper_safe = upper_wick.clip(lower=1e-9)

    bull_base = (
        (lower_wick / body_safe >= 2.0)
        & body.between(0.1 * atr, 0.5 * atr)
        & (upper_wick <= 0.3 * lower_safe)
        & (df["close"] > df["open"])
    )
    bear_base = (
        (upper_wick / body_safe >= 2.0)
        & body.between(0.1 * atr, 0.5 * atr)
        & (lower_wick <= 0.3 * upper_safe)
        & (df["close"] < df["open"])
    )

    vol_ok = df["volume"] > avg_vol

    df["manip_bull"] = bull_base
    df["manip_bear"] = bear_base
    df["manip_bull_vol"] = bull_base & vol_ok
    df["manip_bear_vol"] = bear_base & vol_ok
    df["wick_body_ratio"] = (
        pd.concat([lower_wick, upper_wick], axis=1).max(axis=1) / body_safe
    ).round(2)

    return df


def detect_fvg(df: pd.DataFrame, min_gap_pct: float = 0.001) -> pd.DataFrame:
    """
    FIX: original compared array > Series (broadcast error).
    Now uses scalar threshold per bar.
    """
    df = df.copy()
    close_vals = df["close"].values
    low_vals = df["low"].values
    high_vals = df["high"].values

    n = len(df)
    bull_top = np.full(n, np.nan)
    bull_bot = np.full(n, np.nan)
    bear_bot = np.full(n, np.nan)
    bear_top = np.full(n, np.nan)

    for i in range(2, n):
        thresh = close_vals[i] * min_gap_pct
        gap_bull = low_vals[i] - high_vals[i - 2]
        if gap_bull > thresh:
            bull_top[i] = low_vals[i]
            bull_bot[i] = high_vals[i - 2]
        gap_bear = low_vals[i - 2] - high_vals[i]
        if gap_bear > thresh:
            bear_bot[i] = high_vals[i]
            bear_top[i] = low_vals[i - 2]

    df["fvg_bull_top"] = bull_top
    df["fvg_bull_bot"] = bull_bot
    df["fvg_bear_top"] = bear_top
    df["fvg_bear_bot"] = bear_bot
    df["has_bull_fvg"] = ~np.isnan(bull_top)
    df["has_bear_fvg"] = ~np.isnan(bear_bot)
    return df


def detect_bos(df: pd.DataFrame, lookback: int = 10) -> pd.DataFrame:
    df = df.copy()
    df["swing_high"] = df["high"].rolling(lookback).max().shift(1)
    df["swing_low"] = df["low"].rolling(lookback).min().shift(1)
    df["bos_bull"] = df["close"] > df["swing_high"]
    df["bos_bear"] = df["close"] < df["swing_low"]
    return df


def detect_order_blocks(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    prev_close = df["close"].shift(1)
    prev_open = df["open"].shift(1)
    prev_high = df["high"].shift(1)
    prev_low = df["low"].shift(1)

    bull_cond = (prev_close < prev_open) & (df["close"] > prev_high)
    bear_cond = (prev_close > prev_open) & (df["close"] < prev_low)

    df["ob_bull_top"] = np.where(bull_cond, prev_high.values, np.nan)
    df["ob_bull_bot"] = np.where(bull_cond, prev_low.values, np.nan)
    df["ob_bear_top"] = np.where(bear_cond, prev_high.values, np.nan)
    df["ob_bear_bot"] = np.where(bear_cond, prev_low.values, np.nan)
    df["has_bull_ob"] = bull_cond
    df["has_bear_ob"] = bear_cond
    return df


def compute_pd_zones(vp: dict) -> dict:
    if not vp:
        return {}
    poc = vp["poc"]
    va_range = vp["vah"] - vp["val"]
    eq_zone = va_range * 0.05
    return {
        "poc": poc,
        "premium_start": poc + eq_zone,
        "discount_end": poc - eq_zone,
        "premium_top": vp["vah"],
        "discount_bottom": vp["val"],
        "eq_zone": eq_zone,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# VOLATILITY REGIME
# ═══════════════════════════════════════════════════════════════════════════════
def detect_regime(df: pd.DataFrame) -> dict:
    if df.empty or len(df) < 20:
        return {
            "regime": "NORMAL", "atr_pct": 0.5,
            "atr_ratio": 1.0, "size_mult": 1.0,
            "details": REGIME_META["NORMAL"],
        }

    cur = df.iloc[-1]
    atr = float(cur["atr"])
    atr_pct = float(cur.get("atr_pct", 0.5))
    atr_avg = float(df["atr"].tail(50).mean())
    atr_ratio = atr / atr_avg if atr_avg > 0 else 1.0

    if atr_pct > 0.97 or atr_ratio > 2.0:
        regime = "EXTREME"
    elif atr_pct > 0.90:
        regime = "VOLATILE"
    elif atr_pct < 0.25:
        regime = "QUIET"
    else:
        regime = "NORMAL"

    meta = REGIME_META[regime]
    return {
        "regime": regime,
        "atr_pct": round(atr_pct, 3),
        "atr_ratio": round(atr_ratio, 2),
        "atr": atr,
        "atr_avg_50": round(atr_avg, 2),
        "size_mult": meta["size_mult"],
        "details": meta,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# FIRST-TEST COUNTER
# ═══════════════════════════════════════════════════════════════════════════════
def count_zone_tests(
    df: pd.DataFrame, zone_price: float, tol_pct: float = 0.003
) -> int:
    tol = zone_price * tol_pct
    inside = (df["close"] - zone_price).abs() <= tol
    # FIX: explicit boolean fill_value to avoid ambiguous Series truth
    prev_inside = inside.shift(1).fillna(False).astype(bool)
    return int((inside & ~prev_inside).sum())


# ═══════════════════════════════════════════════════════════════════════════════
# MARKET STATE
# ═══════════════════════════════════════════════════════════════════════════════
def classify_market(df: pd.DataFrame, vp: dict) -> Tuple[str, str]:
    if df.empty or not vp:
        return "UNKNOWN", "gray"

    price = float(df["close"].iloc[-1])
    vah, val = vp["vah"], vp["val"]
    poc = vp["poc"]
    cvd_slope = df["cvd"].diff().tail(10).mean()
    delta_std = float(df["delta"].std())
    poc_tol = price * 0.001

    if price > vah * 1.005:
        return "TRENDING UP", "green"
    if price < val * 0.995:
        return "TRENDING DOWN", "red"
    if abs(price - poc) < poc_tol and abs(cvd_slope) < delta_std * 0.3:
        return "CHOP — AVOID", "orange"
    if cvd_slope > 0:
        return "RANGING (bullish bias)", "blue"
    if cvd_slope < 0:
        return "RANGING (bearish bias)", "purple"
    return "RANGING (neutral)", "gray"


# ═══════════════════════════════════════════════════════════════════════════════
# 4-GATE FILTER
# ═══════════════════════════════════════════════════════════════════════════════
def _gate_proximity(price: float, zone_price: float, tol_pct: float) -> float:
    dist = abs(price - zone_price)
    tol = zone_price * tol_pct
    return max(0.0, 1.0 - dist / max(tol, 1e-9))


def run_4_gate_filter(
    df: pd.DataFrame,
    vp: dict,
    zone_price: float,
    direction: str,
    tol_pct: float = 0.003,
    strict_manip: bool = True,
    gate1_bars: int = 3,
) -> dict:
    if df.empty or not vp or len(df) < 5:
        return {"passed": False, "score": 0, "gates": {}, "proximity": {}}

    cur = df.iloc[-1]
    price = float(cur["close"])
    tol = zone_price * tol_pct
    gates: dict = {}
    score = 0

    # ── Gate 1: LEVEL ─────────────────────────────────────────────────────────
    recent = df.tail(gate1_bars)
    touched = bool(
        ((recent["low"] <= zone_price + tol) & (recent["high"] >= zone_price - tol)).any()
    )
    proximity_g1 = _gate_proximity(price, zone_price, tol_pct)
    score += int(touched)
    gates["gate1"] = {
        "name": "Level",
        "passed": touched,
        "proximity": round(proximity_g1 * 100, 1),
        "detail": (
            f"Zone ${zone_price:,.2f} "
            f"{'TOUCHED' if touched else 'NOT touched'} "
            f"in last {gate1_bars} bars "
            f"(price {price:,.2f}, tol ±{tol:.2f})"
        ),
    }

    # ── Gate 2: FIRST-TEST ────────────────────────────────────────────────────
    n_tests = count_zone_tests(df, zone_price, tol_pct)
    is_first = n_tests <= 1
    score += int(is_first)
    gates["gate2"] = {
        "name": "First-Test",
        "passed": is_first,
        "proximity": 100.0 if is_first else max(0.0, 50.0 - (n_tests - 1) * 25),
        "detail": (
            f"Zone visited {n_tests} time(s). "
            f"{'✓ First test — highest probability' if is_first else '⚠ Re-test — lower probability'}"
        ),
    }

    # ── Gate 3: MANIPULATION CANDLE ───────────────────────────────────────────
    if direction == "LONG":
        col_strict = "manip_bull_vol"
        col_basic = "manip_bull"
    else:
        col_strict = "manip_bear_vol"
        col_basic = "manip_bear"

    recent3 = df.tail(3)
    col_use = col_strict if strict_manip else col_basic
    manip_det = bool(
        recent3[col_use].any() if col_use in recent3.columns else False
    )
    manip_basic = bool(
        recent3[col_basic].any() if col_basic in recent3.columns else False
    )
    wick_body = float(
        recent3["wick_body_ratio"].max() if "wick_body_ratio" in recent3.columns else 0.0
    )

    g3_prox = min(100.0, wick_body / 5.0 * 100)
    score += int(manip_det)
    gates["gate3"] = {
        "name": "Manip Candle",
        "passed": manip_det,
        "proximity": round(g3_prox, 1),
        "detail": (
            f"{'✓ Detected' if manip_det else '⚠ Not detected'} "
            f"(wick/body {wick_body:.1f}×, "
            f"{'vol-confirmed' if manip_det else 'basic' if manip_basic else 'none'})"
        ),
    }

    # ── Gate 4: ORDER FLOW ────────────────────────────────────────────────────
    if direction == "LONG":
        of_checks = [
            bool(cur.get("delta_shift_up", False)),
            bool(cur.get("stk_bid", False)),
            bool(cur.get("absorption", False)),
            bool(cur.get("bull_div", False)),
        ]
    else:
        of_checks = [
            bool(cur.get("delta_shift_down", False)),
            bool(cur.get("stk_ask", False)),
            bool(cur.get("absorption", False)),
            bool(cur.get("bear_div", False)),
        ]
    of_count = sum(of_checks)
    of_passed = of_count >= 2
    score += int(of_passed)
    gates["gate4"] = {
        "name": "Order Flow",
        "passed": of_passed,
        "proximity": round(of_count / 4 * 100, 1),
        "detail": (
            f"{of_count}/4 OF signals "
            f"(delta-shift, stk-imb, absorption, CVD-div) — need ≥ 2"
        ),
    }

    return {"passed": score == 4, "score": score, "gates": gates}


# ═══════════════════════════════════════════════════════════════════════════════
# SIGNAL DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
def _calc_tps(entry: float, stop: float, direction: str) -> Tuple[float, float, float]:
    risk = abs(entry - stop)
    if direction == "LONG":
        return entry + risk * 1.5, entry + risk * 2.5, entry + risk * 4.0
    return entry - risk * 1.5, entry - risk * 2.5, entry - risk * 4.0


def _rr(entry: float, stop: float, tp: float) -> float:
    risk = abs(entry - stop)
    reward = abs(tp - entry)
    return round(reward / risk, 2) if risk > 1e-9 else 0.0


def detect_signals(
    df: pd.DataFrame,
    vp: dict,
    regime: dict,
    min_rr: float = 1.5,
    require_first_test: bool = False,
    strict_manip: bool = True,
    gate1_bars: int = 3,
) -> List[dict]:
    if df.empty or not vp or len(df) < 20:
        return []
    if regime.get("regime") == "EXTREME":
        return []

    cur = df.iloc[-1]
    price = float(cur["close"])
    atr = float(cur["atr"])
    if np.isnan(atr) or atr <= 0:
        return []

    poc, vah, val = vp["poc"], vp["vah"], vp["val"]
    hvns = list(vp.get("hvn", []))
    hvzs = list(vp.get("hvz", []))
    shape = vp.get("shape", "Unknown")
    shape_conf = vp.get("shape_confidence", 0.0)
    size_mult = regime.get("size_mult", 1.0)

    shape_dirs: Dict[str, List[str]] = {
        "P-shape": ["LONG"],
        "b-shape": ["SHORT"],
        "D-shape": ["LONG", "SHORT"],
        "B-shape": ["LONG", "SHORT"],
        "Unknown": ["LONG", "SHORT"],
    }
    allowed_dirs = shape_dirs.get(shape, ["LONG", "SHORT"])

    trend_long = (
        float(cur.get("close", 0))
        > float(cur.get("ma20", 0))
        > float(cur.get("ma50", 0))
    )
    trend_short = (
        float(cur.get("close", 0))
        < float(cur.get("ma20", 9e9))
        < float(cur.get("ma50", 9e9))
    )

    all_levels: List[Tuple[float, str]] = []
    for z in hvzs:
        all_levels.append((float(z), f"HVZ {z:.2f}"))
    for z in hvns:
        all_levels.append((float(z), f"HVN {z:.2f}"))
    all_levels.append((float(val), f"VAL {val:.2f}"))
    all_levels.append((float(vah), f"VAH {vah:.2f}"))

    signals: List[dict] = []
    # FIX: track (zone_price, direction) pairs to avoid duplicate signals
    seen: set = set()

    for zone_price, zone_label in all_levels:
        n_tests = count_zone_tests(df, zone_price)
        if require_first_test and n_tests > 1:
            continue

        for direction in allowed_dirs:
            sig_key = (round(zone_price, 4), direction)
            if sig_key in seen:
                continue

            if shape in ("D-shape", "B-shape"):
                if direction == "LONG" and not trend_long:
                    continue
                if direction == "SHORT" and not trend_short:
                    continue

            gate_result = run_4_gate_filter(
                df, vp, zone_price, direction,
                tol_pct=0.003, strict_manip=strict_manip,
                gate1_bars=gate1_bars,
            )
            if not gate_result["passed"]:
                continue

            if direction == "LONG":
                stop = zone_price - 1.5 * atr
                tp_candidates = [p for p in [poc, vah] if p > price]
                tp1 = min(tp_candidates) if tp_candidates else price + 1.5 * atr
            else:
                stop = zone_price + 1.5 * atr
                tp_candidates = [p for p in [poc, val] if p < price]
                tp1 = max(tp_candidates) if tp_candidates else price - 1.5 * atr

            rr = _rr(price, stop, tp1)
            if rr < min_rr:
                continue

            tp1_calc, tp2_calc, tp3_calc = _calc_tps(price, stop, direction)
            tp2_final = vah if (direction == "LONG" and vah > tp1) else tp2_calc
            tp2_final = val if (direction == "SHORT" and val < tp1) else tp2_final
            tp3_final = tp3_calc

            of_score = int(round(gate_result["gates"]["gate4"]["proximity"] / 25))

            seen.add(sig_key)
            signals.append({
                "strategy": "Alpha VP-ICT",
                "direction": direction,
                "entry": price,
                "stop_loss": stop,
                "tp1": tp1,
                "tp2": tp2_final,
                "tp3": tp3_final,
                "rr": rr,
                "level": zone_label,
                "zone_price": zone_price,
                "of_score": of_score,
                "zone_tests": n_tests,
                "first_test": n_tests <= 1,
                "shape": shape,
                "shape_conf": shape_conf,
                "regime": regime.get("regime", "NORMAL"),
                "size_mult": size_mult,
                "manip_candle": gate_result["gates"]["gate3"]["passed"],
                "gates": gate_result["gates"],
                "gate_score": gate_result["score"],
                "is_hvz": zone_label.startswith("HVZ"),
                "detail": (
                    f"Gates {gate_result['score']}/4 | "
                    f"Manip={'Y' if gate_result['gates']['gate3']['passed'] else 'N'} | "
                    f"OF {of_score}/4"
                ),
            })

    return signals


# ═══════════════════════════════════════════════════════════════════════════════
# GATE PROXIMITY SCAN
# ═══════════════════════════════════════════════════════════════════════════════
def scan_gate_proximity(
    df: pd.DataFrame,
    vp: dict,
    direction: str = "LONG",
    strict_manip: bool = True,
    gate1_bars: int = 3,
) -> dict:
    if df.empty or not vp:
        return {}

    price = float(df["close"].iloc[-1])
    # FIX: VAL/VAH tuples now include price in label string (consistent format)
    all_zones = (
        [(float(z), f"HVZ {z:.2f}") for z in vp.get("hvz", [])]
        + [(float(z), f"HVN {z:.2f}") for z in vp.get("hvn", [])]
        + [(float(vp["val"]), f"VAL {vp['val']:.2f}")]
        + [(float(vp["vah"]), f"VAH {vp['vah']:.2f}")]
    )
    if not all_zones:
        return {}

    nearest_zone, nearest_label = min(all_zones, key=lambda t: abs(price - t[0]))
    result = run_4_gate_filter(
        df, vp, nearest_zone, direction,
        tol_pct=0.003, strict_manip=strict_manip,
        gate1_bars=gate1_bars,
    )
    result["zone_label"] = nearest_label
    result["zone_price"] = nearest_zone
    return result


# ═══════════════════════════════════════════════════════════════════════════════
# INVALIDATION ENGINE
# ═══════════════════════════════════════════════════════════════════════════════
def _parse_zone_price(zone_label: str, fallback: float) -> float:
    """
    FIX: original used str.isdigit() which fails for floats like '12345.67'.
    Now uses float() with try/except on each token.
    """
    tokens = zone_label.replace(",", "").split()
    for token in reversed(tokens):
        try:
            return float(token)
        except ValueError:
            continue
    return fallback


def check_invalidation(
    df: pd.DataFrame, vp: dict, signal: dict
) -> List[dict]:
    if df.empty or not vp or not signal:
        return []

    invalidations = []
    cur = df.iloc[-1]
    direction = signal["direction"]
    stop = signal["stop_loss"]
    zone_price = signal.get("zone_price") or _parse_zone_price(
        signal.get("level", ""), float(cur["close"])
    )
    tol = zone_price * 0.003

    if direction == "LONG" and cur["close"] < stop:
        invalidations.append({
            "type": "STOP HIT", "severity": "CRITICAL",
            "desc": f"Close {cur['close']:,.2f} < stop {stop:,.2f}",
        })
    elif direction == "SHORT" and cur["close"] > stop:
        invalidations.append({
            "type": "STOP HIT", "severity": "CRITICAL",
            "desc": f"Close {cur['close']:,.2f} > stop {stop:,.2f}",
        })

    if direction == "LONG" and cur["close"] < zone_price - tol:
        invalidations.append({
            "type": "STRUCTURE BREAK", "severity": "HIGH",
            "desc": f"Close {cur['close']:,.2f} below zone {zone_price:,.2f}",
        })
    elif direction == "SHORT" and cur["close"] > zone_price + tol:
        invalidations.append({
            "type": "STRUCTURE BREAK", "severity": "HIGH",
            "desc": f"Close {cur['close']:,.2f} above zone {zone_price:,.2f}",
        })

    if len(df) >= 15:
        window = df["cvd"].tail(15)
        if direction == "LONG" and float(cur["cvd"]) < float(window.min()):
            invalidations.append({
                "type": "CVD BREAKDOWN", "severity": "HIGH",
                "desc": f"CVD {cur['cvd']:,.0f} new 15-bar low",
            })
        elif direction == "SHORT" and float(cur["cvd"]) > float(window.max()):
            invalidations.append({
                "type": "CVD BREAKOUT", "severity": "HIGH",
                "desc": f"CVD {cur['cvd']:,.0f} new 15-bar high",
            })

    if direction == "LONG" and bool(cur.get("stk_ask", False)):
        invalidations.append({
            "type": "OPPOSITE IMBALANCE", "severity": "MEDIUM",
            "desc": "Stacked ask imbalance inside support zone",
        })
    elif direction == "SHORT" and bool(cur.get("stk_bid", False)):
        invalidations.append({
            "type": "OPPOSITE IMBALANCE", "severity": "MEDIUM",
            "desc": "Stacked bid imbalance inside resistance zone",
        })

    if len(df) >= 3:
        last3 = df.tail(3)
        if direction == "LONG" and (last3["close"] < last3["open"]).all():
            invalidations.append({
                "type": "3-BAR REVERSAL", "severity": "MEDIUM",
                "desc": "3 consecutive bearish closes vs long",
            })
        elif direction == "SHORT" and (last3["close"] > last3["open"]).all():
            invalidations.append({
                "type": "3-BAR REVERSAL", "severity": "MEDIUM",
                "desc": "3 consecutive bullish closes vs short",
            })

    return invalidations


# ═══════════════════════════════════════════════════════════════════════════════
# MULTI-TF SUMMARY  — FIX: was called but never defined
# ═══════════════════════════════════════════════════════════════════════════════
def mtf_summary(
    exchange_id: str,
    symbol: str,
    timeframes: List[str],
    min_rr: float = 1.5,
) -> pd.DataFrame:
    """
    Aggregate key metrics across multiple timeframes.
    FIX: function was called in main() but missing from codebase.
    FIX: accepts exchange_id string (hashable) instead of exchange object.
    FIX: rate-limit delay between fetches to avoid exchange bans.
    """
    rows = []
    for tf in timeframes:
        try:
            df_tf = fetch_ohlcv(exchange_id, symbol, tf, TF_LIMITS.get(tf, 200))
            if df_tf.empty:
                continue
            df_tf = compute_order_flow(df_tf)
            df_tf = detect_manipulation_candles(df_tf)
            reg = detect_regime(df_tf)
            vp_tf = compute_vp(df_tf)
            if not vp_tf:
                continue

            state, _ = classify_market(df_tf, vp_tf)
            sigs = detect_signals(df_tf, vp_tf, reg, min_rr)
            cur_tf = df_tf.iloc[-1]

            rows.append({
                "TF": TF_LABELS.get(tf, tf),
                "Price": f"${float(cur_tf['close']):,.2f}",
                "State": state,
                "Shape": vp_tf.get("shape", "?"),
                "Conf": f"{vp_tf.get('shape_confidence', 0):.0%}",
                "POC": f"${vp_tf['poc']:,.2f}",
                "Regime": reg.get("regime", "?"),
                "Signals": len(sigs),
                "ATR": f"${float(cur_tf['atr']):,.2f}",
            })
            # Rate-limit: pause between fetches
            time.sleep(0.25)

        except Exception as exc:
            rows.append({
                "TF": TF_LABELS.get(tf, tf),
                "Price": "-", "State": f"Error: {exc}",
                "Shape": "-", "Conf": "-", "POC": "-",
                "Regime": "-", "Signals": 0, "ATR": "-",
            })

    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION SIZING
# ═══════════════════════════════════════════════════════════════════════════════
def calc_position(
    equity: float,
    risk_pct: float,
    entry: float,
    stop: float,
    size_mult: float = 1.0,
) -> Tuple[float, float, float]:
    risk_usd = equity * risk_pct / 100.0 * size_mult
    dist = abs(entry - stop)
    if dist < 1e-9:
        return 0.0, 0.0, 0.0
    size = risk_usd / dist
    notional = size * entry
    stop_pct = dist / entry * 100
    return round(size, 6), round(notional, 2), round(stop_pct, 3)


# ═══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ═══════════════════════════════════════════════════════════════════════════════
def build_price_chart(
    df: pd.DataFrame,
    vp: dict,
    pd_zones: dict,
    signals: List[dict],
    symbol: str,
    tf: str,
    show_vwap: bool = True,
    show_ict: bool = False,
    show_manip: bool = True,
) -> go.Figure:
    fig = make_subplots(
        rows=4, cols=1,
        row_heights=[0.55, 0.17, 0.15, 0.13],
        shared_xaxes=True,
        vertical_spacing=0.02,
        subplot_titles=[
            f"{symbol}  ·  {TF_LABELS.get(tf, tf)}  ·  VP Levels",
            "Volume Delta",
            "Cumulative Volume Delta (CVD)",
            "Imbalance Ratio",
        ],
    )

    # Candlestick
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"],
        low=df["low"], close=df["close"],
        name="Price",
        increasing=dict(line_color=COLORS["bull"], fillcolor=COLORS["bull"]),
        decreasing=dict(line_color=COLORS["bear"], fillcolor=COLORS["bear"]),
        line_width=1,
    ), row=1, col=1)

    # MAs
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ma20"], name="MA20",
        line=dict(color=COLORS["ma20"], width=1.2), opacity=0.8,
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=df.index, y=df["ma50"], name="MA50",
        line=dict(color=COLORS["ma50"], width=1.2, dash="dot"), opacity=0.8,
    ), row=1, col=1)

    # VWAP
    if show_vwap and "vwap" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["vwap"], name="VWAP",
            line=dict(color=COLORS["vwap"], width=1.5, dash="dashdot"), opacity=0.85,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=list(df.index) + list(reversed(df.index)),
            y=list(df["vwap_u1"]) + list(reversed(df["vwap_l1"])),
            fill="toself", fillcolor=COLORS["vwap_sd"],
            line=dict(color="rgba(0,0,0,0)"),
            name="VWAP ±1SD",
        ), row=1, col=1)

    # VP levels
    if vp:
        for lvl, color, label, dash in [
            (vp["poc"], COLORS["poc"], "POC", "dash"),
            (vp["vah"], COLORS["va"], "VAH", "dot"),
            (vp["val"], COLORS["va"], "VAL", "dot"),
        ]:
            fig.add_hline(
                y=lvl, line_color=color, line_dash=dash, line_width=1.6,
                annotation_text=f"<b>{label}</b> {lvl:,.2f}",
                annotation_position="right",
                annotation_font=dict(size=9, color=color),
                row=1, col=1,
            )
        for h in list(vp.get("hvz", []))[:3]:
            fig.add_hrect(
                y0=h * 0.9992, y1=h * 1.0008,
                fillcolor="rgba(249,115,22,0.10)",
                line_color="rgba(249,115,22,0.40)", line_width=1.0,
                row=1, col=1,
            )
        for h in list(vp.get("hvn", []))[:5]:
            fig.add_hrect(
                y0=h * 0.9994, y1=h * 1.0006,
                fillcolor="rgba(139,92,246,0.05)",
                line_color="rgba(139,92,246,0.22)", line_width=0.5,
                row=1, col=1,
            )
        for lvn in list(vp.get("lvn", []))[:3]:
            fig.add_hrect(
                y0=lvn * 0.9996, y1=lvn * 1.0004,
                fillcolor="rgba(239,68,68,0.04)",
                line_color="rgba(239,68,68,0.15)", line_width=0.5,
                row=1, col=1,
            )

    # ICT overlays
    if show_ict and pd_zones:
        poc = pd_zones["poc"]
        eq = pd_zones.get("eq_zone", 0)
        fig.add_hrect(
            y0=poc + eq, y1=pd_zones.get("premium_top", poc * 1.01),
            fillcolor="rgba(254,226,226,0.12)",
            line_color="rgba(239,68,68,0.12)", line_width=0.5,
            annotation_text="Premium", annotation_position="top left",
            annotation_font=dict(size=9, color="#dc2626"), row=1, col=1,
        )
        fig.add_hrect(
            y0=pd_zones.get("discount_bottom", poc * 0.99), y1=poc - eq,
            fillcolor="rgba(220,252,231,0.12)",
            line_color="rgba(34,197,94,0.12)", line_width=0.5,
            annotation_text="Discount", annotation_position="bottom left",
            annotation_font=dict(size=9, color="#16a34a"), row=1, col=1,
        )

    # FIX: manipulation candle markers — use boolean mask directly, not
    # conditional column selection inside df[] which raises ValueError
    if show_manip and "manip_bull" in df.columns:
        bull_col = "manip_bull_vol" if "manip_bull_vol" in df.columns else "manip_bull"
        bear_col = "manip_bear_vol" if "manip_bear_vol" in df.columns else "manip_bear"

        mb_bull = df[df[bull_col].astype(bool)]
        if not mb_bull.empty:
            fig.add_trace(go.Scatter(
                x=mb_bull.index, y=mb_bull["low"] * 0.9992,
                mode="markers", name="Manip ▲",
                marker=dict(
                    symbol="triangle-up", size=8, color="#ef4444",
                    opacity=0.80, line=dict(width=1, color="white"),
                ),
            ), row=1, col=1)

        mb_bear = df[df[bear_col].astype(bool)]
        if not mb_bear.empty:
            fig.add_trace(go.Scatter(
                x=mb_bear.index, y=mb_bear["high"] * 1.0008,
                mode="markers", name="Manip ▼",
                marker=dict(
                    symbol="triangle-down", size=8, color="#ef4444",
                    opacity=0.80, line=dict(width=1, color="white"),
                ),
            ), row=1, col=1)

    # Signal markers
    for s in signals:
        color = COLORS["bull"] if s["direction"] == "LONG" else COLORS["bear"]
        sym = "triangle-up" if s["direction"] == "LONG" else "triangle-down"
        fig.add_trace(go.Scatter(
            x=[df.index[-1]], y=[s["entry"]],
            mode="markers+text",
            name=f"▶ {s['direction']}",
            marker=dict(symbol=sym, size=18, color=color,
                        line=dict(width=2, color="white")),
            text=f"  {s['rr']}×R",
            textposition="middle right",
            textfont=dict(size=10, color=color, family="Inter"),
        ), row=1, col=1)
        for y_val, lbl, lc, ld in [
            (s["stop_loss"], "SL", "#dc2626", "dot"),
            (s["tp1"], "TP1", "#16a34a", "dash"),
            (s["tp2"], "TP2", "#16a34a", "dashdot"),
        ]:
            fig.add_hline(
                y=y_val, line_color=lc, line_dash=ld, line_width=1.0,
                annotation_text=lbl, annotation_position="left",
                annotation_font=dict(size=8, color=lc), row=1, col=1,
            )

    # Delta bars
    d_colors = [
        COLORS["delta_b"] if d >= 0 else COLORS["delta_s"]
        for d in df["delta"]
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df["delta"], name="Delta",
        marker_color=d_colors, opacity=0.75, showlegend=False,
    ), row=2, col=1)
    fig.add_hline(y=0, line_color="#94a3b8", line_width=0.8, row=2, col=1)

    # CVD
    fig.add_trace(go.Scatter(
        x=df.index, y=df["cvd"], name="CVD",
        line=dict(color=COLORS["cvd"], width=1.8),
        fill="tozeroy", fillcolor="rgba(139,92,246,0.08)",
        showlegend=False,
    ), row=3, col=1)
    fig.add_hline(y=0, line_color="#94a3b8", line_width=0.8, row=3, col=1)

    # Imbalance
    i_colors = [
        COLORS["bull"] if r > 1 else COLORS["bear"]
        for r in df["imb_ratio"]
    ]
    fig.add_trace(go.Bar(
        x=df.index, y=df["imb_ratio"], name="Imbalance",
        marker_color=i_colors, opacity=0.65, showlegend=False,
    ), row=4, col=1)
    for y_ref, color, label in [
        (3, COLORS["bull"], "3×"),
        (0.33, COLORS["bear"], "0.33×"),
    ]:
        fig.add_hline(
            y=y_ref, line_color=color, line_dash="dot", line_width=1.0,
            annotation_text=label, annotation_font_size=9,
            annotation_position="right", row=4, col=1,
        )

    fig.update_layout(
        **PLOTLY_LAYOUT, height=780,
        legend=dict(
            orientation="h", y=1.015, x=0, font_size=9,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#e2e8f0", borderwidth=1,
        ),
    )
    for row in range(1, 5):
        fig.update_yaxes(gridcolor=COLORS["grid"], row=row, col=1, tickfont_size=10)
    return fig


def build_vp_chart(vp: dict, title: str = "Volume Profile") -> go.Figure:
    if not vp:
        return go.Figure()

    colors = []
    for p in vp["centers"]:
        if abs(p - vp["poc"]) <= vp["bin_w"]:
            colors.append(COLORS["poc"])
        elif vp["val"] <= p <= vp["vah"]:
            colors.append(COLORS["va"])
        elif any(abs(p - h) <= vp["bin_w"] * 1.5 for h in vp.get("hvz", [])):
            colors.append(COLORS["hvz"])
        elif any(abs(p - h) <= vp["bin_w"] * 1.5 for h in vp.get("hvn", [])):
            colors.append(COLORS["hvn"])
        else:
            colors.append("#94a3b8")

    conf = vp.get("shape_confidence", 0)
    fig = go.Figure(go.Bar(
        x=vp["profile"], y=vp["centers"], orientation="h",
        marker_color=colors, opacity=0.80, name="Volume",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=340, showlegend=False,
        title=dict(
            text=(
                f"{title}  <span style='font-size:10px;color:#64748b'>"
                f"[{vp.get('shape', '?')} {conf:.0%}]</span>"
            ),
            font_size=12,
        ),
        xaxis_title="Volume", yaxis_title="Price",
        yaxis=dict(tickformat=",.2f", tickfont_size=10),
    )
    for y_ref, color, label in [
        (vp["poc"], COLORS["poc"], "POC"),
        (vp["vah"], COLORS["va"], "VAH"),
        (vp["val"], COLORS["va"], "VAL"),
    ]:
        fig.add_hline(
            y=y_ref, line_color=color, line_dash="dash", line_width=1.4,
            annotation_text=f"<b>{label}</b>",
            annotation_font=dict(size=9, color=color),
        )
    return fig


def build_shape_gauge(
    profile: np.ndarray, shape: str, confidence: float = 0
) -> go.Figure:
    n = len(profile)
    third = n // 3
    total = profile.sum() + 1e-9
    lower = profile[:third].sum()
    mid = profile[third: 2 * third].sum()
    upper = profile[2 * third:].sum()

    fig = go.Figure(go.Bar(
        x=[lower / total * 100, mid / total * 100, upper / total * 100],
        y=["Lower ⅓", "Middle ⅓", "Upper ⅓"],
        orientation="h",
        marker_color=["#3b82f6", "#94a3b8", "#f59e0b"],
        text=[f"{v / total * 100:.1f}%" for v in [lower, mid, upper]],
        textposition="inside",
    ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=150, showlegend=False,
        title=dict(
            text=f"<b>{shape}</b>  |  confidence {confidence:.0%}",
            font_size=11,
        ),
        xaxis=dict(range=[0, 100], title="% of total volume"),
    )
    return fig


def build_gate_cards(gate_result: dict) -> str:
    if not gate_result or "gates" not in gate_result:
        return "<p>No gate data.</p>"

    gates_cfg = [
        ("gate1", "📍", "LEVEL", "VP structural node"),
        ("gate2", "🥇", "FIRST-TEST", "Dale single-visit"),
        ("gate3", "🕯️", "MANIP CANDLE", "ICT rejection"),
        ("gate4", "🌊", "ORDER FLOW", "Delta / CVD / Absorption"),
    ]

    cards = []
    for key, icon, title, sub in gates_cfg:
        g = gate_result["gates"].get(key, {})
        passed = g.get("passed", False)
        prox = g.get("proximity", 0.0)
        detail = g.get("detail", "")

        if passed:
            css = "gate-pass"
            pct_cls = "gate-pct-pass"
            pct_txt = "PASS ✓"
        elif prox >= 50:
            css = "gate-near"
            pct_cls = "gate-pct-near"
            pct_txt = f"{prox:.0f}% close"
        else:
            css = "gate-fail"
            pct_cls = "gate-pct-fail"
            pct_txt = f"{prox:.0f}%"

        cards.append(f"""
        <div class="gate-card {css}">
            <div class="gate-icon">{icon}</div>
            <div class="gate-title">{title}</div>
            <div class="gate-sub">{sub}</div>
            <div class="gate-pct {pct_cls}">{pct_txt}</div>
            <div class="gate-sub" style="margin-top:6px;font-size:.72rem">{detail}</div>
        </div>""")

    score = gate_result.get("score", 0)
    passed_all = gate_result.get("passed", False)
    badge_color = "green" if passed_all else "orange" if score >= 2 else "red"
    header = (
        f'<span class="badge badge-{badge_color}">'
        f'{"ALL 4 GATES ✓" if passed_all else f"{score}/4 gates"}</span>'
    )
    detail_text = gate_result["gates"].get("gate1", {}).get("detail", "")
    return f"""
    <div style="margin-bottom:8px">{header}</div>
    <div class="gate-row">{"".join(cards)}</div>
    <div style="font-size:.78rem;color:#64748b;margin-top:6px">{detail_text}</div>
    """


def build_decision_tree(
    market_state: str,
    vp: dict,
    regime: dict,
    signals: List[dict],
    shape: str,
) -> str:
    steps: List[tuple] = []
    blocked = market_state in ("CHOP — AVOID",) or regime.get("regime") == "EXTREME"

    s1_status = "wait" if blocked else "done"
    steps.append((
        "1", "Market Scan",
        f"State: {market_state}  ·  Regime: {regime.get('regime', '?')}",
        s1_status,
        "⛔ Untradeable" if blocked else "✓ Tradeable conditions",
    ))

    if blocked:
        steps.append(("2", "Bias", "Skipped", "skip", ""))
    else:
        meta = SHAPE_META.get(shape, SHAPE_META["Unknown"])
        conf = vp.get("shape_confidence", 0)
        steps.append((
            "2", "Bias",
            f"Profile: {shape} ({conf:.0%} conf)  ·  Bias: {meta['bias']}",
            "done", meta["bias"],
        ))

    if blocked:
        steps.append(("3", "VP Level", "Skipped", "skip", ""))
    else:
        n_hvn = len(vp.get("hvn", []))
        n_hvz = len(vp.get("hvz", []))
        steps.append((
            "3", "VP Level",
            f"HVN: {n_hvn}  ·  HVZ: {n_hvz}  ·  POC: ${vp.get('poc', 0):,.2f}",
            "done", "Levels identified",
        ))

    ft_sigs = [s for s in signals if s.get("first_test")]
    if blocked:
        steps.append(("4", "First-Test", "Skipped", "skip", ""))
    elif ft_sigs:
        steps.append(("4", "First-Test",
                       "First-test zone(s) available", "done", "Highest probability"))
    elif signals:
        steps.append(("4", "First-Test",
                       "Re-tests only — lower probability", "wait",
                       "Consider reducing size"))
    else:
        steps.append(("4", "First-Test",
                       "No zones currently tested", "wait",
                       "Waiting for zone touch"))

    manip_sigs = [s for s in signals if s.get("manip_candle")]
    if blocked:
        steps.append(("5", "Manip Candle", "Skipped", "skip", ""))
    elif manip_sigs:
        steps.append(("5", "Manip Candle",
                       "ICT candle confirmed on signal bar", "done",
                       "Rejection confirmed"))
    else:
        steps.append(("5", "Manip Candle",
                       "No manipulation candle at current bar", "wait", "Monitoring"))

    if blocked:
        steps.append(("6", "Order Flow", "Skipped", "skip", ""))
    elif signals:
        detail = "  |  ".join(
            f"{s['direction']} {s['level']} OF:{s.get('of_score', 0)}/4"
            for s in signals[:3]
        )
        steps.append(("6", "Order Flow", detail, "done", "OF confirmed"))
    else:
        steps.append(("6", "Order Flow",
                       "Waiting for delta-shift / absorption / CVD div",
                       "wait", "Monitoring"))

    if signals:
        sig_summary = ", ".join(
            f"{s['direction']} {s['level']} ({s['rr']}×)"
            for s in signals[:3]
        )
        steps.append((
            "7", "Execute",
            f"{len(signals)} signal(s): {sig_summary}",
            "done", "READY",
        ))
    elif blocked:
        steps.append(("7", "Execute", "Blocked", "skip", ""))
    else:
        steps.append(("7", "Execute",
                       "Insufficient gates — continue monitoring",
                       "wait", "Waiting"))

    icon_map = {"done": "✓", "active": "●", "wait": "⏳", "skip": "—"}
    html_rows = []
    for num, title, detail, status, note in steps:
        note_html = (
            f"&nbsp;<span style='color:#64748b;font-weight:400'>— {note}</span>"
            if note else ""
        )
        html_rows.append(f"""
        <div class="step-card step-{status}">
            <span class="step-num step-num-{status}">{icon_map[status]}</span>
            <div>
                <div style="font-weight:600;font-size:.88rem">
                    Step {num}: {title}{note_html}
                </div>
                <div style="font-size:.78rem;color:#64748b;margin-top:2px">{detail}</div>
            </div>
        </div>""")

    return f'<div style="max-width:860px">{"".join(html_rows)}</div>'


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════
def main() -> None:
    # ── SIDEBAR ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("## ⚡ Alpha VP-ICT v3.2")
        st.caption("VP · OF · ICT/SMC Fusion Engine")
        st.markdown("---")

        exchange_id = st.selectbox(
            "Exchange",
            ["bybit", "kucoin", "okx", "binance"],
            index=0,
            help="Choose your data source. Binance may be blocked in some regions.",
        )
        # Eagerly init the exchange so errors surface immediately
        exchange = get_exchange(exchange_id)
        if exchange is None:
            st.error("Could not initialise exchange.")
            st.stop()

        symbol = st.selectbox("Asset", SYMBOLS)
        timeframe = st.selectbox(
            "Primary Timeframe", TIMEFRAMES, index=2,
            format_func=lambda x: f"{TF_LABELS[x]}  ({x})",
        )
        limit = st.slider(
            "Candle History", 100, 1000,
            TF_LIMITS.get(timeframe, 200), 50,
        )

        st.markdown("---")
        st.markdown("**Risk Settings**")
        equity = st.number_input("Equity ($)", 1_000, 1_000_000, 20_000, 500)
        risk_pct = st.slider("Risk per Trade (%)", 0.25, 2.0, 1.0, 0.25)
        min_rr = st.slider("Min R:R", 1.0, 3.0, 1.5, 0.25)

        st.markdown("---")
        st.markdown("**Filters**")
        require_ft = st.checkbox("First-Test Only", value=False)
        strict_manip = st.checkbox("Strict Manip (vol-confirm)", value=True)
        gate1_bars = st.slider(
            "Gate 1 look-back (bars)", 1, 10, 3,
            help="How many recent bars to check for zone touch.",
        )

        st.markdown("---")
        st.markdown("**Chart Options**")
        show_vwap = st.checkbox("VWAP + 1SD", value=True)
        show_ict = st.checkbox("ICT Overlays (FVG + PD)", value=False)
        show_manip = st.checkbox("Manip Candle Markers", value=True)
        vp_bins = st.slider("VP Bins", 50, 200, 100, 10)

        st.markdown("---")
        scan_tfs = st.multiselect(
            "Multi-TF Scan", TIMEFRAMES,
            default=["15m", "1h", "4h", "1d"],
            format_func=lambda x: TF_LABELS[x],
        )

        st.markdown("---")
        if st.button("🔄 Refresh", type="primary", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        st.caption(f"UTC {datetime.utcnow().strftime('%H:%M:%S')}")

    # ── HEADER ────────────────────────────────────────────────────────────────
    hc1, hc2 = st.columns([4, 1])
    with hc1:
        st.markdown(
            '<div class="fusion-header">Alpha VP-ICT Fusion v3.2</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="fusion-sub">{symbol}  ·  {TF_LABELS.get(timeframe, timeframe)}  ·  '
            f'4-Gate Filter  ·  Dale First-Test {"ON" if require_ft else "OFF"}  ·  '
            f'Manip {"Strict" if strict_manip else "Basic"}  ·  '
            f'Source: {exchange_id.upper()}</div>',
            unsafe_allow_html=True,
        )
    with hc2:
        st.markdown(
            f"<div style='text-align:right;color:#94a3b8;font-size:.78rem;margin-top:18px'>"
            f"{datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}</div>",
            unsafe_allow_html=True,
        )

    # ── DATA PIPELINE ─────────────────────────────────────────────────────────
    with st.spinner("Loading data…"):
        # FIX: pass exchange_id string, not exchange object
        df_raw = fetch_ohlcv(exchange_id, symbol, timeframe, limit)

    if df_raw.empty:
        st.error("Could not load market data. Try a different exchange or asset.")
        return

    df = compute_order_flow(df_raw)
    df = detect_manipulation_candles(df)
    df = detect_fvg(df)
    df = detect_bos(df)
    df = detect_order_blocks(df)

    if len(df) < 20:
        st.warning("Not enough data after processing.")
        return

    vp = compute_vp(df, vp_bins)
    if not vp:
        st.error("VP computation failed — price range may be too narrow.")
        return

    regime = detect_regime(df)
    pd_zones = compute_pd_zones(vp)
    market_state, market_color = classify_market(df, vp)
    signals = detect_signals(
        df, vp, regime, min_rr, require_ft, strict_manip, gate1_bars
    )
    cur = df.iloc[-1]
    cur_price = float(cur["close"])
    atr_val = float(cur["atr"])
    price_chg = (
        (cur_price / float(df["close"].iloc[-2]) - 1) * 100
        if len(df) > 1 else 0.0
    )
    shape = vp.get("shape", "Unknown")
    shape_conf = vp.get("shape_confidence", 0.0)
    shape_meta = SHAPE_META.get(shape, SHAPE_META["Unknown"])
    regime_meta = REGIME_META.get(regime.get("regime", "NORMAL"), REGIME_META["NORMAL"])

    # ── KPI ROW ───────────────────────────────────────────────────────────────
    k_cols = st.columns(9)
    kpis = [
        ("Price", f"${cur_price:,.2f}", f"{price_chg:+.2f}%"),
        ("POC", f"${vp.get('poc', 0):,.2f}", ""),
        ("VAH", f"${vp.get('vah', 0):,.2f}", ""),
        ("VAL", f"${vp.get('val', 0):,.2f}", ""),
        ("ATR(14)", f"${atr_val:,.2f}", f"pct {regime.get('atr_pct', 0):.0%}"),
        (
            "CVD",
            f"{'▲' if float(cur.get('cvd', 0)) >= 0 else '▼'} "
            f"{abs(float(cur.get('cvd', 0))):,.0f}",
            "",
        ),
        ("HVZ", str(len(vp.get("hvz", []))), ""),
        ("Signals", str(len(signals)), f"RR≥{min_rr}×"),
        ("Regime", regime.get("regime", "?"), f"×{regime.get('size_mult', 1.0)}"),
    ]
    for col, (label, val, delta) in zip(k_cols, kpis):
        col.metric(label, val, delta or None)

    # Badge row
    st.markdown(
        f'Market: <span class="badge badge-{market_color}">{market_state}</span>'
        f"&nbsp;&nbsp;"
        f'Profile: <span class="badge" style="background:{shape_meta["color"]}; '
        f'color:{shape_meta["text"]};border:1px solid {shape_meta["border"]}">'
        f'{shape} — {shape_meta["bias"]}</span>'
        f"&nbsp;&nbsp;"
        f'Regime: <span class="badge {regime_meta["badge"]}">'
        f'{regime.get("regime", "?")}</span>',
        unsafe_allow_html=True,
    )

    # Invalidation alerts
    sev_map = {"CRITICAL": "#dc2626", "HIGH": "#f59e0b", "MEDIUM": "#64748b"}
    for s in signals:
        for inv in check_invalidation(df, vp, s):
            c = sev_map.get(inv["severity"], "#94a3b8")
            st.markdown(
                f'<div class="inv-box" style="border-color:{c}">'
                f'<b style="color:{c}">{inv["severity"]}: {inv["type"]}</b>'
                f" — {s['direction']} {s['level']}<br>"
                f'<span style="font-size:.8rem">{inv["desc"]}</span></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── TABS ──────────────────────────────────────────────────────────────────
    (t_chart, t_gates, t_tree, t_sigs, t_mtf,
     t_risk, t_journal, t_guide) = st.tabs([
        "📈 Chart", "🔑 4-Gate Monitor", "🌲 Decision Tree",
        "🎯 Signals", "🗂️ Multi-TF", "💰 Risk Calc",
        "📒 Journal", "📖 Guide",
    ])

    # ── CHART TAB ─────────────────────────────────────────────────────────────
    with t_chart:
        ch_col, vp_col = st.columns([3, 1])
        with ch_col:
            fig_price = build_price_chart(
                df, vp, pd_zones, signals, symbol, timeframe,
                show_vwap=show_vwap, show_ict=show_ict, show_manip=show_manip,
            )
            st.plotly_chart(fig_price, use_container_width=True, key="price_chart")

        with vp_col:
            st.markdown("#### Volume Profile")
            fig_vp = build_vp_chart(vp, TF_LABELS.get(timeframe, timeframe))
            st.plotly_chart(fig_vp, use_container_width=True, key="vp_chart")

            st.markdown(f"""
| Level | Price |
|---|---|
| **POC** | `${vp['poc']:,.2f}` |
| **VAH** | `${vp['vah']:,.2f}` |
| **VAL** | `${vp['val']:,.2f}` |
| HVN count | {len(vp.get('hvn', []))} |
| HVZ count | {len(vp.get('hvz', []))} |
| Shape | **{shape}** ({shape_conf:.0%}) |
""")
            fig_gauge = build_shape_gauge(vp["profile"], shape, shape_conf)
            st.plotly_chart(fig_gauge, use_container_width=True, key="shape_gauge")

            if pd_zones:
                st.markdown("#### Premium / Discount")
                st.markdown(f"""
- **Premium** above `${pd_zones['premium_start']:,.2f}`
- **Discount** below `${pd_zones['discount_end']:,.2f}`
- **EQ** `${pd_zones['poc']:,.2f}` ± `${pd_zones['eq_zone']:,.2f}`
""")

    # ── 4-GATE MONITOR TAB ────────────────────────────────────────────────────
    with t_gates:
        st.markdown("### 4-Gate Entry Monitor")
        st.caption("Real-time proximity scores for the nearest VP zone.")
        g_col1, g_col2 = st.columns(2)

        for col, direction in zip([g_col1, g_col2], ["LONG", "SHORT"]):
            with col:
                st.markdown(f"**{direction} setup**")
                gp = scan_gate_proximity(df, vp, direction, strict_manip, gate1_bars)
                if gp:
                    st.markdown(build_gate_cards(gp), unsafe_allow_html=True)
                    st.caption(
                        f"Zone: {gp.get('zone_label', '?')}  ·  "
                        f"Score: {gp.get('score', 0)}/4"
                    )
                else:
                    st.info("No zones available.")

        st.markdown("---")
        st.markdown("#### Active Signals — Gate Detail")
        if signals:
            for i, s in enumerate(signals):
                with st.expander(
                    f"{'🟢' if s['direction'] == 'LONG' else '🔴'} "
                    f"{s['direction']}  ·  {s['level']}  ·  {s['rr']}×R:R  ·  "
                    f"{'1st-Test ✓' if s.get('first_test') else 'Re-test'}",
                    expanded=(i == 0),
                ):
                    st.markdown(
                        build_gate_cards({
                            "passed": s["gate_score"] == 4,
                            "score": s["gate_score"],
                            "gates": s["gates"],
                        }),
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"""
| | |
|---|---|
| Entry | `${s['entry']:,.2f}` |
| Stop | `${s['stop_loss']:,.2f}` |
| TP1 (40%) | `${s['tp1']:,.2f}`  R:R {_rr(s['entry'], s['stop_loss'], s['tp1'])}× |
| TP2 (35%) | `${s['tp2']:,.2f}`  R:R {_rr(s['entry'], s['stop_loss'], s['tp2'])}× |
| TP3 (25%) | `${s['tp3']:,.2f}`  R:R {_rr(s['entry'], s['stop_loss'], s['tp3'])}× |
| Shape | {s.get('shape', '?')} ({s.get('shape_conf', 0):.0%}) |
| Regime | {s.get('regime', '?')}  ×{s.get('size_mult', 1.0)} size |
""")
        else:
            st.markdown("#### No signals — what's missing?")
            all_zones = (
                [(float(z), f"HVZ {z:.2f}") for z in vp.get("hvz", [])]
                + [(float(z), f"HVN {z:.2f}") for z in vp.get("hvn", [])]
                + [(float(vp["val"]), f"VAL {vp['val']:.2f}")]
                + [(float(vp["vah"]), f"VAH {vp['vah']:.2f}")]
            )
            if all_zones:
                nearest_z, nearest_l = min(
                    all_zones, key=lambda t: abs(cur_price - t[0])
                )
                dist_pct = abs(cur_price - nearest_z) / cur_price * 100
                n_tests = count_zone_tests(df, nearest_z)
                st.info(
                    f"Nearest zone: **{nearest_l}** at `${nearest_z:,.2f}` "
                    f"({dist_pct:.2f}% away, tested {n_tests}×)"
                )
                for direction in ["LONG", "SHORT"]:
                    gp = run_4_gate_filter(
                        df, vp, nearest_z, direction,
                        strict_manip=strict_manip, gate1_bars=gate1_bars,
                    )
                    st.markdown(f"**{direction}**")
                    st.markdown(build_gate_cards(gp), unsafe_allow_html=True)

    # ── DECISION TREE TAB ─────────────────────────────────────────────────────
    with t_tree:
        st.markdown("### 7-Step Decision Tree")
        st.markdown(
            build_decision_tree(market_state, vp, regime, signals, shape),
            unsafe_allow_html=True,
        )
        st.markdown("""
| Step | Action | Pass Condition | Skip When |
|------|--------|---------------|-----------|
| 1 | Market Scan | Not CHOP / not EXTREME regime | — |
| 2 | Bias | Profile shape classified | Unclassified |
| 3 | VP Level | HVN / HVZ / VA boundary present | No levels |
| 4 | First-Test | Zone visited ≤ 1 time | Only re-tests |
| 5 | Manip Candle | ICT pattern on last 3 bars | No pattern |
| 6 | Order Flow | ≥ 2 / 4 OF signals | No signals |
| 7 | Execute | All 4 gates pass + R:R ≥ min | Any gate fail |
""")

    # ── SIGNALS TAB ───────────────────────────────────────────────────────────
    with t_sigs:
        st.markdown("### Signal Scanner — All Timeframes")
        with st.spinner("Scanning…"):
            all_sigs: List[dict] = []
            for tf in (scan_tfs or TIMEFRAMES[:4]):
                try:
                    df_tf = fetch_ohlcv(
                        exchange_id, symbol, tf, TF_LIMITS.get(tf, 200)
                    )
                    if df_tf.empty:
                        continue
                    df_tf = compute_order_flow(df_tf)
                    df_tf = detect_manipulation_candles(df_tf)
                    df_tf = detect_fvg(df_tf)
                    reg = detect_regime(df_tf)
                    vp_tf = compute_vp(df_tf)
                    if not vp_tf:
                        continue
                    for s in detect_signals(
                        df_tf, vp_tf, reg, min_rr, require_ft,
                        strict_manip, gate1_bars
                    ):
                        s["tf"] = tf
                        all_sigs.append(s)
                    time.sleep(0.15)  # rate-limit
                except Exception:
                    pass

        if all_sigs:
            base = symbol.split("/")[0]
            for s in all_sigs:
                css = "sig-long" if s["direction"] == "LONG" else "sig-short"
                d_badge = badge(
                    s["direction"],
                    "green" if s["direction"] == "LONG" else "red",
                )
                sz, nt, _ = calc_position(
                    equity, risk_pct, s["entry"], s["stop_loss"],
                    s.get("size_mult", 1.0),
                )
                st.markdown(f"""
<div class="signal-box {css}">
  <b>{s['strategy']}</b> {d_badge}
  &nbsp;{badge(TF_LABELS.get(s.get('tf', ''), s.get('tf', '')), 'gray')}
  &nbsp;{badge(s['level'], 'gray')}
  &nbsp;{badge(f"R:R {s['rr']}×", 'blue')}
  &nbsp;{zone_test_badge(s.get('zone_tests', 0))}
  &nbsp;{badge("HVZ ★", "orange") if s.get("is_hvz") else ""}
  &nbsp;{badge("Manip ✓", "red") if s.get("manip_candle") else ""}
  &nbsp;{badge(f"{s['gate_score']}/4 gates", "green" if s['gate_score'] == 4 else "orange")}
  <br>
  <span style="font-size:.85rem">
    Entry <b>${s['entry']:,.2f}</b> &nbsp;|&nbsp;
    SL <b>${s['stop_loss']:,.2f}</b> &nbsp;|&nbsp;
    TP1 <b>${s['tp1']:,.2f}</b> (40%) &nbsp;|&nbsp;
    TP2 <b>${s.get('tp2', 0):,.2f}</b> (35%) &nbsp;|&nbsp;
    TP3 <b>${s.get('tp3', 0):,.2f}</b> (25%)
  </span><br>
  <span style="font-size:.80rem;color:#475569">
    Size <b>{sz:.4f} {base}</b> (${nt:,.2f}) &nbsp;·&nbsp;
    {s.get('shape', '?')} {s.get('shape_conf', 0):.0%} &nbsp;·&nbsp;
    {s.get('detail', '')}
  </span>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(
                '<div class="signal-box sig-none">'
                "<b>No active signals across selected timeframes</b><br>"
                '<span style="font-size:.84rem;color:#64748b">'
                "Check the 4-Gate Monitor tab to see proximity scores "
                "and understand what is missing.</span></div>",
                unsafe_allow_html=True,
            )

    # ── MULTI-TF TAB ──────────────────────────────────────────────────────────
    with t_mtf:
        st.markdown("### Multi-Timeframe Analysis")
        if not scan_tfs:
            st.info("Select timeframes in the sidebar.")
        else:
            with st.spinner("Running multi-TF analysis…"):
                # FIX: pass exchange_id string (not object)
                mtf_df = mtf_summary(exchange_id, symbol, scan_tfs, min_rr)

            if not mtf_df.empty:
                def _style_state(v: str) -> str:
                    if "TRENDING UP" in v:
                        return "background:#dcfce7;color:#166534;font-weight:600"
                    if "TRENDING DOWN" in v:
                        return "background:#fee2e2;color:#991b1b;font-weight:600"
                    if "AVOID" in v:
                        return "background:#ffedd5;color:#9a3412;font-weight:600"
                    if "bullish" in v:
                        return "background:#dbeafe;color:#1e40af"
                    if "bearish" in v:
                        return "background:#f3e8ff;color:#6b21a8"
                    return ""

                def _style_shape(v: str) -> str:
                    m = {
                        "P-shape": "background:#dcfce7;color:#166534",
                        "b-shape": "background:#fee2e2;color:#991b1b",
                        "D-shape": "background:#dbeafe;color:#1e40af",
                        "B-shape": "background:#f3e8ff;color:#6b21a8",
                    }
                    return m.get(v, "")

                def _style_regime(v: str) -> str:
                    m = {
                        "EXTREME": "background:#fef2f2;color:#dc2626;font-weight:600",
                        "VOLATILE": "background:#fee2e2;color:#991b1b",
                        "QUIET": "background:#f1f5f9;color:#64748b",
                        "NORMAL": "background:#dcfce7;color:#166534",
                    }
                    return m.get(v, "")

                st.dataframe(
                    mtf_df.style
                    .map(_style_state, subset=["State"])
                    .map(_style_shape, subset=["Shape"])
                    .map(_style_regime, subset=["Regime"]),
                    use_container_width=True, hide_index=True, height=280,
                )

                states = mtf_df["State"].tolist()
                shapes = mtf_df["Shape"].tolist()
                total = len(states)
                bull = sum(1 for s in states if "UP" in s or "bullish" in s)
                bear = sum(1 for s in states if "DOWN" in s or "bearish" in s)

                ac = st.columns(4)
                ac[0].metric("Bullish TFs", f"{bull}/{total}")
                ac[1].metric("Bearish TFs", f"{bear}/{total}")
                ac[2].metric("P-shapes", sum(1 for s in shapes if "P" in s))
                ac[3].metric("b-shapes", sum(1 for s in shapes if "b" in s))
                bias = (
                    "LONG" if bull / max(total, 1) > 0.6
                    else "SHORT" if bear / max(total, 1) > 0.6
                    else "MIXED"
                )
                st.markdown(f"**Multi-TF directional bias: `{bias}`**")

                st.markdown("#### Profiles by Timeframe")
                disp_tfs = scan_tfs[:4]
                vp_cols = st.columns(len(disp_tfs))
                for col, tf in zip(vp_cols, disp_tfs):
                    with col:
                        df_tf = fetch_ohlcv(
                            exchange_id, symbol, tf, TF_LIMITS.get(tf, 100)
                        )
                        if not df_tf.empty:
                            vp_tf = compute_vp(df_tf, 60)
                            if vp_tf:
                                st.plotly_chart(
                                    build_vp_chart(vp_tf, TF_LABELS.get(tf, tf)),
                                    use_container_width=True, key=f"vp_{tf}",
                                )

    # ── RISK CALCULATOR TAB ───────────────────────────────────────────────────
    with t_risk:
        st.markdown("### Position Size & Risk Calculator")
        st.caption(
            f"Regime: {regime.get('regime', '?')}  ·  "
            f"Size multiplier ×{regime.get('size_mult', 1.0)}"
        )
        r1, r2 = st.columns(2)
        with r1:
            r_entry = st.number_input("Entry ($)", value=float(cur_price), format="%.4f")
            r_stop = st.number_input(
                "Stop ($)", value=float(cur_price - 1.5 * atr_val), format="%.4f"
            )
            r_tp1 = st.number_input(
                "TP1 ($) 40%", value=float(vp.get("poc", cur_price * 1.01)), format="%.4f"
            )
            r_tp2 = st.number_input(
                "TP2 ($) 35%", value=float(vp.get("vah", cur_price * 1.02)), format="%.4f"
            )
            r_tp3 = st.number_input(
                "TP3 ($) 25%", value=float(cur_price * 1.035), format="%.4f"
            )
            st.caption(f"ATR stop suggestion: ${cur_price - 1.5 * atr_val:,.2f} (1.5× ATR)")

        with r2:
            sz, nt, sp = calc_position(
                equity, risk_pct, r_entry, r_stop, regime.get("size_mult", 1.0)
            )
            risk_usd = equity * risk_pct / 100.0 * regime.get("size_mult", 1.0)
            base = symbol.split("/")[0]
            m1, m2 = st.columns(2)
            m1.metric("Risk ($)", f"${risk_usd:,.2f}",
                       f"{risk_pct}% ×{regime.get('size_mult', 1.0)}")
            m2.metric("Size", f"{sz:.4f} {base}")
            m1.metric("Notional", f"${nt:,.2f}")
            m2.metric("Stop dist", f"{sp:.3f}%")

            for tp_val, label, pct in [
                (r_tp1, "TP1 R:R (40%)", "40%"),
                (r_tp2, "TP2 R:R (35%)", "35%"),
                (r_tp3, "TP3 R:R (25%)", "25%"),
            ]:
                rr_val = _rr(r_entry, r_stop, tp_val)
                ok = rr_val >= min_rr
                m1.metric(
                    label, f"{rr_val:.2f}×",
                    f"{pct}  {'✓' if ok else '✗'}",
                    delta_color="normal" if ok else "inverse",
                )

            w_rr = (
                _rr(r_entry, r_stop, r_tp1) * 0.40
                + _rr(r_entry, r_stop, r_tp2) * 0.35
                + _rr(r_entry, r_stop, r_tp3) * 0.25
            )
            st.metric("Weighted R:R", f"{w_rr:.2f}×", "40/35/25 split")

        st.markdown("#### Scaling Table")
        rows_scale = []
        for r in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]:
            s_, n_, _ = calc_position(
                equity, r, r_entry, r_stop, regime.get("size_mult", 1.0)
            )
            rows_scale.append({
                "Risk %": f"{r}%",
                "Risk $": f"${equity * r / 100 * regime.get('size_mult', 1.0):,.2f}",
                f"Size({base})": f"{s_:.4f}",
                "Notional": f"${n_:,.2f}",
                "TP1 Profit": f"${s_ * abs(r_tp1 - r_entry):,.2f}",
                "TP2 Profit": f"${s_ * abs(r_tp2 - r_entry):,.2f}",
            })
        st.dataframe(
            pd.DataFrame(rows_scale), hide_index=True, use_container_width=True
        )

    # ── JOURNAL TAB ───────────────────────────────────────────────────────────
    with t_journal:
        st.markdown("### Trade Journal")
        if signals:
            for i, s in enumerate(signals):
                lbl = (
                    f"{'🟢' if s['direction'] == 'LONG' else '🔴'} "
                    f"{s['direction']}  ·  {s['level']}  ·  {s['rr']}×R:R"
                )
                with st.expander(lbl):
                    with st.form(f"jf_{i}"):
                        notes = st.text_input("Notes / context")
                        submitted = st.form_submit_button("💾 Save")
                        if submitted:
                            save_trade({
                                "ts": datetime.utcnow().isoformat(),
                                "symbol": symbol,
                                "strategy": s["strategy"],
                                "direction": s["direction"],
                                "entry": s["entry"],
                                "stop_loss": s["stop_loss"],
                                "tp1": s["tp1"],
                                "tp2": s.get("tp2", 0),
                                "tp3": s.get("tp3", 0),
                                "rr": s["rr"],
                                "first_test": int(s.get("first_test", False)),
                                "zone_tests": s.get("zone_tests", 0),
                                "prof_shape": s.get("shape", ""),
                                "manip_candle": int(s.get("manip_candle", False)),
                                "gate1_level": int(s["gates"]["gate1"]["passed"]),
                                "gate2_firsttest": int(s["gates"]["gate2"]["passed"]),
                                "gate3_manip": int(s["gates"]["gate3"]["passed"]),
                                "gate4_of": int(s["gates"]["gate4"]["passed"]),
                                "regime": s.get("regime", ""),
                                "notes": notes,
                            })
                            st.success("Saved ✓")
        else:
            st.info("No active signals to log.")

        st.markdown("#### Records")
        j_df = load_journal()
        if not j_df.empty:
            st.dataframe(j_df, use_container_width=True, hide_index=True, height=260)
            stats = journal_stats()
            if stats:
                jc = st.columns(5)
                jc[0].metric("Total", stats["total"])
                jc[1].metric("Avg R:R", f"{stats['avg_rr']:.2f}×")
                jc[2].metric("Long %", f"{stats['long_pct']:.1f}%")
                jc[3].metric("1st-Test %", f"{stats['first_test_pct']:.1f}%")
                jc[4].metric("Manip Candle %", f"{stats['manip_candle_pct']:.1f}%")

            if st.button("🗑️ Clear Journal"):
                conn = sqlite3.connect(DB_NAME)
                conn.execute("DELETE FROM journal")
                conn.commit()
                conn.close()
                st.rerun()

    # ── GUIDE TAB ─────────────────────────────────────────────────────────────
    with t_guide:
        st.markdown("### Strategy Reference Guide")
        g1, g2 = st.columns(2)
        with g1:
            st.markdown('<div class="guide-block">', unsafe_allow_html=True)
            st.markdown("""
**4-Gate Entry Filter**
All 4 gates must pass simultaneously for a valid entry signal.
| Gate | Rule | Threshold |
|------|------|-----------|
| 1 — Level | Zone touched in last N bars | N = sidebar slider (default 3) |
| 2 — First-Test | Zone visited ≤ 1 time | Dale's rule |
| 3 — Manip Candle | Wick/body ≥ 2×, body 0.1–0.5× ATR | vol-confirm optional |
| 4 — Order Flow | ≥ 2 of 4 OF signals | delta-shift, stk-imb, absorption, CVD div |
""")
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown('<div class="guide-block">', unsafe_allow_html=True)
            st.markdown("""
**Risk & Position Sizing**
- Stop: 1.5× ATR beyond the zone extreme
- TP1 (40%): Nearest VP structural level → move SL to breakeven
- TP2 (35%): VA boundary (VAH for longs, VAL for shorts)
- TP3 (25%): Extended target / LVN / 4× risk

**Regime Adjustments**
| Regime | Size | Notes |
|--------|------|-------|
| NORMAL   | ×1.0 | Full strategy |
| VOLATILE | ×0.5 | Widen stops to 2× ATR |
| QUIET    | ×0.75| Tighter targets |
| EXTREME  | ×0.0 | NO new trades |
""")
            st.markdown("</div>", unsafe_allow_html=True)

        with g2:
            st.markdown('<div class="guide-block">', unsafe_allow_html=True)
            st.markdown("""
**ICT / SMC Concepts**
| Concept | Definition |
|---------|------------|
| Manip Candle | Long wick (≥ 2× body), small body, one-sided rejection |
| FVG | 3-candle gap not yet filled — magnet level |
| BOS | Break of prior swing high/low — trend confirmation |
| Order Block | Last opposing candle before BOS |
| Premium | Above POC — institutional selling zone |
| Discount | Below POC — institutional buying zone |

**Profile Shape Bias**
| Shape | Bias | Trade |
|-------|------|-------|
| P-shape | Bullish | Buy pullbacks to lower HVZ |
| b-shape | Bearish | Sell rallies to upper HVZ |
| D-shape | Neutral | VA boundary fades only |
| B-shape | Mixed | Wait for breakout direction |
""")
            st.markdown("</div>", unsafe_allow_html=True)
            st.markdown('<div class="guide-block">', unsafe_allow_html=True)
            st.markdown("""
**Invalidation Conditions**
| Condition | Severity | Action |
|-----------|----------|--------|
| Close past stop | CRITICAL | Exit immediately |
| Close through zone | HIGH | Exit or reduce |
| CVD new extreme | HIGH | Monitor, consider exit |
| Stacked opposite imbalance | MEDIUM | Tighten stop |
| 3 consecutive adverse candles | MEDIUM | Review position |

> ⚠️ Disclaimer: Order flow metrics are proxied from OHLCV data.
> For production trading use tick-level footprint data.
> This is educational software — not financial advice.
""")
            st.markdown("</div>", unsafe_allow_html=True)
        st.caption(
            "Alpha VP-ICT Fusion Strategy v3.2 — educational use only. Not financial advice."
        )


if __name__ == "__main__":
    main()