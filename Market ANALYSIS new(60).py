"""

╔═════════════════════════════════════════════════════════════════════════════╗

║  STRATÉGIE PRO v7 — MACD + BB + VWAP + ML + ICT + FORCE INDEX + RISK MGR  ║

║  🚀 VERSION 2.0 — AVEC RISK MANAGEMENT + MACRO FILTER + POSITION SIZING   ║

║  5 Modèles ML · Graphique · Journal · ICT · Token persistant               ║

║  by 777gervais-dev | Intraday 2026 | PRODUCTION READY                     ║

╚═════════════════════════════════════════════════════════════════════════════╝

"""

 

import streamlit as st

import pandas as pd

import numpy as np

import requests

import json

import os

import time

import pickle

from datetime import datetime, timezone, timedelta

import warnings

from dataclasses import dataclass, field, asdict

from typing import Tuple, Dict, Optional, List

 

warnings.filterwarnings("ignore")

 

# ═══════════════════════════════════════════════════════════════════════════

# 🎯 MODULE 1: RISK MANAGER (Position Sizing + Drawdown)

# ═══════════════════════════════════════════════════════════════════════════

 

@dataclass

class RiskConfig:

    """Risk management configuration"""

    account_balance: float = 10000.0

    risk_per_trade: float = 0.01  # 1% max per trade

    max_account_risk: float = 0.05  # 5% per day

    kelly_fraction: float = 0.25  # 25% of Kelly

    max_position_size: float = 0.10  # 10% account max

    max_correlation: float = 0.7

    max_daily_dd: float = 0.20  # 20% max drawdown

    risk_reward_min: float = 1.5  # Min R:R ratio

 

 

class RiskManager:

    """Professional position sizing and risk tracking"""

    

    def __init__(self, config: RiskConfig):

        self.config = config

        self.trades_today = []

        self.daily_pnl = 0.0

        self.max_equity = config.account_balance

        self.current_equity = config.account_balance

        self.daily_loss = 0.0

        self.active_trades = {}

        

    def calc_kelly_position_size(

        self,

        entry_price: float,

        sl_price: float,

        win_rate: float,

        avg_win: float,

        avg_loss: float

    ) -> float:

        """Kelly Criterion position sizing"""

        if win_rate <= 0.5 or avg_loss <= 0:

            return 0

        

        edge = (win_rate * avg_win) - ((1 - win_rate) * avg_loss)

        if edge <= 0:

            return 0

        

        risk_reward = avg_win / avg_loss

        kelly_full = (win_rate * risk_reward - (1 - win_rate)) / risk_reward

        kelly_conservative = kelly_full * self.config.kelly_fraction

        kelly_conservative = max(0, min(0.25, kelly_conservative))

        

        position_size = self.config.account_balance * kelly_conservative

        position_size = min(

            position_size,

            self.config.account_balance * self.config.max_position_size

        )

        

        return max(0, position_size)

    

    def calc_position_size_volatility_adjusted(

        self,

        entry_price: float,

        sl_price: float,

        atr: float,

        current_equity: float,

        base_risk_pct: float = 0.01

    ) -> Tuple[float, float, str]:

        """Volatility-adjusted position sizing"""

        risk_distance = abs(entry_price - sl_price)

        if risk_distance <= 0:

            return 0, 0, "Invalid SL distance"

        

        atr_pct = (atr / entry_price) * 100

        baseline_atr_pct = 0.5

        vol_multiplier = baseline_atr_pct / max(atr_pct, 0.001)

        vol_multiplier = np.clip(vol_multiplier, 0.5, 2.0)

        

        risk_amount = current_equity * base_risk_pct * vol_multiplier

        position_size_usd = risk_amount / risk_distance * entry_price

        qty = position_size_usd / entry_price

        

        max_allowed = current_equity * self.config.max_position_size

        if position_size_usd > max_allowed:

            position_size_usd = max_allowed

            qty = position_size_usd / entry_price

            return position_size_usd, qty, f"Capped to max {self.config.max_position_size:.0%}"

        

        return position_size_usd, qty, "OK"

    

    def check_trade_validity(

        self,

        entry_price: float,

        tp_price: float,

        sl_price: float,

        confluence: float,

        daily_risk_so_far: float

    ) -> Tuple[bool, str]:

        """Validate trade before entry"""

        risk = abs(entry_price - sl_price)

        reward = abs(tp_price - entry_price)

        rr_ratio = reward / risk if risk > 0 else 0

        

        if rr_ratio < self.config.risk_reward_min:

            return False, f"R:R {rr_ratio:.2f} < min {self.config.risk_reward_min}"

        

        daily_risk_this_trade = risk * self.config.account_balance / entry_price

        if daily_risk_so_far + daily_risk_this_trade > self.config.account_balance * self.config.max_account_risk:

            return False, f"Daily risk limit exceeded ({(daily_risk_so_far + daily_risk_this_trade)/self.config.account_balance:.1%})"

        

        if confluence < 65:

            return False, f"Confluence {confluence:.0f}% < 65% minimum"

        

        current_dd = (self.current_equity - self.max_equity) / self.max_equity

        if current_dd < -self.config.max_daily_dd:

            return False, f"Daily drawdown {current_dd:.1%} exceeded"

        

        return True, "Trade approved"

    

    def log_trade_entry(

        self,

        trade_id: str,

        entry_price: float,

        qty: float,

        tp: float,

        sl: float,

        signal: str,

        confluence: float

    ):

        """Record trade entry"""

        self.active_trades[trade_id] = {

            "entry_price": entry_price,

            "qty": qty,

            "tp": tp,

            "sl": sl,

            "signal": signal,

            "confluence": confluence,

            "entry_time": datetime.now(timezone.utc),

            "pnl": 0.0,

            "status": "OPEN"

        }

    

    def update_trade_pnl(self, trade_id: str, current_price: float):

        """Update unrealized P&L"""

        if trade_id not in self.active_trades:

            return

        

        trade = self.active_trades[trade_id]

        entry = trade["entry_price"]

        qty = trade["qty"]

        

        if trade["signal"] == "BUY":

            pnl = (current_price - entry) * qty

        else:

            pnl = (entry - current_price) * qty

        

        trade["pnl"] = pnl

        trade["current_price"] = current_price

    

    def close_trade(self, trade_id: str, exit_price: float, exit_reason: str):

        """Close trade and update equity"""

        if trade_id not in self.active_trades:

            return

        

        trade = self.active_trades[trade_id]

        entry = trade["entry_price"]

        qty = trade["qty"]

        

        if trade["signal"] == "BUY":

            realized_pnl = (exit_price - entry) * qty

        else:

            realized_pnl = (entry - exit_price) * qty

        

        self.current_equity += realized_pnl

        self.daily_pnl += realized_pnl

        

        if realized_pnl < 0:

            self.daily_loss += abs(realized_pnl)

        

        self.max_equity = max(self.max_equity, self.current_equity)

        

        trade["exit_price"] = exit_price

        trade["exit_reason"] = exit_reason

        trade["realized_pnl"] = realized_pnl

        trade["pnl_pct"] = (realized_pnl / (entry * qty)) * 100 if entry > 0 else 0

        trade["status"] = "CLOSED"

        trade["exit_time"] = datetime.now(timezone.utc)

        

        self.trades_today.append(trade)

        del self.active_trades[trade_id]

    

    def get_daily_stats(self) -> Dict:

        """Return daily performance statistics"""

        if not self.trades_today:

            return {

                "total_trades": 0,

                "wins": 0,

                "losses": 0,

                "win_rate": 0,

                "gross_profit": 0,

                "gross_loss": 0,

                "net_pnl": self.daily_pnl,

                "daily_return": 0,

                "current_dd": 0,

                "max_dd": 0,

                "current_equity": self.current_equity,

                "active_trades": len(self.active_trades)

            }

        

        closed = self.trades_today

        wins = sum(1 for t in closed if t["pnl"] > 0)

        losses = sum(1 for t in closed if t["pnl"] <= 0)

        

        gross_profit = sum(t["pnl"] for t in closed if t["pnl"] > 0)

        gross_loss = sum(t["pnl"] for t in closed if t["pnl"] <= 0)

        

        current_dd = (self.current_equity - self.max_equity) / self.max_equity if self.max_equity > 0 else 0

        max_dd = (min(self.current_equity, self.max_equity - self.daily_loss) - self.max_equity) / self.max_equity if self.max_equity > 0 else 0

        

        return {

            "total_trades": len(closed),

            "wins": wins,

            "losses": losses,

            "win_rate": (wins / len(closed) * 100) if closed else 0,

            "gross_profit": gross_profit,

            "gross_loss": gross_loss,

            "net_pnl": self.daily_pnl,

            "daily_return": (self.daily_pnl / self.config.account_balance) * 100,

            "current_dd": current_dd,

            "max_dd": max_dd,

            "current_equity": self.current_equity,

            "active_trades": len(self.active_trades),

            "profit_factor": abs(gross_profit / gross_loss) if gross_loss != 0 else 0

        }

    

    def should_stop_trading(self) -> Tuple[bool, str]:

        """Check if drawdown limit reached"""

        current_dd = (self.current_equity - self.max_equity) / self.max_equity if self.max_equity > 0 else 0

        

        if current_dd < -self.config.max_daily_dd:

            return True, f"Daily DD {current_dd:.1%} exceeded limit {-self.config.max_daily_dd:.1%}"

        

        return False, "Continue trading"

 

 

# ═══════════════════════════════════════════════════════════════════════════

# 🎯 MODULE 2: MACRO FILTER (Economic Calendar + Correlations)

# ═══════════════════════════════════════════════════════════════════════════

 

class MacroFilter:

    """Filter trades based on macro environment"""

    

    ECONOMIC_EVENTS = {

        "HIGH": ["NFP", "CPI", "FOMC", "ECB", "BoE", "BoJ", "GDP"],

        "MEDIUM": ["Jobless Claims", "Retail Sales", "Industrial Production"],

        "LOW": ["Consumer Sentiment", "PMI"]

    }

    

    SESSIONS = {

        "ASIA": {"start": 0, "end": 8},

        "LONDON": {"start": 8, "end": 12},

        "NY": {"start": 13, "end": 21},

        "OVERLAP_LN_NY": {"start": 13, "end": 17}

    }

    

    ASSET_CORRELATIONS = {

        "BTC": {"VIX": -0.3, "DXY": -0.4, "SPY": 0.7},

        "XAUUSD": {"DXY": -0.85, "UST10Y": 0.3, "VIX": 0.5},

        "CL": {"DXY": -0.7, "SPY": 0.6, "VIX": -0.4},

        "EUR": {"DXY": -0.95, "SPY": 0.3, "CPI": -0.6},

        "SPY": {"VIX": -0.9, "DXY": 0.2, "UST10Y": -0.5},

        "NAS": {"VIX": -0.95, "SPY": 0.9, "DXY": 0.15}

    }

    

    def __init__(self):

        self.macro_data = {}

        self.last_update = None

        self.events_today = []

    

    def fetch_macro_data(self) -> Dict:

        """Fetch current macro indicators"""

        try:

            data = {}

            

            # Fear & Greed Index

            r = requests.get("https://api.alternative.me/fng/?limit=1&format=json", timeout=5)

            if r.status_code == 200:

                fg = r.json()["data"][0]

                data["fear_greed"] = {

                    "value": int(fg["value"]),

                    "label": fg["value_classification"]

                }

            

            # VIX

            r = requests.get("https://stooq.com/q/d/l/?s=^vix&i=d", timeout=5)

            if r.status_code == 200 and "No data" not in r.text[:50]:

                lines = r.text.strip().split("\n")

                if len(lines) > 1:

                    last_line = lines[1].split(",")

                    data["vix"] = float(last_line[4]) if len(last_line) > 4 else None

            

            # DXY

            r = requests.get("https://stooq.com/q/d/l/?s=dx-y.nyb&i=d", timeout=5)

            if r.status_code == 200 and "No data" not in r.text[:50]:

                lines = r.text.strip().split("\n")

                if len(lines) > 1:

                    last_line = lines[1].split(",")

                    data["dxy"] = float(last_line[4]) if len(last_line) > 4 else None

            

            # SPY

            r = requests.get("https://stooq.com/q/d/l/?s=spy.us&i=d", timeout=5)

            if r.status_code == 200:

                lines = r.text.strip().split("\n")

                if len(lines) > 1:

                    last_line = lines[1].split(",")

                    data["spy"] = float(last_line[4]) if len(last_line) > 4 else None

            

            self.macro_data = data

            self.last_update = datetime.now(timezone.utc)

            return data

        except Exception as e:

            return {}

    

    def check_event_risk(self, now=None) -> Tuple[bool, str]:

        """Check if HIGH impact event within ±30min"""

        now = now or datetime.now(timezone.utc)

        

        # Simplified: hardcoded key events

        events = [

            {"title": "NFP", "time": "13:30", "impact": "HIGH"},

            {"title": "CPI", "time": "13:30", "impact": "HIGH"},

            {"title": "FOMC Minutes", "time": "19:00", "impact": "HIGH"},

        ]

        

        for event in events:

            try:

                h, m = map(int, event["time"].split(":"))

                event_mins = h * 60 + m

                now_mins = now.hour * 60 + now.minute

                diff = event_mins - now_mins

                if diff < -120:

                    diff += 1440

                

                if event.get("impact") == "HIGH":

                    if -30 < diff < 60:

                        return False, f"HIGH event '{event['title']}' in {diff}min"

            except:

                pass

        

        return True, "No HIGH events nearby"

    

    def check_session_preference(self, asset: str, now=None) -> Tuple[str, str]:

        """Recommend best session for asset trading"""

        now = now or datetime.now(timezone.utc)

        hour = now.hour

        

        session = None

        for s_name, s_hours in self.SESSIONS.items():

            if s_hours["start"] <= hour < s_hours["end"]:

                session = s_name

                break

        

        if not session:

            session = "ASIA"

        

        prefs = {

            "EUR": {"best": ["OVERLAP_LN_NY", "LONDON", "NY"], "avoid": ["ASIA"]},

            "BTC": {"best": ["ANY"], "avoid": []},

            "XAUUSD": {"best": ["ASIA", "LONDON"], "avoid": []},

            "CL": {"best": ["NY"], "avoid": ["ASIA"]},

            "SPY": {"best": ["NY"], "avoid": ["ASIA"]},

            "NAS": {"best": ["NY"], "avoid": ["ASIA"]},

            "6E": {"best": ["OVERLAP_LN_NY"], "avoid": ["ASIA"]}

        }

        

        pref = prefs.get(asset, {"best": ["ANY"], "avoid": []})

        

        if session in pref["avoid"]:

            return session, f"⚠️ {asset} not ideal in {session} session"

        elif session in pref["best"]:

            return session, f"✅ {asset} good in {session} session"

        else:

            return session, f"⚪ {asset} neutral in {session} session"

    

    def check_correlations(self, asset: str, direction: str, confidence: float) -> Tuple[bool, str]:

        """Check if macro environment supports trade"""

        macro = self.macro_data

        

        if not macro or len(macro) < 1:

            return True, "Macro data unavailable"

        

        vix = macro.get("vix")

        dxy = macro.get("dxy")

        fg = macro.get("fear_greed", {}).get("value")

        

        corr = self.ASSET_CORRELATIONS.get(asset, {})

        conflicts = []

        

        if vix and "VIX" in corr:

            if vix > 25 and corr["VIX"] < -0.5 and direction == "BUY":

                conflicts.append(f"High VIX ({vix:.0f}) vs {asset} negative correlation")

        

        if fg:

            if fg < 20 and direction == "SELL":

                conflicts.append("Extreme fear (FG<20) suggests BUY not SELL")

            if fg > 80 and direction == "BUY":

                conflicts.append("Extreme greed (FG>80) suggests SELL not BUY")

        

        if conflicts and confidence < 70:

            return False, " | ".join(conflicts)

        

        return True, "Macro environment OK"

 

 

# ═══════════════════════════════════════════════════════════════════════════

# 🎯 MODULE 3: ENHANCED SIGNAL GENERATION

# ═══════════════════════════════════════════════════════════════════════════

 

@dataclass

class SignalRequest:

    """Trade signal validation request"""

    asset: str

    timeframe: str

    entry_price: float

    tp_price: float

    sl_price: float

    signal: str

    confluence: float

    ml_score: float

    atr: float

    rsi: float

    macd_bull: bool

    fi13: float

    fvg_active: bool

    ob_active: bool

 

 

class EnhancedSignalGenerator:

    """Generate signals with complete risk + macro filter"""

    

    def __init__(self, risk_mgr, macro_filter):

        self.risk_mgr = risk_mgr

        self.macro_filter = macro_filter

    

    def generate_signal(self, req: SignalRequest) -> Tuple[bool, Dict]:

        """Complete signal generation with all validations"""

        metadata = {

            "asset": req.asset,

            "entry": req.entry_price,

            "tp": req.tp_price,

            "sl": req.sl_price,

            "signal": req.signal,

            "confluence": req.confluence,

            "checks": {}

        }

        

        # CHECK 1: Confluence Minimum

        if req.confluence < 65:

            metadata["checks"]["confluence"] = f"❌ {req.confluence:.0f}% < 65% min"

            return False, metadata

        else:

            metadata["checks"]["confluence"] = f"✅ {req.confluence:.0f}% >= 65%"

        

        # CHECK 2: R:R Ratio

        risk = abs(req.entry_price - req.sl_price)

        reward = abs(req.tp_price - req.entry_price)

        rr = reward / risk if risk > 0 else 0

        

        if rr < 1.5:

            metadata["checks"]["reward_risk"] = f"❌ R:R {rr:.2f} < 1.5 min"

            return False, metadata

        else:

            metadata["checks"]["reward_risk"] = f"✅ R:R {rr:.2f} >= 1.5"

        

        # CHECK 3: Economic Event Risk

        safe_events, event_msg = self.macro_filter.check_event_risk()

        if not safe_events and req.confluence < 85:

            metadata["checks"]["events"] = f"⚠️ {event_msg}"

            return False, metadata

        else:

            metadata["checks"]["events"] = f"✅ {event_msg}"

        

        # CHECK 4: Correlation Risk

        safe_corr, corr_msg = self.macro_filter.check_correlations(

            req.asset, req.signal, req.confluence

        )

        if not safe_corr:

            metadata["checks"]["correlations"] = f"⚠️ {corr_msg}"

            if req.confluence < 75:

                return False, metadata

        else:

            metadata["checks"]["correlations"] = f"✅ OK"

        

        # CHECK 5: Session Preference

        session, session_msg = self.macro_filter.check_session_preference(req.asset)

        metadata["checks"]["session"] = f"ℹ️ {session}: {session_msg}"

        

        # CHECK 6: Trade Validity

        daily_risk = sum(t.get("risk", 0) for t in self.risk_mgr.trades_today)

        valid, validity_msg = self.risk_mgr.check_trade_validity(

            req.entry_price, req.tp_price, req.sl_price,

            req.confluence, daily_risk

        )

        

        if not valid:

            metadata["checks"]["risk_limits"] = f"❌ {validity_msg}"

            return False, metadata

        else:

            metadata["checks"]["risk_limits"] = f"✅ {validity_msg}"

        

        # CHECK 7: Drawdown Status

        stop, dd_msg = self.risk_mgr.should_stop_trading()

        if stop:

            metadata["checks"]["drawdown"] = f"❌ {dd_msg}"

            return False, metadata

        else:

            metadata["checks"]["drawdown"] = f"✅ {dd_msg}"

        

        # CHECK 8: ICT Confluence

        ict_score = 0

        if req.fvg_active: ict_score += 1

        if req.ob_active: ict_score += 1

        

        if ict_score >= 1:

            metadata["checks"]["ict"] = f"✅ {ict_score}/2 levels active"

        else:

            metadata["checks"]["ict"] = f"⚠    No ICT levels (OK but lower quality)"

        

        # CHECK 9: ML Score

        if req.ml_score < 60:

            metadata["checks"]["ml"] = f"⚠️ ML {req.ml_score:.0f}% < 60%"

        else:

            metadata["checks"]["ml"] = f"✅ ML {req.ml_score:.0f}% >= 60%"

        

        # FINAL APPROVAL

        metadata["approved"] = True

        metadata["final_confluence"] = min(

            100,

            req.confluence * 0.6 + req.ml_score * 0.4

        )

        

        return True, metadata

 

 

# ═══════════════════════════════════════════════════════════════════════════

# 🎯 ORIGINAL CODE — STRATÉGIE TECHNIQUE

# ═══════════════════════════════════════════════════════════════════════════

 

def sf(val, fmt=",.2f", fallback="N/A"):

    """Safe format"""

    try:

        if val is None: return fallback

        return format(float(val), fmt)

    except: return fallback

 

# PAGE CONFIG

st.set_page_config(

    page_title="STRATÉGIE PRO v7 — 7 Actifs + RISK MGR",

    page_icon="🚀",

    layout="wide",

    initial_sidebar_state="collapsed",

)

 

# PATHS

HOME = os.path.expanduser("~")

_DATA_DIR = "/tmp" if os.path.exists("/etc/streamlit") or os.environ.get("STREAMLIT_SHARING_MODE") else HOME

CONFIG_FILE = os.path.join(_DATA_DIR, ".strat_pro_config.json")

JOURNAL_FILE = os.path.join(_DATA_DIR, ".strat_pro_journal.json")

HISTORY_FILE = os.path.join(_DATA_DIR, ".strat_pro_history.json")

RISK_FILE = os.path.join(_DATA_DIR, ".strat_pro_risk.pkl")

 

# CSS

st.markdown("""

<style>

@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600;700&family=Rajdhani:wght@500;600;700&display=swap');

:root{

  --bg:#060E1A; --bg2:#0A1520; --card:#0F1C2E; --card2:#132030;

  --border:#1A3050; --border2:#243D5C;

  --gold:#C9A94B; --gold2:#F0C96A; --gold3:#FFE09A;

  --blue:#2E5FA3; --blue2:#4A7EC7; --blue3:#7AAEE8;

  --green:#0FBF5F; --green2:#1DB954; --green3:#4DD882;

  --red:#D93025;  --red2:#E53E3E;   --red3:#FF6B6B;

  --orange:#D4730A; --orange2:#E07B2A; --orange3:#FFB347;

  --purple:#7C3AED; --purple2:#A78BFA;

  --gray:#6B7A8D; --gray2:#8A95A3; --gray3:#B0BCC8;

  --text:#DCE8F5; --text2:#A8BCCF;

  --mono:'JetBrains Mono',monospace; --head:'Rajdhani',sans-serif;

}

html,body,[data-testid="stAppViewContainer"]{

  background:var(--bg)!important; color:var(--text)!important;

  font-family:var(--mono)!important; font-size:13px!important;

}

[data-testid="stMain"]{background:var(--bg)!important; padding:8px 10px!important;}

#MainMenu,footer,header{visibility:hidden;}

[data-testid="stToolbar"]{display:none;}

[data-testid="stSidebar"]{background:var(--bg2)!important;border-right:1px solid var(--border)!important;}

 

/* TABS */

[data-testid="stTabs"] button{

  font-family:var(--head)!important; font-size:14px!important; font-weight:700!important;

  color:var(--gray2)!important; letter-spacing:1px!important;

  background:transparent!important; border:none!important;

  border-bottom:2px solid transparent!important; padding:10px 16px!important;

}

[data-testid="stTabs"] button[aria-selected="true"]{

  color:var(--gold)!important; border-bottom:2px solid var(--gold)!important;

}

[data-testid="stTabs"] [role="tablist"]{

  background:var(--card)!important; border-radius:10px 10px 0 0!important;

  border-bottom:1px solid var(--border)!important; gap:0!important;

}

 

/* BUTTONS */

.stButton>button{

  background:linear-gradient(135deg,var(--gold),var(--gold2))!important;

  color:#0A1520!important; font-family:var(--head)!important; font-weight:700!important;

  font-size:15px!important; border:none!important; border-radius:8px!important;

  padding:12px 20px!important; width:100%!important; letter-spacing:1px!important;

  box-shadow:0 4px 20px rgba(201,169,75,.25)!important; transition:all .15s!important;

}

.stButton>button:hover{box-shadow:0 6px 30px rgba(201,169,75,.45)!important;}

.stButton>button:active{transform:scale(.98)!important;}

 

/* INPUTS */

.stSelectbox>div>div,.stTextInput>div>div>input,.stNumberInput>div>div>input{

  background:var(--card2)!important; border:1px solid var(--border2)!important;

  color:var(--text)!important; font-family:var(--mono)!important; border-radius:6px!important;

}

.stSelectbox label,.stTextInput label,.stNumberInput label,.stCheckbox label{

  color:var(--gray3)!important; font-size:12px!important;

}

.stCheckbox>label{color:var(--text2)!important;}

 

/* CARDS */

.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;margin-bottom:10px;}

.card-gold{border-left:4px solid var(--gold)!important;}

.card-green{border-left:4px solid var(--green2)!important;}

.card-red{border-left:4px solid var(--red2)!important;}

.card-blue{border-left:4px solid var(--blue2)!important;}

.card-purple{border-left:4px solid var(--purple2)!important;}

.card-orange{border-left:4px solid var(--orange2)!important;}

 

/* LIVE DOT */

.live-dot{display:inline-block;width:8px;height:8px;background:var(--red2);border-radius:50%;

  margin-right:6px;box-shadow:0 0 8px var(--red2);animation:pulse 1.2s infinite;}

@keyframes pulse{0%,100%{opacity:1;transform:scale(1);}50%{opacity:.3;transform:scale(.7);}}

 

/* BADGES */

.badge{display:inline-flex;align-items:center;gap:4px;padding:2px 9px;border-radius:4px;

  font-size:10px;font-weight:700;letter-spacing:1px;}

.b-binance{background:rgba(240,185,11,.15);border:1px solid #F0B90B;color:#F0B90B;}

.b-oanda{background:rgba(74,126,199,.2);border:1px solid var(--blue2);color:var(--blue3);}

.b-yf{background:rgba(107,122,141,.12);border:1px solid var(--border2);color:var(--gray2);}

.b-buy{background:rgba(29,185,84,.15);border:1px solid var(--green2);color:var(--green3);}

.b-sell{background:rgba(229,62,62,.15);border:1px solid var(--red2);color:var(--red3);}

.b-range{background:rgba(224,123,42,.15);border:1px solid var(--orange2);color:var(--orange3);}

.b-wait{background:rgba(107,122,141,.12);border:1px solid var(--border2);color:var(--gray2);}

 

/* TABLE */

.gt{width:100%;border-collapse:collapse;font-size:11px;}

.gt th{background:var(--bg2);color:var(--gold);font-family:var(--head);

  padding:7px 8px;text-align:center;letter-spacing:1px;border-bottom:1px solid var(--gold);}

.gt td{padding:6px 8px;border-bottom:1px solid var(--border);text-align:center;}

.gt tr:nth-child(even) td{background:rgba(255,255,255,.015);}

.gt tr:hover td{background:rgba(201,169,75,.06);}

 

/* ICT */

.ict-item{display:flex;justify-content:space-between;align-items:center;

  padding:6px 11px;border-radius:6px;margin:3px 0;font-size:11px;

  background:rgba(124,58,237,.06);border:1px solid rgba(124,58,237,.25);}

 

/* Scrollbar */

::-webkit-scrollbar{width:3px;height:3px;}

::-webkit-scrollbar-thumb{background:var(--border2);border-radius:2px;}

::-webkit-scrollbar-track{background:var(--bg);}

</style>

""", unsafe_allow_html=True)

 

# CONSTANTS

ASSETS = {

    "XAUUSD":  {"source":"oanda","oanda":"XAU_USD",    "binance":None,     "yf":"GC=F",      "yf_fb":["GC=F","XAUUSD=X"],          "dec":3,"pip":0.10},

    "BTC/USD": {"source":"binance","oanda":None,       "binance":"BTCUSDT","yf":"BTC-USD",   "yf_fb":["BTC-USD","BTC=F"],           "dec":2,"pip":1.0},

    "CL WTI":  {"source":"oanda","oanda":"WTICO_USD",  "binance":None,     "yf":"CL=F",      "yf_fb":["CL=F","CLJ26.NYM"],          "dec":3,"pip":0.01},

    "EUR/USD": {"source":"oanda","oanda":"EUR_USD",    "binance":None,     "yf":"EURUSD=X",  "yf_fb":["EURUSD=X","EUR=X"],          "dec":5,"pip":0.0001},

    "6E EUR":  {"source":"oanda","oanda":"EUR_USD",    "binance":None,     "yf":"EURUSD=X",  "yf_fb":["EURUSD=X","EUR=X"],          "dec":5,"pip":0.0001},

    "ES S&P":  {"source":"oanda","oanda":"SPX500_USD", "binance":None,     "yf":"SPY",       "yf_fb":["SPY","^GSPC","ES=F"],        "dec":2,"pip":0.25},

    "NAS100":  {"source":"oanda","oanda":"NAS100_USD", "binance":None,     "yf":"QQQ",       "yf_fb":["QQQ","^NDX","NQ=F"],         "dec":2,"pip":0.25},

}

 

TF_BIN={"5m":"5m","15m":"15m","30m":"30m","1h":"1h"}

TF_OAN={"5m":"M5","15m":"M15","30m":"M30","1h":"H1"}

TF_YF ={"5m":"5m","15m":"15m","30m":"30m","1h":"60m"}

TF_PER={"5m":"1d","15m":"5d","30m":"5d","1h":"30d"}

TP_SL ={"5m":(1.5,1.0),"15m":(2.0,1.3),"30m":(2.5,1.5),"1h":(3.0,2.0)}

 

KILL_ZONES=[

    {"name":"ASIAN",  "start":"00:00","end":"03:00","col":"#6B7BFF"},

    {"name":"LONDON", "start":"03:00","end":"08:30","col":"#C9A94B"},

    {"name":"NY AM",  "start":"08:30","end":"12:00","col":"#0FBF5F"},

    {"name":"NY PM",  "start":"13:00","end":"16:00","col":"#E07B2A"},

    {"name":"OVERLAP","start":"07:00","end":"10:00","col":"#E53E3E"},

]

 

OANDA_DEMO="https://api-fxpractice.oanda.com"

OANDA_LIVE="https://api-fxtrade.oanda.com"

 

# ═══════════════════════════════════════════════════════════════════════════

# PERSISTENCE FUNCTIONS

# ═══════════════════════════════════════════════════════════════════════════

 

def load_config():

    """Load config from file or Streamlit secrets"""

    cfg = {"oanda_key":"","oanda_demo":True,"tg_token":"","tg_chat":"",

           "tg_auto":False,"tg_min_conf":75,"tg_buy":True,"tg_sell":True,

           "claude_api_key":""}

    try:

        if os.path.exists(CONFIG_FILE):

            saved = json.load(open(CONFIG_FILE))

            cfg.update(saved)

    except: pass

    try:

        secrets = st.secrets

        if "oanda" in secrets:

            cfg["oanda_key"] = secrets["oanda"].get("key", cfg["oanda_key"])

            cfg["oanda_demo"] = secrets["oanda"].get("demo", cfg["oanda_demo"])

        if "claude" in secrets:

            cfg["claude_api_key"] = secrets["claude"].get("api_key", cfg["claude_api_key"])

        if "telegram" in secrets:

            cfg["tg_token"] = secrets["telegram"].get("token", cfg["tg_token"])

            cfg["tg_chat"] = secrets["telegram"].get("chat_id", cfg["tg_chat"])

    except: pass

    return cfg

 

def save_config(cfg):

    try: json.dump(cfg, open(CONFIG_FILE,"w"))

    except: pass

 

def load_risk_manager() -> RiskManager:

    """Load persisted risk manager state"""

    try:

        if os.path.exists(RISK_FILE):

            with open(RISK_FILE, "rb") as f:

                return pickle.load(f)

    except: pass

    return RiskManager(RiskConfig())

 

def save_risk_manager(risk_mgr):

    """Save risk manager state"""

    try:

        with open(RISK_FILE, "wb") as f:

            pickle.dump(risk_mgr, f)

    except: pass

 

def load_journal():

    try:

        if os.path.exists(JOURNAL_FILE):

            return json.load(open(JOURNAL_FILE))

    except: pass

    return []

 

def save_journal(j):

    try: json.dump(j[-200:], open(JOURNAL_FILE,"w"))

    except: pass

 

def load_history():

    try:

        if os.path.exists(HISTORY_FILE):

            return json.load(open(HISTORY_FILE))

    except: pass

    return []

 

def save_history(h):

    try: json.dump(h[-500:], open(HISTORY_FILE,"w"))

    except: pass

 

def append_signal(asset, tf, signal, confidence, price, tp, sl, regime, ml_score):

    h = load_history()

    h.append({

        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),

        "asset": asset, "tf": tf, "signal": signal,

        "confidence": confidence, "price": round(price,5),

        "tp": round(tp,5) if tp else None,

        "sl": round(sl,5) if sl else None,

        "regime": regime, "ml_score": round(ml_score,1)

    })

    save_history(h)

 

# ═══════════════════════════════════════════════════════════════════════════

# DATA SOURCES

# ═══════════════════════════════════════════════════════════════════════════

 

def fetch_binance(sym, iv, n=200):

    try:

        r=requests.get("https://api.binance.com/api/v3/klines",

          params={"symbol":sym,"interval":iv,"limit":n},timeout=8)

        if r.status_code!=200: return None

        df=pd.DataFrame(r.json(),columns=["ts","O","H","L","C","V","ct","qav","tr","tb","tbq","ig"])

        for c in ["O","H","L","C","V"]: df[c]=pd.to_numeric(df[c])

        df.index=pd.to_datetime(df["ts"],unit="ms",utc=True)

        return df.rename(columns={"O":"Open","H":"High","L":"Low","C":"Close","V":"Volume"})[["Open","High","Low","Close","Volume"]]

    except: return None

 

def fetch_binance_price(sym):

    try:

        r=requests.get("https://api.binance.com/api/v3/ticker/price",params={"symbol":sym},timeout=5)

        return float(r.json()["price"]) if r.status_code==200 else None

    except: return None

 

def fetch_oanda(inst,gran,count=200,key="",demo=True):

    if not key: return None

    base=OANDA_DEMO if demo else OANDA_LIVE

    try:

        r=requests.get(f"{base}/v3/instruments/{inst}/candles",

          headers={"Authorization":f"Bearer {key}"},

          params={"granularity":gran,"count":count,"price":"M"},timeout=8)

        if r.status_code!=200: return None

        rows=[{"Open":float(c["mid"]["o"]),"High":float(c["mid"]["h"]),

               "Low":float(c["mid"]["l"]),"Close":float(c["mid"]["c"]),

               "Volume":float(c.get("volume",0)),"ts":c["time"]}

              for c in r.json().get("candles",[]) if c.get("complete",True)]

        if not rows: return None

        df=pd.DataFrame(rows); df.index=pd.to_datetime(df["ts"],utc=True)

        return df[["Open","High","Low","Close","Volume"]]

    except: return None

 

def fetch_oanda_price(inst,key,demo=True):

    if not key: return None

    base=OANDA_DEMO if demo else OANDA_LIVE

    try:

        r=requests.get(f"{base}/v3/instruments/{inst}/candles",

          headers={"Authorization":f"Bearer {key}"},

          params={"granularity":"S5","count":1,"price":"M"},timeout=5)

        c=r.json().get("candles",[])

        return float(c[-1]["mid"]["c"]) if r.status_code==200 and c else None

    except: return None

 

def fetch_yf(ticker,iv,period):

    try:

        import yfinance as yf

        df=yf.download(ticker,period=period,interval=iv,progress=False,auto_adjust=True)

        if df is None or len(df)<30: return None

        df.columns=[c[0] if isinstance(c,tuple) else c for c in df.columns]

        df=df.rename(columns=str.capitalize)

        for c in ["Open","High","Low","Close","Volume"]:

            if c not in df.columns: return None

        return df[["Open","High","Low","Close","Volume"]].dropna()

    except: return None

 

def fetch_yf_with_fallbacks(tickers, iv, period):

    for ticker in tickers:

        df = fetch_yf(ticker, iv, period)

        if df is not None and len(df) >= 30:

            return df

    return None

 

def fetch_yf_direct(ticker, interval="5m", range_="1d"):

    try:

        ticker_enc = ticker.replace("^", "%5E").replace("=", "%3D")

        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker_enc}"

        params = {"interval": interval, "range": range_, "includePrePost": "false", "corsDomain": "finance.yahoo.com"}

        headers = {"User-Agent": "Mozilla/5.0 (Linux; Android 11)", "Accept": "application/json"}

        r = requests.get(url, params=params, headers=headers, timeout=10)

        if r.status_code != 200: return None

        data = r.json()

        result = data.get("chart", {}).get("result", [])

        if not result: return None

        res = result[0]

        ts = res.get("timestamp", [])

        q = res.get("indicators", {}).get("quote", [{}])[0]

        opens, highs, lows, closes, vols = q.get("open", []), q.get("high", []), q.get("low", []), q.get("close", []), q.get("volume", [])

        if not closes or len(closes) < 30: return None

        df = pd.DataFrame({"Open": opens, "High": highs, "Low": lows, "Close": closes, "Volume": vols})

        df.index = pd.to_datetime(ts, unit="s", utc=True)

        df = df.dropna(subset=["Close"])

        for c in ["Open","High","Low","Close","Volume"]:

            df[c] = pd.to_numeric(df[c], errors="coerce")

        df = df.dropna()

        return df if len(df) >= 30 else None

    except: return None

 

def fetch_yf_direct_with_fallbacks(tickers, interval="5m", range_="1d"):

    for ticker in tickers:

        df = fetch_yf_direct(ticker, interval, range_)

        if df is not None and len(df) >= 30:

            return df

    return None

 

def get_candles(acfg,tf,key,demo):

    src=acfg["source"]

    if src=="binance" and acfg["binance"]:

        df=fetch_binance(acfg["binance"],TF_BIN[tf])

        if df is not None and len(df)>=50: return df,"binance"

    if src=="oanda" and acfg["oanda"] and key:

        df=fetch_oanda(acfg["oanda"],TF_OAN[tf],key=key,demo=demo)

        if df is not None and len(df)>=50: return df,"oanda"

    fallbacks=acfg.get("yf_fb",[acfg["yf"]])

    df=fetch_yf_with_fallbacks(fallbacks,TF_YF[tf],TF_PER[tf])

    if df is not None: return df, "yahoo"

    yf_tickers = acfg.get("yf_fb", [acfg["yf"]])

    yf_interval_map = {"5m":"5m","15m":"15m","30m":"30m","1h":"60m"}

    yf_range_map = {"5m":"1d","15m":"5d","30m":"5d","1h":"30d"}

    iv_direct = yf_interval_map.get(tf, "5m")

    rng_direct = yf_range_map.get(tf, "1d")

    df = fetch_yf_direct_with_fallbacks(yf_tickers, iv_direct, rng_direct)

    return (df, "yahoo_direct") if df is not None else (None, "error")

 

def get_live_price(acfg,key,demo):

    if acfg["source"]=="binance" and acfg["binance"]:

        p=fetch_binance_price(acfg["binance"])

        if p: return p,"binance"

    if acfg["source"]=="oanda" and acfg["oanda"] and key:

        p=fetch_oanda_price(acfg["oanda"],key,demo)

        if p: return p,"oanda"

    return None,"yfinance"

 

# ═══════════════════════════════════════════════════════════════════════════

# INDICATORS

# ═══════════════════════════════════════════════════════════════════════════

 

def calc_vwap(df):

    tp=(df["High"]+df["Low"]+df["Close"])/3

    return (tp*df["Volume"]).cumsum()/df["Volume"].cumsum().replace(0,np.nan)

 

def calc_bb(df,p=20,d=2.0):

    m=df["Close"].rolling(p).mean(); s=df["Close"].rolling(p).std()

    return m+d*s,m,m-d*s,(2*d*s)/m.replace(0,np.nan)

 

def calc_macd(df,f=12,s=26,sig=9):

    ef=df["Close"].ewm(span=f,adjust=False).mean()

    es=df["Close"].ewm(span=s,adjust=False).mean()

    m=ef-es; sg=m.ewm(span=sig,adjust=False).mean()

    return m,sg,m-sg

 

def calc_atr(df,p=14):

    hl=df["High"]-df["Low"]

    hc=(df["High"]-df["Close"].shift()).abs()

    lc=(df["Low"]-df["Close"].shift()).abs()

    return pd.concat([hl,hc,lc],axis=1).max(axis=1).ewm(span=p,adjust=False).mean()

 

def calc_rsi(df,p=14):

    d=df["Close"].diff()

    g=d.clip(lower=0).ewm(span=p,adjust=False).mean()

    l=(-d.clip(upper=0)).ewm(span=p,adjust=False).mean()

    return 100-(100/(1+g/l.replace(0,np.nan)))

 

def calc_stoch(df,k=14,d=3):

    lo=df["Low"].rolling(k).min(); hi=df["High"].rolling(k).max()

    ks=100*(df["Close"]-lo)/(hi-lo).replace(0,np.nan)

    return ks,ks.rolling(d).mean()

 

def calc_force_index(df, period_short=2, period_long=13):

    fi_raw = df["Volume"] * df["Close"].diff()

    fi2 = fi_raw.ewm(span=2, adjust=False).mean()

    fi13 = fi_raw.ewm(span=13, adjust=False).mean()

    return fi_raw, fi2, fi13

 

def interpret_force_index(fi2_val, fi13_val, signal, atr, close):

    norm = close * 0.001 or 1

    fi2_n = fi2_val / norm

    fi13_n = fi13_val / norm

 

    if fi13_val > 0:

        if fi13_n > 50: trend_str, trend_col = "HAUSSIER FORT 🟢", "#0FBF5F"

        elif fi13_n > 10: trend_str, trend_col = "HAUSSIER MODERE 🟢", "#7EC47A"

        else: trend_str, trend_col = "HAUSSIER FAIBLE 🟡", "#C9A94B"

    else:

        if fi13_n < -50: trend_str, trend_col = "BAISSIER FORT 🔴", "#D93025"

        elif fi13_n < -10: trend_str, trend_col = "BAISSIER MODERE 🔴", "#E07B2A"

        else: trend_str, trend_col = "BAISSIER FAIBLE 🟡", "#C9A94B"

 

    if fi2_val < 0 and signal == "BUY":

        entry_sig, entry_col = "SIGNAL BUY CONFIRME", "#0FBF5F"

    elif fi2_val > 0 and signal == "SELL":

        entry_sig, entry_col = "SIGNAL SELL CONFIRME", "#D93025"

    elif fi2_val > 0 and signal == "BUY":

        entry_sig, entry_col = "FI2 positif — Attendre correction", "#C9A94B"

    elif fi2_val < 0 and signal == "SELL":

        entry_sig, entry_col = "FI2 negatif — Attendre rebond", "#C9A94B"

    else:

        entry_sig, entry_col = "FI2 neutre", "#6B7A8D"

 

    divergence = (fi13_val > 0 and signal == "SELL") or (fi13_val <= 0 and signal == "BUY")

 

    return {

        "fi2": round(fi2_val, 2),

        "fi13": round(fi13_val, 2),

        "trend_str": trend_str,

        "trend_col": trend_col,

        "entry_sig": entry_sig,

        "entry_col": entry_col,

        "divergence": divergence,

        "fi13_bull": fi13_val > 0,

        "confirmed": not divergence and abs(fi13_n) > 5,

    }

 

# ═══════════════════════════════════════════════════════════════════════════

# ICT LEVELS

# ═══════════════════════════════════════════════════════════════════════════

 

def detect_fvg(df, n=30):

    fvgs=[]

    data=df.iloc[-n:].copy()

    for i in range(2,len(data)):

        c0=data.iloc[i-2]; c2=data.iloc[i]

        if c0["High"]<c2["Low"]:

            mid=(c0["High"]+c2["Low"])/2

            fvgs.append({"type":"bull","top":c2["Low"],"bot":c0["High"],"mid":mid,

                         "ts":str(data.index[i])[:16],"filled":False})

        elif c0["Low"]>c2["High"]:

            mid=(c0["Low"]+c2["High"])/2

            fvgs.append({"type":"bear","top":c0["Low"],"bot":c2["High"],"mid":mid,

                         "ts":str(data.index[i])[:16],"filled":False})

    return fvgs[-5:] if fvgs else []

 

def detect_order_blocks(df, n=40):

    obs=[]

    data=df.iloc[-n:].copy()

    closes=data["Close"].values

    for i in range(1,len(data)-2):

        c=data.iloc[i]

        if c["Close"]<c["Open"]:

            future_high=data["High"].iloc[i+1:min(i+4,len(data))].max()

            if future_high>c["High"]*1.001:

                obs.append({"type":"bull","top":c["Open"],"bot":c["Low"],

                            "mid":(c["Open"]+c["Low"])/2,"ts":str(data.index[i])[:16]})

        elif c["Close"]>c["Open"]:

            future_low=data["Low"].iloc[i+1:min(i+4,len(data))].min()

            if future_low<c["Low"]*0.999:

                obs.append({"type":"bear","top":c["High"],"bot":c["Close"],

                            "mid":(c["High"]+c["Close"])/2,"ts":str(data.index[i])[:16]})

    return obs[-4:] if obs else []

 

def detect_liquidity(df, n=50):

    data=df.iloc[-n:]

    highs=data["High"].values; lows=data["Low"].values

    close=float(df["Close"].iloc[-1])

    sh=[]; sl=[]

    for i in range(2,len(highs)-2):

        if highs[i]>highs[i-1] and highs[i]>highs[i-2] and highs[i]>highs[i+1] and highs[i]>highs[i+2]:

            sh.append(highs[i])

        if lows[i]<lows[i-1] and lows[i]<lows[i-2] and lows[i]<lows[i+1] and lows[i]<lows[i+2]:

            sl.append(lows[i])

    bsl=[x for x in sh if x>close]

    ssl=[x for x in sl if x<close]

    return {

        "buyside": sorted(bsl)[:3] if bsl else [],

        "sellside": sorted(ssl,reverse=True)[:3] if ssl else [],

    }

 

# ═══════════════════════════════════════════════════════════════════════════

# ML MODELS

# ═══════════════════════════════════════════════════════════════════════════

 

def ml_sigmoid(x): return 1/(1+np.exp(-np.clip(x,-10,10)))

 

def model_logistic(feats):

    w=np.array([0.35,0.25,0.20,0.10,0.10])

    z=np.dot(feats,w)-0.5

    return float(ml_sigmoid(z*3))

 

def model_momentum(feats):

    mom=feats[0]*0.5+feats[2]*0.3+feats[3]*0.2

    return float(ml_sigmoid((mom-0.4)*5))

 

def model_mean_reversion(feats):

    rev=feats[1]*0.6+feats[4]*0.4

    return float(ml_sigmoid((rev-0.3)*4))

 

def model_random_forest(feats):

    votes=[]

    thresholds=[(0,0.55),(0,0.65),(1,0.50),(2,0.50),(3,0.45),(2,0.55),(4,0.40),(1,0.60)]

    for fidx,thresh in thresholds:

        votes.append(1.0 if feats[fidx]>thresh else 0.0)

    return float(np.mean(votes))

 

def model_volatility(feats):

    base=feats[0]*0.4+feats[2]*0.3+feats[1]*0.3

    vol_factor=feats[4]

    adj=base*(0.6+vol_factor*0.4)

    return float(ml_sigmoid((adj-0.4)*4))

 

def build_features(close,vwap,bbu,bbl,bbm,mn,msn,mhn,rsi_v,atr_v,bw_v,bull):

    bb_range=bbu-bbl if bbu>bbl else 1e-9

    vwap_dist=abs(close-vwap)/vwap

    f0=min(1.0,(vwap_dist*20+0.5)) if bull else min(1.0,((1-vwap_dist*20)+0.5))

    f0=max(0.0,min(1.0,f0))

    bb_pos=(close-bbl)/bb_range

    f1=(1-bb_pos) if bull else bb_pos

    f1=max(0.0,min(1.0,f1))

    macd_norm=ml_sigmoid(mn*100)

    f2=macd_norm if bull else (1-macd_norm)

    hist_norm=ml_sigmoid(mhn*1000)

    f3=hist_norm if bull else (1-hist_norm)

    if bull: f4=max(0.0,min(1.0,(70-rsi_v)/40))

    else: f4=max(0.0,min(1.0,(rsi_v-30)/40))

    return np.array([f0,f1,f2,f3,f4])

 

def run_ml_ensemble(feats, bull):

    scores={

        "Logistic Reg.": model_logistic(feats),

        "Momentum": model_momentum(feats),

        "Mean-Reversion": model_mean_reversion(feats),

        "Random Forest": model_random_forest(feats),

        "Volatility": model_volatility(feats),

    }

    ensemble=float(np.mean(list(scores.values())))

    return ensemble, scores

 

# ═══════════════════════════════════════════════════════════════════════════

# FULL ANALYSIS

# ═══════════════════════════════════════════════════════════════════════════

 

def analyse(df, tf, live_price=None):

    if df is None or len(df)<50: return None

    if live_price:

        df=df.copy(); df.iloc[-1,df.columns.get_loc("Close")]=live_price

 

    c=float(df["Close"].iloc[-1])

    vp=float(calc_vwap(df).iloc[-1])

    bbu_s,bbm_s,bbl_s,bw_s=calc_bb(df)

    bbu,bbm,bbl,bwv=float(bbu_s.iloc[-1]),float(bbm_s.iloc[-1]),float(bbl_s.iloc[-1]),float(bw_s.iloc[-1])

    ml_s,ms_s,mh_s=calc_macd(df)

    mn,msn,mhn=float(ml_s.iloc[-1]),float(ms_s.iloc[-1]),float(mh_s.iloc[-1])

    mhp=float(mh_s.iloc[-2])

    at=float(calc_atr(df).iloc[-1])

    ri=float(calc_rsi(df).iloc[-1])

    stk,stk_d=calc_stoch(df)

    stk_v=float(stk.iloc[-1]); stk_dv=float(stk_d.iloc[-1])

 

    fi_raw,fi2_s,fi13_s=calc_force_index(df)

    fi2_v =float(fi2_s.iloc[-1])  if not np.isnan(fi2_s.iloc[-1])  else 0.0

    fi13_v=float(fi13_s.iloc[-1]) if not np.isnan(fi13_s.iloc[-1]) else 0.0

 

    bull=c>vp; vpct=(c-vp)/vp*100

    sq=bwv<0.018

    brange=bbu-bbl; bpos=(c-bbl)/brange if brange>0 else 0.5

    tl=c<=bbl*1.005; th=c>=bbu*0.995

    bb_ok=(tl if bull else th) or sq

    mx_bull=mn>msn and mhn>0; mx_bear=mn<msn and mhn<0

    mx_ok=mx_bull if bull else mx_bear

    h_ok=(mhn>0 and bull) or (mhn<0 and not bull)

    accel=(mhn>mhp) if bull else (mhn<mhp)

    n=min(10,len(df))

    pt=float(df["Close"].iloc[-n:].iloc[-1]-df["Close"].iloc[-n:].iloc[0])

    mt=float(ml_s.iloc[-n:].iloc[-1]-ml_s.iloc[-n:].iloc[0])

    div_ok=(pt<0 and mt>0) if bull else (pt>0 and mt<0)

 

    checks={

        "vwap": {"label":"Prix vs VWAP", "ok":abs(vpct)>0.01,"val":f"{'>' if bull else '<'} VWAP ({vpct:+.2f}%)","score":1.0 if abs(vpct)>0.05 else 0.5},

        "bb": {"label":"Bollinger Bands", "ok":bb_ok,"val":f"{'Bande inf ✓' if tl else 'Bande sup ✓' if th else f'Pos {bpos:.0%}'}"+(" [SQUEEZE]" if sq else ""),"score":1.0 if bb_ok else 0.3},

        "macd_x": {"label":"MACD Crossover", "ok":mx_ok,"val":f"MACD {mn:.5f} | Sig {msn:.5f}","score":1.0 if mx_ok else 0.2},

        "macd_h": {"label":"Histogramme", "ok":h_ok,"val":f"{mhn:.5f} ({'↑ accél' if accel else '↓ ralentit'})","score":1.0 if h_ok else 0.1},

        "div": {"label":"Divergence MACD", "ok":div_ok,"val":f"{'Div haussière ✓' if (pt<0 and mt>0) else 'Div baissière ✓' if (pt>0 and mt<0) else 'Aucune'}","score":1.0 if div_ok else 0.0},

        "force_idx": {"label":"Force Index(13)", "ok":(fi13_v>0 and bull) or (fi13_v<0 and not bull),"val":f"FI13={fi13_v:.0f} FI2={fi2_v:.0f}","score":0.8 if (fi13_v>0 and bull) or (fi13_v<0 and not bull) else 0.2}

    }

 

    feats=build_features(c,vp,bbu,bbl,bbm,mn,msn,mhn,ri,at,bwv,bull)

    ml_ens,ml_scores=run_ml_ensemble(feats,bull)

    ml_pct=round(ml_ens*100,1)

 

    raw=sum(x["score"] for x in checks.values())

    rsi_b=0.05 if (ri<70 and bull) or (ri>30 and not bull) else -0.03

    tech_conf=(raw/len(checks)+rsi_b)

    final_conf=min(99,max(5,round((tech_conf*0.60+ml_ens*0.40)*100)))

    ok_n=sum(1 for x in checks.values() if x["ok"])

 

    if ok_n>=4 and final_conf>=62: sig="BUY" if bull else "SELL"

    elif sq and ok_n<2: sig="RANGE"

    elif final_conf<38: sig="ATTENDRE"

    elif ok_n>=3: sig="BUY" if bull else "SELL"

    else: sig="ATTENDRE"

 

    if sq: regime="COMPRESSION / SQUEEZE"

    elif c>vp and c>=bbu*0.99: regime="TENDANCE HAUSSIÈRE FORTE"

    elif c<vp and c<=bbl*1.01: regime="TENDANCE BAISSIÈRE FORTE"

    elif bull and tl: regime="MEAN-REVERSION HAUSSIÈRE"

    elif not bull and th: regime="MEAN-REVERSION BAISSIÈRE"

    elif bull: regime="BIAIS HAUSSIER"

    else: regime="BIAIS BAISSIER"

 

    tm,sm=TP_SL.get(tf,(2.0,1.2))

    if sig=="BUY": sl,tp=round(c-at*sm,5),round(c+at*tm,5)

    elif sig=="SELL": sl,tp=round(c+at*sm,5),round(c-at*tm,5)

    else: sl,tp=None,None

 

    fvgs=detect_fvg(df)

    obs=detect_order_blocks(df)

    liq=detect_liquidity(df)

 

    return {

        "tf":tf,"close":c,"vwap":vp,

        "bb_upper":bbu,"bb_mid":bbm,"bb_lower":bbl,"bw":bwv,"squeeze":sq,

        "macd":mn,"macd_sig":msn,"macd_hist":mhn,"rsi":ri,"atr":at,

        "stoch_k":stk_v,"stoch_d":stk_dv,

        "fi2":fi2_v,"fi13":fi13_v,"fi2_s":fi2_s,"fi13_s":fi13_s,

        "checks":checks,"ok_count":ok_n,"confluence":final_conf,

        "ml_ensemble":ml_pct,"ml_scores":ml_scores,

        "signal":sig,"regime":regime,"vwap_bull":bull,

        "sl":sl,"tp":tp,"rr":round(tm/sm,2) if sl else None,

        "fvgs":fvgs,"obs":obs,"liquidity":liq,

        "df_raw":df,

        "bb_upper_s":bbu_s,"bb_mid_s":bbm_s,"bb_lower_s":bbl_s,

        "vwap_s":calc_vwap(df),

        "macd_s":ml_s,"macd_sig_s":ms_s,"macd_hist_s":mh_s,

        "rsi_s":calc_rsi(df),

        "volume": float(df["Volume"].iloc[-1]) if "Volume" in df.columns else 0,

        "fvg_bull": len([f for f in fvgs if f["type"]=="bull"]),

        "fvg_bear": len([f for f in fvgs if f["type"]=="bear"]),

        "ob_bull": len([o for o in obs if o["type"]=="bull"]),

        "ob_bear": len([o for o in obs if o["type"]=="bear"]),

    }

 

# ════════════════════════════════════════════════════════════════   ══════════

# CHART RENDERING

# ═══════════════════════════════════════════════════════════════════════════

 

def render_chart_fallback(res, asset_name):

    df = res["df_raw"].iloc[-80:]

    vwap_l = res["vwap_s"].iloc[-80:]

    bbu_l = res["bb_upper_s"].iloc[-80:]

    bbl_l = res["bb_lower_s"].iloc[-80:]

    macd_l = res["macd_s"].iloc[-80:]

    rsi_l = res["rsi_s"].iloc[-80:]

 

    st.markdown(f"""<div style="font-family:sans-serif;font-size:13px;font-weight:700;

        color:#C9A94B;letter-spacing:2px;margin-bottom:8px;">

        📈 {asset_name} — {res['tf'].upper()} (Graphique natif)</div>""",

        unsafe_allow_html=True)

 

    price_df = pd.DataFrame({

        "Close": df["Close"],

        "VWAP": vwap_l,

        "BB Sup": bbu_l,

        "BB Inf": bbl_l,

    })

    st.line_chart(price_df, height=280, use_container_width=True)

 

    st.markdown('<div style="font-size:11px;color:#4A7EC7;margin:4px 0;">MACD</div>',

                unsafe_allow_html=True)

    st.line_chart(macd_l.rename("MACD"), height=120, use_container_width=True)

 

    st.markdown('<div style="font-size:11px;color:#A78BFA;margin:4px 0;">RSI(14)</div>',

                unsafe_allow_html=True)

    st.line_chart(rsi_l.rename("RSI"), height=120, use_container_width=True)

 

    if res.get("tp"):

        c1, c2 = st.columns(2)

        with c1: st.metric("✅ Take Profit", f"{res['tp']:.5f}")

        with c2: st.metric("🛑 Stop Loss", f"{res['sl']:.5f}")

 

def render_chart(res, asset_name):

    try:

        import plotly.graph_objects as go

        from plotly.subplots import make_subplots

    except:

        render_chart_fallback(res, asset_name)

        return

 

    df=res["df_raw"].iloc[-80:]

    vwap_line=res["vwap_s"].iloc[-80:]

    bbu_line=res["bb_upper_s"].iloc[-80:]

    bbm_line=res["bb_mid_s"].iloc[-80:]

    bbl_line=res["bb_lower_s"].iloc[-80:]

    macd_line=res["macd_s"].iloc[-80:]

    macd_sig_line=res["macd_sig_s"].iloc[-80:]

    hist_line=res["macd_hist_s"].iloc[-80:]

    rsi_line=res["rsi_s"].iloc[-80:]

 

    idx=[str(x)[:16] for x in df.index]

 

    fig=make_subplots(rows=3,cols=1,

        shared_xaxes=True,

        row_heights=[0.55,0.25,0.20],

        vertical_spacing=0.04,

        subplot_titles=["","MACD","RSI"])

 

    colors=["#0FBF5F" if row["Close"]>=row["Open"] else "#D93025" for _,row in df.iterrows()]

    fig.add_trace(go.Candlestick(

        x=idx,open=df["Open"],high=df["High"],low=df["Low"],close=df["Close"],

        increasing_line_color="#0FBF5F",decreasing_line_color="#D93025",

        increasing_fillcolor="#0FBF5F",decreasing_fillcolor="#D93025",

        line_width=1,name="Prix"),row=1,col=1)

 

    fig.add_trace(go.Scatter(x=idx,y=bbu_line,name="BB Sup",

        line=dict(color="#1DB954",width=1,dash="dot"),opacity=0.7),row=1,col=1)

    fig.add_trace(go.Scatter(x=idx,y=bbl_line,name="BB Inf",

        line=dict(color="#E53E3E",width=1,dash="dot"),opacity=0.7,

        fill="tonexty",fillcolor="rgba(100,100,100,0.05)"),row=1,col=1)

    fig.add_trace(go.Scatter(x=idx,y=bbm_line,name="BB Mid",

        line=dict(color="#4A7EC7",width=1,dash="dash"),opacity=0.5),row=1,col=1)

    fig.add_trace(go.Scatter(x=idx,y=vwap_line,name="VWAP",

        line=dict(color="#C9A94B",width=2)),row=1,col=1)

 

    if res["tp"]:

        fig.add_hline(y=res["tp"],line_color="#0FBF5F",line_dash="dash",line_width=1.5,row=1,col=1,

            annotation_text=f"TP {res['tp']:.3f}",annotation_font_color="#0FBF5F",annotation_position="right")

        fig.add_hline(y=res["sl"],line_color="#D93025",line_dash="dash",line_width=1.5,row=1,col=1,

            annotation_text=f"SL {res['sl']:.3f}",annotation_font_color="#D93025",annotation_position="right")

 

    fig.add_trace(go.Scatter(x=idx,y=macd_line,name="MACD",

        line=dict(color="#4A7EC7",width=1.5)),row=2,col=1)

    fig.add_trace(go.Scatter(x=idx,y=macd_sig_line,name="Signal",

        line=dict(color="#C9A94B",width=1.5,dash="dot")),row=2,col=1)

    hist_colors=["#0FBF5F" if v>=0 else "#D93025" for v in hist_line]

    fig.add_trace(go.Bar(x=idx,y=hist_line,name="Histo",

        marker_color=hist_colors,opacity=0.8),row=2,col=1)

 

    fig.add_trace(go.Scatter(x=idx,y=rsi_line,name="RSI",

        line=dict(color="#A78BFA",width=1.5)),row=3,col=1)

    fig.add_hline(y=70,line_color="#D93025",line_width=0.8,line_dash="dot",row=3,col=1)

    fig.add_hline(y=30,line_color="#0FBF5F",line_width=0.8,line_dash="dot",row=3,col=1)

 

    fig.update_layout(

        height=520,

        paper_bgcolor="#060E1A",plot_bgcolor="#060E1A",

        font=dict(color="#8A95A3",family="JetBrains Mono",size=10),

        legend=dict(orientation="h",bgcolor="rgba(0,0,0,0)",

                    font=dict(size=9,color="#8A95A3"),y=1.02),

        xaxis_rangeslider_visible=False,

        margin=dict(l=50,r=20,t=20,b=20),

        title=dict(text=f"{asset_name} — {res['tf'].upper()}",

                   font=dict(color="#C9A94B",size=14,family="Rajdhani"),x=0.5),

    )

    for ax in ["xaxis","xaxis2","xaxis3","yaxis","yaxis2","yaxis3"]:

        fig.update_layout({ax:dict(

            gridcolor="#1A3050",showgrid=True,linecolor="#1A3050",

            tickfont=dict(color="#6B7A8D",size=9))})

 

    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})

 

# ═══════════════════════════════════════════════════════════════════════════

# HELPERS

# ═══════════════════════════════════════════════════════════════════════════

 

def sc(s): 

    return {"BUY":"#0FBF5F","SELL":"#D93025","RANGE":"#E07B2A","ATTENDRE":"#6B7A8D"}.get(s,"#6B7A8D")

 

def sb(s): 

    return {"BUY":"rgba(15,191,95,.08)","SELL":"rgba(217,48,37,.08)","RANGE":"rgba(224,123,42,.08)","ATTENDRE":"rgba(107,122,141,.05)"}.get(s,"")

 

def se(s): 

    return {"BUY":"🟢","SELL":"🔴","RANGE":"🟡","ATTENDRE":"⏸️"}.get(s,"⚪")

 

def cc(c): 

    return "#0FBF5F" if c>=75 else "#C9A94B" if c>=55 else "#E07B2A" if c>=35 else "#D93025"

 

def src_badge(src):

    if src=="binance": return '<span class="badge b-binance">⚡ BINANCE LIVE</span>'

    if src=="oanda": return '<span class="badge b-oanda">🔵 OANDA LIVE</span>'

    return '<span class="badge b-yf">⚠️ YAHOO ~15min</span>'

 

def kz_active(now):

    hm=now.strftime("%H:%M")

    return [k for k in KILL_ZONES if k["start"]<=hm<k["end"]]

 

def modal_html(step,pct):

    return f"""<div style="position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(6,14,26,.95);

     z-index:9999;display:flex;align-items:center;justify-content:center;backdrop-filter:blur(8px);">

  <div style="background:#0F1C2E;border:2px solid #C9A94B;border-radius:16px;padding:30px 34px;

       min-width:290px;max-width:340px;text-align:center;box-shadow:0 0 80px rgba(201,169,75,.3);">

    <div style="font-family:'Rajdhani',sans-serif;font-size:22px;font-weight:700;color:#C9A94B;letter-spacing:2px;margin-bottom:6px;">

      🤖 ANALYSE ML EN COURS

    </div>

    <div style="font-size:11px;color:#6B7A8D;letter-spacing:1px;margin-bottom:20px;min-height:16px;">{step}</div>

    <div style="width:100%;height:8px;background:#1A3050;border-radius:4px;overflow:hidden;margin-bottom:12px;">

      <div style="width:{pct}%;height:100%;background:linear-gradient(90deg,#C9A94B,#F0C96A);border-radius:4px;"></div>

    </div>

    <div style="font-family:'Rajdhani',sans-serif;font-size:42px;font-weight:700;color:#F0C96A;">{pct}%</div>

    <div style="font-size:10px;color:#6B7A8D;margin-top:8px;letter-spacing:1px;">

      MACD · BB · VWAP · 5 Modèles ML · ICT · RISK MGR

    </div>

  </div>

</div>"""

 

# ═══════════════════════════════════════════════════════════════════════════

# RENDER PANELS

# ══════════════════════════════════════════════  ════════════════════════════

 

def render_signal_panel(res):

    s,conf=res["signal"],res["confluence"]

    col=sc(s)

    ccol=cc(conf)

    ml=res["ml_ensemble"]

    st.markdown(f"""

    <div class="card" style="background:{sb(s)};border-color:{col};border-width:2px;text-align:center;padding:18px;">

      <div style="font-family:'Rajdhani',sans-serif;font-size:40px;font-weight:700;color:{col};letter-spacing:3px;">

        {se(s)} {s}

      </div>

      <div style="color:#6B7A8D;font-size:10px;letter-spacing:2px;margin:5px 0 14px 0;">{res['regime']}</div>

      <div style="display:flex;justify-content:center;gap:20px;">

        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;

             width:100px;height:100px;border-radius:50%;border:3px solid {ccol};background:rgba(0,0,0,.3);">

          <div style="font-family:'Rajdhani',sans-serif;font-size:28px;font-weight:700;color:{ccol};line-height:1;">{conf}%</div>

          <div style="font-size:8px;color:#6B7A8D;letter-spacing:1px;">CONFLUENC</div>

        </div>

        <div style="display:flex;flex-direction:column;align-items:center;justify-content:center;

             width:100px;height:100px;border-radius:50%;border:3px solid #7C3AED;background:rgba(0,0,0,.3);">

          <div style="font-family:'Rajdhani',sans-serif;font-size:28px;font-weight:700;color:#A78BFA;line-height:1;">{ml}%</div>

          <div style="font-size:8px;color:#6B7A8D;letter-spacing:1px;">ML SCORE</div>

        </div>

      </div>

    </div>""", unsafe_allow_html=True)

 

def render_ml_panel(res):

    scores=res["ml_scores"]

    rows=""

    for name,score in scores.items():

        pct=round(score*100)

        col=cc(pct)

        direction="🟢 BUY" if (score>0.5 and res["vwap_bull"]) or (score<0.5 and not res["vwap_bull"]) else "🔴 SELL" if score<0.5 else "⚪"

        rows+=f"""

        <tr>

          <td style="color:#B0BCC8;text-align:left;padding:5px 8px;">{name}</td>

          <td style="padding:5px 8px;">

            <div style="width:100%;background:#1A3050;border-radius:3px;height:6px;overflow:hidden;">

              <div style="width:{pct}%;height:6px;background:{col};border-radius:3px;"></div>

            </div>

          </td>

          <td style="color:{col};font-weight:700;padding:5px 8px;">{pct}%</td>

        </tr>"""

    ens=res["ml_ensemble"]

    ecol=cc(ens)

    st.markdown(f"""

    <div class="card card-purple">

      <div style="font-family:'Rajdhani',sans-serif;font-size:13px;color:#A78BFA;letter-spacing:2px;margin-bottom:8px;">

        🤖 5 MODÈLES ML — ENSEMBLE {ens}%

      </div>

      <table style="width:100%;border-collapse:collapse;">{rows}</table>

    </div>""", unsafe_allow_html=True)

 

def render_tpsl(res):

    if res["tp"] is None:

        st.markdown('<div class="card card-orange" style="text-align:center;padding:14px;"><span style="color:#E07B2A;font-family:\'Rajdhani\',sans-serif;font-size:15px;">⏸ Pas de trade — Signal insuffisant</span></div>', unsafe_allow_html=True)

        return

    s,c,tp,sl,at,rr=res["signal"],res["close"],res["tp"],res["sl"],res["atr"],res["rr"]

    col=sc(s)

    td,sd=abs(tp-c),abs(sl-c)

    st.markdown(f"""

    <div class="card" style="border-color:{col};">

      <div style="font-family:'Rajdhani',sans-serif;font-size:13px;color:{col};letter-spacing:2px;margin-bottom:9px;">💰 NIVEAUX — {s} (R:R {rr}:1)</div>

      <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:6px;text-align:center;">

        <div style="background:rgba(15,191,95,.1);border:1px solid #0FBF5F;border-radius:7px;padding:8px;">

          <div style="color:#6B7A8D;font-size:9px;letter-spacing:1px;">TAKE PROFIT</div>

          <div style="color:#0FBF5F;font-family:'Rajdhani',sans-serif;font-size:16px;font-weight:700;">{tp:.5f}</div>

          <div style="color:#0FBF5F;font-size:10px;">+{td:.5f}</div>

        </div>

        <div style="background:rgba(201,169,75,.1);border:1px solid #C9A94B;border-radius:7px;padding:8px;">

          <div style="color:#6B7A8D;font-size:9px;letter-spacing:1px;">PRIX LIVE</div>

          <div style="color:#C9A94B;font-family:'Rajdhani',sans-serif;font-size:16px;font-weight:700;">{c:.5f}</div>

          <div style="color:#6B7A8D;font-size:10px;">ATR {at:.5f}</div>

        </div>

        <div style="background:rgba(217,48,37,.1);border:1px solid #D93025;border-radius:7px;padding:8px;">

          <div style="color:#6B7A8D;font-size:9px;letter-spacing:1px;">STOP LOSS</div>

          <div style="color:#D93025;font-family:'Rajdhani',sans-serif;font-size:16px;font-weight:700;">{sl:.5f}</div>

          <div style="color:#D93025;font-size:10px;">-{sd:.5f}</div>

        </div>

      </div>

    </div>""", unsafe_allow_html=True)

 

def render_checklist(res):

    checks=res["checks"]

    ok_n=res["ok_count"]

    conf=res["confluence"]

    for k,c in checks.items():

        ok=c["ok"]

        col="#0FBF5F" if ok else "#D93025"

        st.markdown(f"""<div class="chk" style="{'background:rgba(15,191,95,.06);' if ok else 'background:rgba(217,48,37,.06);'}{'border-color:#0F3A1F;' if ok else 'border-color:#3A0F0F;'}">

          <span style="font-size:14px;">{'✅' if ok else '❌'}</span>

          <span style="flex:1;color:#DCE8F5;">{c['label']}</span>

          <span style="font-weight:700;font-size:11px;color:{col};">{c['val']}</span>

        </div>""", unsafe_allow_html=True)

    pct=int(ok_n/len(checks)*100)

    ccol=cc(conf)

    st.markdown(f"""<div class="card" style="margin-top:8px;">

      <div style="display:flex;justify-content:space-between;margin-bottom:4px;">

        <span style="font-size:11px;color:#6B7A8D;">Score confluence</span>

        <span style="font-weight:700;color:{ccol};">{ok_n}/{len(checks)} — {conf}%</span>

      </div>

      <div style="width:100%;height:7px;background:#1A3050;border-radius:3px;overflow:hidden;">

        <div style="width:{pct}%;height:100%;background:{ccol};border-radius:3px;"></div>

      </div>

      <div style="display:flex;justify-content:space-between;margin-top:4px;font-size:10px;color:#6B7A8D;">

        <span>RSI {res['rsi']:.1f}</span>

        <span>Stoch K:{res['stoch_k']:.1f} D:{res['stoch_d']:.1f}</span>

        <span>{'🔴 SQUEEZE' if res['squeeze'] else 'BW '+str(round(res['bw'],4))}</span>

      </div>

    </div>""", unsafe_allow_html=True)

 

def render_force_index(res):

    fi2 = res.get("fi2", 0)

    fi13 = res.get("fi13", 0)

    sig = res.get("signal", "")

    atr = res.get("atr", 1)

    c = res.get("close", 1)

    fi = interpret_force_index(fi2, fi13, sig, atr, c)

 

    denom13 = max(abs(fi13), abs(c) * 0.5, 1)

    denom2 = max(abs(fi2), abs(c) * 0.5, 1)

    fi13_pct = min(45, int(abs(fi13) / denom13 * 45))

    fi2_pct = min(45, int(abs(fi2) / denom2 * 45))

 

    fi13_bar_html = (

        f'<div style="position:absolute;left:50%;top:0;height:100%;width:{fi13_pct}%;background:#0FBF5F;opacity:0.85;border-radius:0 4px 4px 0;"></div>'

        if fi13 > 0 else

        f'<div style="position:absolute;right:50%;top:0;height:100%;width:{fi13_pct}%;background:#D93025;opacity:0.85;border-radius:4px 0 0 4px;"></div>'

    )

    fi2_bar_html = (

        f'<div style="position:absolute;left:50%;top:0;height:100%;width:{fi2_pct}%;background:#0FBF5F;opacity:0.85;border-radius:0 4px 4px 0;"></div>'

        if fi2 > 0 else

        f'<div style="position:absolute;right:50%;top:0;height:100%;width:{fi2_pct}%;background:#D93025;opacity:0.85;border-radius:4px 0 0 4px;"></div>'

    )

 

    div_banner = ""

    if fi["divergence"]:

        div_banner = (

            f'<div style="background:rgba(224,123,42,.12);border:1px solid #E07B2A;border-radius:6px;padding:8px 12px;'

            f'margin-top:8px;font-size:11px;color:#E07B2A;font-weight:700;">⚠️ DIVERGENCE FORCE INDEX — Signal {sig} mais FI(13) '

            f"{'baissier' if fi13 < 0 else 'haussier'} → Prudence !</div>"

        )

 

    conf_banner = ""

    if fi["confirmed"]:

        cc = fi["trend_col"]

        conf_banner = (

            f'<div style="background:rgba(15,191,95,.10);border:1px solid {cc};border-radius:6px;'

            f'padding:8px 12px;margin-top:8px;font-size:12px;color:{cc};font-weight:700;text-align:center;">'

            f"✅ FORCE INDEX CONFIRME LA TENDANCE {sig}</div>"

        )

 

    fi2_col = "#0FBF5F" if fi2 > 0 else "#D93025"

    fi13_col = fi["trend_col"]

    fi2_dir = "Conviction ACHAT ↑" if fi2 > 0 else "Conviction VENTE ↓"

    fi13_dir = "HAUSSIER ↑" if fi13 > 0 else "BAISSIER ↓"

 

    html = (

        "<!DOCTYPE html><html><head><style>body{margin:0;padding:8px;background:#060E1A;"

        "font-family:'Rajdhani',sans-serif;color:#DCE8F5;}</style></head><body>"

 

        "<div style=\"background:linear-gradient(135deg,#0A1520,#0A0A20);border:2px solid #A78BFA;border-radius:10px;padding:10px 14px;margin-bottom:10px;text-align:center;\">"

        "<div style=\"font-size:15px;font-weight:700;color:#A78BFA;letter-spacing:2px;\">⚡ FORCE INDEX — Elder Ray</div>"

        "<div style=\"font-size:9px;color:#6B7A8D;margin-top:2px;\">Volume × Variation de Prix — Force et Conviction</div></div>"

 

        "<div style=\"display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-bottom:10px;\">"

        f"<div style=\"background:#0F1C2E;border:1px solid {fi2_col};border-radius:8px;padding:8px;text-align:center;\">"

        "<div style=\"font-size:9px;color:#6B7A8D;\">FI(2) — Court Terme</div>"

        f"<div style=\"font-size:20px;font-weight:700;color:{fi2_col};\">{fi2:+.0f}</div>"

        f"<div style=\"font-size:10px;color:{fi2_col};\">{fi2_dir}</div></div>"

 

        f"<div style=\"background:#0F1C2E;border:1px solid {fi13_col};border-radius:8px;padding:8px;text-align:center;\">"

        "<div style=\"font-size:9px;color:#6B7A8D;\">FI(13) — Tendance</div>"

        f"<div style=\"font-size:20px;font-weight:700;color:{fi13_col};\">{fi13:+.0f}</div>"

        f"<div style=\"font-size:10px;color:{fi13_col};\">{fi13_dir}</div></div></div>"

 

        "<div style=\"margin-bottom:8px;\">"

        f"<div style=\"font-size:10px;color:#6B7A8D;margin-bottom:3px;\">FI(13) Tendance — {fi13_dir}</div>"

        "<div style=\"background:#0F1C2E;border-radius:6px;height:18px;position:relative;overflow:hidden;\">"

        "<div style=\"position:absolute;left:50%;top:0;width:1px;height:100%;background:#1A3050;\"></div>"

        f"{fi13_bar_html}</div></div>"

 

        "<div style=\"margin-bottom:10px;\">"

        f"<div style=\"font-size:10px;color:#6B7A8D;margin-bottom:3px;\">FI(2) Court Terme — {fi2_dir}</div>"

        "<div style=\"background:#0F1C2E;border-radius:6px;height:18px;position:relative;overflow:hidden;\">"

        "<div style=\"position:absolute;left:50%;top:0;width:1px;height:100%;background:#1A3050;\"></div>"

        f"{fi2_bar_html}</div></div>"

 

        "<div style=\"display:flex;flex-direction:column;gap:6px;margin-bottom:8px;\">"

        f"<div style=\"background:rgba(0,0,0,.2);border-left:3px solid {fi13_col};border-radius:5px;padding:7px 11px;font-size:12px;color:{fi13_col};font-weight:700;\">"

        f"📈 {fi['trend_str']}</div>"

        f"<div style=\"background:rgba(0,0,0,.2);border-left:3px solid {fi['entry_col']};border-radius:5px;padding:7px 11px;font-size:11px;color:{fi['entry_col']};\">"

        f"🎯 {fi['entry_sig']}</div></div>"

 

        f"{div_banner}{conf_banner}"

 

        "<div style=\"background:#0F1C2E;border-left:3px solid #A78BFA;border-radius:6px;padding:9px 12px;margin-top:10px;font-size:11px;color:#8A95A3;line-height:1.9;\">"

        "<b style=\"color:#A78BFA;\">📖 REGLES FORCE INDEX :</b><br>"

        "🟢 FI(13) positif = Tendance HAUSSIERE → Favoriser les BUY<br>"

        "🔴 FI(13) negatif = Tendance BAISSIERE → Favoriser les SELL<br>"

        "⚡ FI(2) < 0 en uptrend (FI13>0) = Meilleur moment pour BUY<br>"

        "⚡ FI(2) > 0 en downtrend (FI13<0) = Meilleur moment pour SELL<br>"

        "⚠️ FI(13) diverge du signal = Prudence — attendre confirmation"

        "</div></body></html>"

    )

    

    import streamlit.components.v1 as components

    components.html(html, height=490, scrolling=True)

 

def render_ict(res):

    fvgs=res["fvgs"]

    obs=res["obs"]

    liq=res["liquidity"]

    c=res["close"]

    

    fvg_html=""

    for f in reversed(fvgs[-3:]):

        col="#0FBF5F" if f["type"]=="bull" else "#D93025"

        dist=abs(f["mid"]-c)/c*100

        fvg_html+=f'<div class="ict-item"><span style="color:{col};font-weight:700;">FVG {"📈" if f["type"]=="bull" else "📉"}</span><span style="color:#B0BCC8;font-size:10px;">{f["bot"]:.4f}–{f["top"]:.4f} ({dist:.2f}%)</span></div>'

    

    ob_html=""

    for o in reversed(obs[-3:]):

        col="#0FBF5F" if o["type"]=="bull" else "#D93025"

        dist=abs(o["mid"]-c)/c*100

        ob_html+=f'<div class="ict-item"><span style="color:{col};font-weight:700;">OB {"🟢" if o["type"]=="bull" else "🔴"}</span><span style="color:#B0BCC8;font-size:10px;">{o["bot"]:.4f}–{o["top"]:.4f} ({dist:.2f}%)</span></div>'

    

    bsl_html="".join(f'<span style="color:#D93025;font-size:11px;margin:2px 4px;background:rgba(217,48,37,.1);padding:2px 7px;border-radius:4px;">{v:.4f}</span>' for v in liq["buyside"])

    ssl_html="".join(f'<span style="color:#0FBF5F;font-size:11px;margin:2px 4px;background:rgba(15,191,95,.1);padding:2px 7px;border-radius:4px;">{v:.4f}</span>' for v in liq["sellside"])

 

    st.markdown(f"""<div class="card card-purple">

      <div style="font-family:'Rajdhani',sans-serif;font-size:13px;color:#A78BFA;letter-spacing:2px;margin-bottom:8px;">🎯 NIVEAUX ICT</div>

      <div style="font-size:10px;color:#7C3AED;letter-spacing:1px;margin-bottom:4px;">FAIR VALUE GAPS</div>

      {fvg_html if fvg_html else '<div style="color:#6B7A8D;font-size:11px;padding:4px 8px;">Aucun FVG récent détecté</div>'}

      <div style="font-size:10px;color:#7C3AED;letter-spacing:1px;margin:8px 0 4px 0;">ORDER BLOCKS</div>

      {ob_html if ob_html else '<div style="color:#6B7A8D;font-size:11px;padding:4px 8px;">Aucun OB récent détecté</div>'}

      <div style="font-size:10px;color:#7C3AED;letter-spacing:1px;margin:8px 0 4px 0;">LIQUIDITÉ (Buyside / Sellside)</div>

      <div style="margin-bottom:3px;">

        <span style="font-size:10px;color:#D93025;margin-right:6px;">▲ BSL:</span>{bsl_html if bsl_html else '<span style="color:#6B7A8D;font-size:10px;">–</span>'}

      </div>

      <div>

        <span style="font-size:10px;color:#0FBF5F;margin-right:6px;">▼ SSL:</span>{ssl_html if ssl_html else '<span style="color:#6B7A8D;font-size:10px;">–</span>'}

      </div>

    </div>""", unsafe_allow_html=True)

 

def render_kz(now):

    active_n={k["name"] for k in kz_active(now)}

    items="".join(f"""<div style="display:flex;justify-content:space-between;align-items:center;

         padding:5px 10px;border-radius:6px;margin:3px 0;

         background:rgba(0,0,0,.2);border:1px solid {k['col'] if k['name'] in active_n else '#1A3050'};">

      <span style="color:{k['col'] if k['name'] in active_n else '#2A3A4A'};font-size:12px;">

        {'●' if k['name'] in active_n else '○'} {k['name']}

      </span>

      <span style="color:{k['col'] if k['name'] in active_n else '#2A3A4A'};font-size:10px;font-weight:700;">

        {'✓ ACTIVE' if k['name'] in active_n else k['start']+'–'+k['end']}

      </span>

    </div>""" for k in KILL_ZONES)

    st.markdown(f'<div class="card card-gold"><div style="font-family:\'Rajdhani\',sans-serif;font-size:13px;color:#C9A94B;letter-spacing:2px;margin-bottom:8px;">🎯 KILL ZONES — {now.strftime("%H:%M UTC")}</div>{items}</div>', unsafe_allow_html=True)

 

def render_indicators(res,src):

    c=res["close"]

    rows=[("Prix LIVE",f"{c:.5f}","#F0C96A"),("VWAP",f"{res['vwap']:.5f}","#4A7EC7"),

          ("BB Sup",f"{res['bb_upper']:.5f}","#0FBF5F"),("BB Mid",f"{res['bb_mid']:.5f}","#6B7A8D"),

          ("BB Inf",f"{res['bb_lower']:.5f}","#D93025"),

          ("MACD",f"{res['macd']:.6f}","#C9A94B"),("Sig MACD",f"{res['macd_sig']:.6f}","#6B7A8D"),

          ("Histo",f"{res['macd_hist']:.6f}","#0FBF5F" if res['macd_hist']>0 else "#D93025"),

          ("ATR(14)",f"{res['atr']:.5f}","#6B7A8D"),

          ("RSI(14)",f"{res['rsi']:.1f}","#C9A94B" if 30<res['rsi']<70 else "#D93025"),

          ("Stoch %K",f"{res['stoch_k']:.1f}","#A78BFA"),

          ("Bandwidth",f"{res['bw']:.4f}"+(" 🔴" if res['squeeze'] else ""),"#E07B2A" if res['squeeze'] else "#6B7A8D"),

          ("─────────","────────","#1A3050"),

          ("Force Idx FI(2)", f"{res.get('fi2',0):+.0f}", "#0FBF5F" if res.get('fi2',0)>0 else "#D93025"),

          ("Force Idx FI(13)",f"{res.get('fi13',0):+.0f}", "#0FBF5F" if res.get('fi13',0)>0 else "#D93025"),

          ("FI Tendance", interpret_force_index(res.get('fi2',0),res.get('fi13',0),res.get('signal',''),res.get('atr',1),res.get('close',1))['trend_str'],

                          interpret_force_index(res.get('fi2',0),res.get('fi13',0),res.get('signal',''),res.get('atr',1),res.get('close',1))['trend_col'])]

    rh="".join(f'<tr><td style="color:#6B7A8D;padding:4px 8px;text-align:left;font-size:11px;">{r[0]}</td><td style="color:{r[2]};padding:4px 8px;text-align:right;font-weight:700;font-size:11px;">{r[1]}</td></tr>' for r in rows)

    st.markdown(f'<div class="card card-blue"><div style="font-family:\'Rajdhani\',sans-serif;font-size:12px;color:#4A7EC7;letter-spacing:2px;margin-bottom:8px;">📐 INDICATEURS &nbsp; {src_badge(src)}</div><table style="width:100%;border-collapse:collapse;">{rh}</table></div>', unsafe_allow_html=True)

 

def render_multitf(results):

    rows=""

    for tf,res in results.items():

        if not res: continue

        s,conf=res["signal"],res["confluence"]

        col=sc(s)

        ccol=cc(conf)

        rows+=f'<tr><td style="color:#C9A94B;font-weight:700;padding:5px 8px;">{tf}</td><td style="color:{col};font-weight:700;padding:5px 8px;">{se(s)} {s}</td><td style="color:{ccol};font-weight:700;padding:5px 8px;">{conf:.0f}%</td><td style="color:#A78BFA;padding:5px 8px;">{res.get("ml_ensemble",0):.0f}%</td></tr>'

    st.markdown(f'<div class="card card-gold"><div style="font-family:\'Rajdhani\',sans-serif;font-size:13px;color:#C9A94B;letter-spacing:2px;margin-bottom:8px;">🔭 MULTI-TIMEFRAME 5m → 1h</div><table style="width:100%;border-collapse:collapse;"><thead><tr><th>TF</th><th>Signal</th><th>Conf</th><th>ML</th></tr></thead><tbody>{rows}</tbody></table></div>', unsafe_allow_html=True)

 

# ═══════════════════════════════════════════════════════════════════════════

# RENDER RISK PANEL

# ═══════════════════════════════════════════════════════════════════════════

 

def render_risk_panel(risk_mgr):

    stats = risk_mgr.get_daily_stats()

    should_stop, stop_reason = risk_mgr.should_stop_trading()

    

    col1, col2, col3, col4 = st.columns(4)

    

    with col1:

        equity_change_pct = ((risk_mgr.current_equity / risk_mgr.config.account_balance) - 1) * 100

        equity_col = "#0FBF5F" if equity_change_pct >= 0 else "#D93025"

        st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

             border:2px solid {equity_col};border-radius:6px;">

             <div style="font-size:9px;color:#6B7A8D;">ACCOUNT</div>

             <div style="font-size:18px;font-weight:700;color:{equity_col};">${risk_mgr.current_equity:,.0f}</div>

             <div style="font-size:10px;color:{equity_col};">{equity_change_pct:+.1f}%</div>

        </div>''', unsafe_allow_html=True)

    

    with col2:

        pnl_col = "#0FBF5F" if stats['net_pnl'] >= 0 else "#D93025"

        st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

             border:2px solid {pnl_col};border-radius:6px;">

             <div style="font-size:9px;color:#6B7A8D;">DAILY P&L</div>

             <div style="font-size:18px;font-weight:700;color:{pnl_col};">${stats['net_pnl']:+,.0f}</div>

             <div style="font-size:10px;color:{pnl_col};">{stats['daily_return']:+.2f}%</div>

        </div>''', unsafe_allow_html=True)

    

    with col3:

        dd_col = "#D93025" if stats['current_dd'] < -0.10 else "#C9A94B" if stats['current_dd'] < -0.05 else "#0FBF5F"

        st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

             border:2px solid {dd_col};border-radius:6px;">

             <div style="font-size:9px;color:#6B7A8D;">DRAWDOWN</div>

             <div style="font-size:18px;font-weight:700;color:{dd_col};">{stats['current_dd']:.1%}</div>

             <div style="font-size:9px;color:#6B7A8D;">Max {stats['max_dd']:.1%}</div>

        </div>''', unsafe_allow_html=True)

    

    with col4:

        if should_stop:

            st.markdown(f'''<div style="text-align:center;padding:12px;background:rgba(217,48,37,.15);

                 border:2px solid #D93025;border-radius:6px;">

                 <div style="font-size:9px;color:#D93025;">🛑 STOP</div>

                 <div style="font-size:11px;font-weight:700;color:#FF8A80;">{stop_reason[:20]}...</div>

            </div>''', unsafe_allow_html=True)

        else:

            st.markdown(f'''<div style="text-align:center;padding:12px;background:rgba(15,191,95,.08);

                 border:2px solid #0FBF5F;border-radius:6px;">

                 <div style="font-size:9px;color:#6B7A8D;">TRADES</div>

                 <div style="font-size:18px;font-weight:700;color:#0FBF5F;">{stats['total_trades']}</div>

                 <div style="font-size:9px;color:#0FBF5F;">{stats['wins']}W {stats['losses']}L</div>

            </div>''', unsafe_allow_html=True)

    

    # Detailed stats

    if stats['total_trades'] > 0:

        st.markdown("---")

        s1, s2, s3, s4 = st.columns(4)

        with s1: st.metric("Win Rate", f"{stats['win_rate']:.0f}%", f"{stats['wins']}/{stats['total_trades']}")

        with s2: st.metric("Gross Profit", f"${stats['gross_profit']:+,.0f}")

        with s3: st.metric("Gross Loss", f"${stats['gross_loss']:+,.0f}")

        with s4: 

            if stats['gross_loss'] != 0:

                pf = abs(stats['gross_profit'] / stats['gross_loss'])

                st.metric("Profit Factor", f"{pf:.2f}x", "Positive" if pf > 1 else "Negative")

 

# ═══════════════════════════════════════════════════════════════════════════

# RENDER MACRO FILTER PANEL

# ═══════════════════════════════════════════════════════════════════════════

 

def render_macro_filter_panel(macro_filter):

    macro_filter.fetch_macro_data()

    macro = macro_filter.macro_data

    

    if not macro:

        st.warning("⚠️ Macro data unavailable")

        return

    

    vix = macro.get("vix")

    dxy = macro.get("dxy")

    fg = macro.get("fear_greed")

    

    col1, col2, col3, col4 = st.columns(4)

    

    with col1:

        if vix:

            vix_col = "#D93025" if vix > 25 else "#C9A94B" if vix > 18 else "#0FBF5F"

            st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

                 border:2px solid {vix_col};border-radius:6px;">

                 <div style="font-size:10px;color:#6B7A8D;">VIX</div>

                 <div style="font-size:22px;font-weight:700;color:{vix_col};">{vix:.1f}</div>

            </div>''', unsafe_allow_html=True)

    

    with col2:

        if dxy:

            st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

                 border:2px solid #4A7EC7;border-radius:6px;">

                 <div style="font-size:10px;color:#6B7A8D;">DXY</div>

                 <div style="font-size:22px;font-weight:700;color:#4A7EC7;">{dxy:.2f}</div>

            </div>''', unsafe_allow_html=True)

    

    with col3:

        if fg:

            fg_v = fg["value"]

            fg_col = "#D93025" if fg_v < 25 else "#E07B2A" if fg_v < 45 else "#C9A94B" if fg_v < 55 else "#7EC47A" if fg_v < 75 else "#0FBF5F"

            st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

                 border:2px solid {fg_col};border-radius:6px;">

                 <div style="font-size:10px;color:#6B7A8D;">FEAR/GREED</div>

                 <div style="font-size:22px;font-weight:700;color:{fg_col};">{fg_v}</div>

                 <div style="font-size:9px;color:{fg_col};">{fg["label"]}</div>

            </div>''', unsafe_allow_html=True)

    

    with col4:

        safe, reason = macro_filter.check_event_risk()

        event_col = "#D93025" if not safe else "#0FBF5F"

        event_txt = "🚨 EVENT RISK" if not safe else "✅ SAFE"

        st.markdown(f'''<div style="text-align:center;padding:12px;background:#0F1C2E;

             border:2px solid {event_col};border-radius:6px;">

             <div style="font-size:10px;color:#6B7A8D;">{event_txt}</div>

             <div style="font-size:9px;color:{event_col};">{reason[:25]}...</div>

        </div>''', unsafe_allow_html=True)

 

# ═══════════════════════════════════════════════════════════════════════════

# RENDER SIGNAL VALIDATION PANEL

# ═══════════════════════════════════════════════════════════════════════════

 

def render_signal_validation(metadata):

    approved = metadata.get("approved", False)

    

    col_hdr, col_conf = st.columns([3, 1])

    with col_hdr:

        icon = "✅" if approved else "❌"

        status = "APPROVED" if approved else "REJECTED"

        st.markdown(f"""

        <div style="font-family:'Rajdhani',sans-serif;font-size:18px;font-weight:700;

             color:{'#0FBF5F' if approved else '#D93025'};letter-spacing:2px;">

          {icon} SIGNAL {status}

        </div>""", unsafe_allow_html=True)

    

    with col_conf:

        final_cf = metadata.get("final_confluence", 0)

        cf_col = "#0FBF5F" if final_cf >= 75 else "#C9A94B" if final_cf >= 60 else "#D93025"

        st.markdown(f"""

        <div style="text-align:center;padding:10px;background:#0F1C2

