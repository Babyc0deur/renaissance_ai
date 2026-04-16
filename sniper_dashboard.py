import streamlit as st
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import time
import json
import os
from datetime import datetime
from fix4_vwap_correct import calculate_indicators_corrected

# Configuration digne d'un centre de commandement
st.set_page_config(page_title="RENAISSANCE AI v1.0 | HUD", layout="wide", initial_sidebar_state="collapsed")

# ─── THEME TACTIQUE (CSS Glow & Deep Dark) ──────────────────────────
st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&display=swap');
    
    .stApp { background: radial-gradient(circle, #0a0c10 0%, #050608 100%); color: #e0e0e0; overflow-x: hidden; }
    h1, h2, h3 { font-family: 'Orbitron', sans-serif !important; letter-spacing: 2px; text-transform: uppercase; animation: fadeIn 2s ease-in; }
    
    /* Animation FadeIn */
    @keyframes fadeIn { from { opacity: 0; transform: translateY(-5px); } to { opacity: 1; transform: translateY(0); } }
    
    /* Glow Pulse pour le statut */
    @keyframes pulse-glow { 
        0% { box-shadow: 0 0 5px rgba(0, 212, 255, 0.4); }
        50% { box-shadow: 0 0 20px rgba(0, 212, 255, 0.8); }
        100% { box-shadow: 0 0 5px rgba(0, 212, 255, 0.4); }
    }
    
    /* Scanline effect */
    .stApp::before {
        content: " "; display: block; position: fixed; top: 0; left: 0; bottom: 0; right: 0;
        background: linear-gradient(rgba(18, 16, 16, 0) 50%, rgba(0, 0, 0, 0.25) 50%), linear-gradient(90deg, rgba(255, 0, 0, 0.06), rgba(0, 255, 0, 0.02), rgba(0, 0, 255, 0.06));
        z-index: 1000; background-size: 100% 4px, 3px 100%; pointer-events: none; opacity: 0.15;
    }

    .stMetric { 
        background-color: rgba(30, 33, 48, 0.4); 
        padding: 20px; border-radius: 12px; 
        border-left: 5px solid #00d4ff;
        box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);
        animation: fadeIn 1s ease-out;
        transition: all 0.3s ease-in-out;
    }
    .stMetric:hover { 
        transform: scale(1.02); 
        border-left: 5px solid #00ffff;
        box-shadow: 0 0 20px rgba(0, 212, 255, 0.4);
    }
    
    .status-box { 
        background: rgba(0, 212, 255, 0.05); border: 1px solid rgba(0, 212, 255, 0.3);
        padding: 10px; border-radius: 5px; text-align: center;
        animation: pulse-glow 2s infinite ease-in-out;
    }
    </style>
    """, unsafe_allow_html=True)

MODEL_DIR = "models_storage"
RISK_FILE = "logs/risk_state.json"

def get_risk_state():
    if os.path.exists(RISK_FILE):
        with open(RISK_FILE) as f:
            return json.load(f)
    return None

def calculate_advanced_metrics(deals):
    if not deals or len(deals) < 2:
        return None
    
    df = pd.DataFrame([d._asdict() for d in deals])
    # On ne garde que les deals de type DEAL_ENTRY_OUT (clôture) ou avec un profit non nul
    df = df[df['entry'] != 0] # 1=OUT, 2=INOUT
    if df.empty: return None

    profits = df['profit'].values
    net_profit = df['profit'].sum()
    wins = profits[profits > 0]
    losses = profits[profits < 0]
    
    # 1. Rentabilité
    win_rate = (len(wins) / len(profits)) * 100 if len(profits) > 0 else 0
    profit_factor = abs(wins.sum() / losses.sum()) if len(losses) > 0 else float('inf')
    avg_win = wins.mean() if len(wins) > 0 else 0
    avg_loss = abs(losses.mean()) if len(losses) > 0 else 1e-10
    payoff_ratio = avg_win / avg_loss
    expectancy = (win_rate/100 * avg_win) - ((1-win_rate/100) * avg_loss)

    # 2. Risque & Equity Curve
    equity_curve = df['profit'].cumsum()
    peak = equity_curve.expanding().max()
    drawdown = peak - equity_curve
    max_dd = drawdown.max()
    recovery_factor = net_profit / max_dd if max_dd > 0 else float('inf')
    calmar = (net_profit / max_dd) if max_dd > 0 else 0 # Version simplifiée
    std_dev = profits.std()

    # 3. Performance Ajustée
    # Sharpe simplifié (rendement moyen / std dev)
    sharpe = (profits.mean() / std_dev) * np.sqrt(252) if std_dev > 0 else 0 # 252 jours approx
    
    # Sortino (uniquement volatilité négative)
    neg_std_dev = profits[profits < 0].std()
    sortino = (profits.mean() / neg_std_dev) * np.sqrt(252) if neg_std_dev > 0 else 0

    # 4. Cohérence
    consecutive_wins = 0
    consecutive_losses = 0
    max_wins = 0
    max_losses = 0
    current_wins = 0
    current_losses = 0
    
    for p in profits:
        if p > 0:
            current_wins += 1
            current_losses = 0
        else:
            current_losses += 1
            current_wins = 0
        max_wins = max(max_wins, current_wins)
        max_losses = max(max_losses, current_losses)

    return {
        "net_profit": net_profit,
        "win_rate": win_rate,
        "profit_factor": profit_factor,
        "payoff_ratio": payoff_ratio,
        "expectancy": expectancy,
        "max_dd": max_dd,
        "recovery_factor": recovery_factor,
        "calmar": calmar,
        "std_dev": std_dev,
        "sharpe": sharpe,
        "sortino": sortino,
        "trades_count": len(profits),
        "max_wins": max_wins,
        "max_losses": max_losses
    }

if mt5.initialize():
    st.markdown("<h1 style='text-align: center; color: #00d4ff; text-shadow: 0 0 15px #00d4ff;'>🛰️ SNIPER AI | COMMAND CENTER</h1>", unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown("### 🖥️ MODULE CONTROLS")
    refresh_rate = st.sidebar.slider("SYNC RATE (SEC)", 2, 30, 5)
    
    placeholder = st.empty()
    refresh_idx = 0

    while True:
        refresh_idx += 1
        acc = mt5.account_info()
        pos = mt5.positions_get()
        risk = get_risk_state()
        history = mt5.history_deals_get(datetime(2024, 1, 1), datetime.now())
        stats = calculate_advanced_metrics(history)

        if acc is None:
            st.error("⚠️ DATA LINK SEVERED (MT5 DISCONNECTED)")
            time.sleep(5)
            continue

        with placeholder.container():
            # ─── TOP STATUS BAR ─────────────────────────────────────────
            t1, t2, t3, t4 = st.columns([1,1,1,1])
            
            with t1:
                st.metric("TOTAL CAPITAL", f"{acc.balance:,.2f}$")
            with t2:
                # Formatage demandé par l'utilisateur (Equity + Profit entre parenthèses)
                st.metric("NET EQUITY", f"{acc.equity:,.2f}$ ({acc.profit:+.2f}$)")
            with t3:
                daily_pnl = acc.equity - (risk['balance_open'] if risk and risk['balance_open'] else acc.balance)
                st.metric("DAILY PnL", f"{daily_pnl:+.2f}$", delta_color="normal")
            with t4:
                ks_color = "🟢" if not (risk and acc.equity < (risk['balance_open'] * 0.95)) else "🔴"
                st.markdown(f"<div class='status-box'><b>KILL-SWITCH</b><br><span style='font-size: 1.5rem;'>{ks_color} ACTIVE</span></div>", unsafe_allow_html=True)

            # ─── MAIN TABS ──────────────────────────────────────────────
            tab_hud, tab_scanner, tab_intel = st.tabs(["⚡ REAL-TIME HUD", "📡 MARKET SCANNER", "🧠 QUANT ANALYSIS"])

            with tab_hud:
                col_left, col_right = st.columns([2, 1])
                
                with col_left:
                    st.subheader("📡 ACTIVE TRANSMISSIONS (POSITIONS)")
                    if pos:
                        df_pos = pd.DataFrame([p._asdict() for p in pos])
                        df_pos['type'] = df_pos['type'].apply(lambda x: "BUY" if x == 0 else "SELL")
                        st.dataframe(df_pos[['symbol', 'type', 'volume', 'price_open', 'profit']], use_container_width=True)
                    else:
                        st.markdown("<h4 style='text-align:center; color:#555;'>No Active Trades</h4>", unsafe_allow_html=True)
                    
                    # Graphique d'Equity Real-time (simulé sur les derniers deals)
                    if history:
                        df_h = pd.DataFrame([d._asdict() for d in history if d.entry != 0])
                        if not df_h.empty:
                            df_h['cum_profit'] = df_h['profit'].cumsum()
                            fig = px.area(df_h, x=df_h.index, y='cum_profit', title="EQUITY CURVE", color_discrete_sequence=['#00d4ff'])
                            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', margin=dict(l=0,r=0,t=30,b=0))
                            st.plotly_chart(fig, use_container_width=True, key=f"equity_chart_{refresh_idx}")

                with col_right:
                    st.subheader("🛡️ RISK MONITOR")
                    if risk:
                        # Gauge pour la limite de perte
                        current_loss = max(0, risk['balance_open'] - acc.equity)
                        limit = risk.get('max_daily_loss_fixed', 1000.0)
                        
                        fig_gauge = go.Figure(go.Indicator(
                            mode = "gauge+number",
                            value = current_loss,
                            title = {'text': "DAILY LOSS LIMIT", 'font': {'size': 18}},
                            domain = {'x': [0, 1], 'y': [0, 1]},
                            gauge = {
                                'axis': {'range': [None, limit], 'tickwidth': 1, 'tickcolor': "white"},
                                'bar': {'color': "#00d4ff"},
                                'bgcolor': "rgba(0,0,0,0)",
                                'borderwidth': 2,
                                'bordercolor': "gray",
                                'steps': [
                                    {'range': [0, limit*0.7], 'color': 'rgba(0, 255, 0, 0.1)'},
                                    {'range': [limit*0.7, limit], 'color': 'rgba(255, 0, 0, 0.2)'}],
                                'threshold': {
                                    'line': {'color': "red", 'width': 4},
                                    'thickness': 0.75,
                                    'value': limit}}))
                        fig_gauge.update_layout(paper_bgcolor='rgba(0,0,0,0)', font={'color': "white", 'family': "Orbitron"}, height=300, margin=dict(l=20,r=20,t=40,b=20))
                        st.plotly_chart(fig_gauge, use_container_width=True, key=f"risk_gauge_{refresh_idx}")
                    
                    st.info(f"Last Sync: {datetime.now().strftime('%H:%M:%S')}")

            with tab_scanner:
                symbols = [f.replace("config_", "").replace(".pkl", "") for f in os.listdir(MODEL_DIR) if f.startswith("config_")][:12]
                if symbols:
                    cols = st.columns(4)
                    for i, s in enumerate(symbols):
                        with cols[i % 4]:
                            r = mt5.copy_rates_from_pos(s, mt5.TIMEFRAME_M5, 0, 50)
                            if r is not None:
                                df_s = pd.DataFrame(r)
                                df_s = calculate_indicators_corrected(df_s)
                                val = df_s.iloc[-1]
                                trend = "🔺" if val['close'] > val['vwap'] else "🔻"
                                st.markdown(f"**{s} {trend}**")
                                st.code(f"P: {val['close']:.4f}\nRSI: {val['rsi_14']:.1f}")

            with tab_intel:
                if stats:
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("SHARPE", f"{stats['sharpe']:.2f}")
                    m2.metric("PROFIT FACTOR", f"{stats['profit_factor']:.2f}")
                    m3.metric("WIN RATE", f"{stats['win_rate']:.1f}%")
                    m4.metric("MAX DRAWDOWN", f"{stats['max_dd']:.2f}$")
                    
                    st.divider()
                    st.json(stats) # Pour avoir tout le détail sous la main
                else:
                    st.warning("Awaiting more trade data for quantitative mapping...")

        time.sleep(refresh_rate)
else:
    st.error("COMMAND CENTER OFFLINE: MT5 LINK REQUIRED")

