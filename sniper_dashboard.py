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
from collections import defaultdict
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
    
    .verdict-strong { color: #00ff88; font-weight: bold; }
    .verdict-good { color: #88ff00; }
    .verdict-avg { color: #ffaa00; }
    .verdict-weak { color: #ff4444; font-weight: bold; }
    .reco-box { 
        background: rgba(255, 255, 255, 0.03); border-left: 3px solid #ff6600;
        padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 4px 0;
    }
    .strength-box {
        background: rgba(0, 255, 100, 0.05); border-left: 3px solid #00ff88;
        padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 4px 0;
    }
    .weakness-box {
        background: rgba(255, 50, 50, 0.05); border-left: 3px solid #ff4444;
        padding: 12px 16px; border-radius: 0 8px 8px 0; margin: 4px 0;
    }
    </style>
    """, unsafe_allow_html=True)

MODEL_DIR = "models_storage"
RISK_FILE = "logs/risk_state.json"
MAGIC = 202604

def get_risk_state():
    if os.path.exists(RISK_FILE):
        with open(RISK_FILE) as f:
            return json.load(f)
    return None

def get_session_label(hour: int) -> str:
    if 0 <= hour < 8:   return "Asia"
    if 8 <= hour < 14:  return "London"
    if 14 <= hour < 22: return "New York"
    return "Other"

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


def fetch_closed_trades(since: datetime):
    """Récupère les trades fermés depuis une date donnée avec métadonnées enrichies."""
    deals = mt5.history_deals_get(since, datetime.now())
    if deals is None:
        return []
    trades = []
    for d in deals:
        if d.entry != mt5.DEAL_ENTRY_OUT:
            continue
        dt = datetime.fromtimestamp(d.time)
        trades.append({
            'symbol':  d.symbol,
            'profit':  d.profit + d.swap + d.commission,
            'volume':  d.volume,
            'hour':    dt.hour,
            'session': get_session_label(dt.hour),
            'time':    dt,
            'comment': d.comment,
            'type':    'BUY' if d.type == 0 else 'SELL',
            'magic':   d.magic,
        })
    return trades


def build_supervision_tab(refresh_idx):
    """Construit l'onglet de supervision complet."""
    
    st.markdown("<h2 style='color: #ff6600; text-shadow: 0 0 10px #ff6600;'>🧠 SUPERVISION & ANALYSE</h2>", unsafe_allow_html=True)

    # ─── Filtre temporel ─────────────────────────────────────────────
    period_col1, period_col2 = st.columns([1, 3])
    with period_col1:
        period = st.selectbox("Période d'analyse", ["Aujourd'hui", "7 derniers jours", "30 derniers jours", "Tout"], key=f"period_{refresh_idx}")
    
    if period == "Aujourd'hui":
        since = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    elif period == "7 derniers jours":
        since = datetime.now() - pd.Timedelta(days=7)
    elif period == "30 derniers jours":
        since = datetime.now() - pd.Timedelta(days=30)
    else:
        since = datetime(2024, 1, 1)
    
    trades = fetch_closed_trades(since)
    positions = mt5.positions_get() or []
    
    if not trades:
        st.warning("⏳ Aucun trade fermé sur cette période. En attente de données...")
        return

    # ─── KPI EXPRESS ─────────────────────────────────────────────────
    profits = [t['profit'] for t in trades]
    wins = [p for p in profits if p > 0]
    losses = [p for p in profits if p <= 0]
    wr = len(wins) / len(profits) * 100 if profits else 0
    net = sum(profits)
    pf = abs(sum(wins) / sum(losses)) if losses else float('inf')
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Trades", f"{len(profits)}")
    k2.metric("Win Rate", f"{wr:.1f}%")
    k3.metric("Profit Factor", f"{pf:.2f}")
    k4.metric("P&L Net", f"{net:+,.2f}$")
    k5.metric("Gain Moy", f"{avg_win:+,.1f}$")
    k6.metric("Perte Moy", f"{avg_loss:,.1f}$")
    
    st.divider()

    # ─── 2 COLONNES : Sessions + Symboles ────────────────────────────
    col_sess, col_sym = st.columns(2)
    
    # ─── PERFORMANCE PAR SESSION ─────────────────────────────────────
    with col_sess:
        st.subheader("🌍 Performance par Session")
        session_data = defaultdict(list)
        for t in trades:
            session_data[t['session']].append(t['profit'])
        
        sess_rows = []
        for sess in ["Asia", "London", "New York", "Other"]:
            p = session_data.get(sess, [])
            if not p:
                sess_rows.append({"Session": sess, "Trades": 0, "WR %": 0, "P&L $": 0, "Moy $/T": 0, "Verdict": "—"})
                continue
            w = [x for x in p if x > 0]
            s_wr = len(w) / len(p) * 100
            s_net = sum(p)
            s_avg = s_net / len(p)
            
            if s_wr >= 55 and s_net > 0: verdict = "⭐ FORTE"
            elif s_wr >= 45 and s_net > 0: verdict = "✅ Bonne"
            elif s_wr >= 40: verdict = "⚠️ Moyenne"
            else: verdict = "❌ Faible"
            
            sess_rows.append({
                "Session": sess,
                "Trades": len(p),
                "WR %": round(s_wr, 1),
                "P&L $": round(s_net, 2),
                "Moy $/T": round(s_avg, 1),
                "Verdict": verdict,
            })
        
        st.dataframe(pd.DataFrame(sess_rows), width="stretch", hide_index=True)
        
        # Graphique barres par session
        df_sess = pd.DataFrame(sess_rows)
        df_sess = df_sess[df_sess['Trades'] > 0]
        if not df_sess.empty:
            colors = df_sess['P&L $'].apply(lambda x: '#00ff88' if x >= 0 else '#ff4444')
            fig_sess = go.Figure(go.Bar(
                x=df_sess['Session'], y=df_sess['P&L $'],
                marker_color=colors.tolist(),
                text=df_sess['P&L $'].apply(lambda x: f"{x:+,.0f}$"),
                textposition='outside'
            ))
            fig_sess.update_layout(
                title="P&L par Session", paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', font_color='white',
                height=300, margin=dict(l=0, r=0, t=40, b=0),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_sess, width="stretch", key=f"sess_chart_{refresh_idx}")

    # ─── PERFORMANCE PAR SYMBOLE ─────────────────────────────────────
    with col_sym:
        st.subheader("🎯 Performance par Symbole")
        sym_data = defaultdict(list)
        for t in trades:
            sym_data[t['symbol']].append(t['profit'])
        
        sym_rows = []
        for sym, p in sym_data.items():
            w = [x for x in p if x > 0]
            s_wr = len(w) / len(p) * 100 if p else 0
            s_net = sum(p)
            score = "🔥" * min(3, int(s_wr / 33)) if s_net > 0 else "💀"
            sym_rows.append({
                "Symbole": sym,
                "Trades": len(p),
                "WR %": round(s_wr, 1),
                "P&L $": round(s_net, 2),
                "Best": round(max(p), 2) if p else 0,
                "Worst": round(min(p), 2) if p else 0,
                "Score": score,
            })
        
        sym_rows.sort(key=lambda x: x['P&L $'], reverse=True)
        st.dataframe(pd.DataFrame(sym_rows), width="stretch", hide_index=True)
        
        # Top 10 symboles chart
        df_sym = pd.DataFrame(sym_rows[:10])
        if not df_sym.empty:
            colors = df_sym['P&L $'].apply(lambda x: '#00ff88' if x >= 0 else '#ff4444')
            fig_sym = go.Figure(go.Bar(
                x=df_sym['Symbole'], y=df_sym['P&L $'],
                marker_color=colors.tolist(),
                text=df_sym['P&L $'].apply(lambda x: f"{x:+,.0f}$"),
                textposition='outside'
            ))
            fig_sym.update_layout(
                title="Top 10 Symboles (P&L)", paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)', font_color='white',
                height=300, margin=dict(l=0, r=0, t=40, b=0),
                yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)')
            )
            st.plotly_chart(fig_sym, width="stretch", key=f"sym_chart_{refresh_idx}")

    st.divider()

    # ─── HEATMAP SESSION × SYMBOLE ───────────────────────────────────
    st.subheader("🗺️ Heatmap Sessions × Symboles (P&L)")
    heat_data = defaultdict(lambda: defaultdict(float))
    for t in trades:
        heat_data[t['symbol']][t['session']] += t['profit']
    
    if heat_data:
        syms_list = sorted(heat_data.keys(), key=lambda s: sum(heat_data[s].values()), reverse=True)[:15]
        sessions_list = ["Asia", "London", "New York", "Other"]
        z_vals = [[heat_data[s].get(sess, 0) for sess in sessions_list] for s in syms_list]
        
        fig_heat = go.Figure(go.Heatmap(
            z=z_vals, x=sessions_list, y=syms_list,
            colorscale=[[0, '#ff0000'], [0.5, '#1a1a2e'], [1, '#00ff88']],
            zmid=0,
            text=[[f"{v:+,.0f}$" for v in row] for row in z_vals],
            texttemplate="%{text}", textfont={"size": 11, "color": "white"},
        ))
        fig_heat.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font_color='white', height=max(300, len(syms_list) * 32),
            margin=dict(l=0, r=0, t=10, b=0),
        )
        st.plotly_chart(fig_heat, width="stretch", key=f"heatmap_{refresh_idx}")

    st.divider()

    # ─── EQUITY CURVE PAR SESSION (overlay) ──────────────────────────
    st.subheader("📈 Equity Curve par Session")
    sess_equity = {s: [] for s in ["Asia", "London", "New York", "Other"]}
    running = {s: 0.0 for s in sess_equity}
    sorted_trades = sorted(trades, key=lambda t: t['time'])
    for t in sorted_trades:
        running[t['session']] += t['profit']
        sess_equity[t['session']].append({'time': t['time'], 'equity': running[t['session']]})
    
    fig_eq = go.Figure()
    sess_colors = {"Asia": "#FFD700", "London": "#4488ff", "New York": "#00ff88", "Other": "#888888"}
    for sess, data in sess_equity.items():
        if data:
            df_e = pd.DataFrame(data)
            fig_eq.add_trace(go.Scatter(
                x=df_e['time'], y=df_e['equity'], name=sess,
                mode='lines', line=dict(color=sess_colors[sess], width=2),
                fill='tonexty' if sess != "Asia" else None
            ))
    fig_eq.update_layout(
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        font_color='white', height=350, margin=dict(l=0, r=0, t=10, b=0),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5),
        yaxis=dict(showgrid=True, gridcolor='rgba(255,255,255,0.05)', title="P&L Cumulé ($)"),
    )
    st.plotly_chart(fig_eq, width="stretch", key=f"equity_sess_{refresh_idx}")

    st.divider()

    # ─── ANALYSE : FORCES, FAIBLESSES, RECOMMANDATIONS ──────────────
    st.subheader("🔬 Diagnostic du Bot")
    
    col_f, col_w, col_r = st.columns(3)
    
    # Forces
    with col_f:
        st.markdown("#### 💪 Forces")
        strengths = []
        if wr >= 50:
            strengths.append("Win Rate supérieur à 50% — le modèle discrimine bien")
        if pf >= 2.0:
            strengths.append(f"Profit Factor excellent ({pf:.2f}) — gains >> pertes")
        elif pf >= 1.5:
            strengths.append(f"Bon Profit Factor ({pf:.2f})")
        if avg_win > 0 and avg_loss != 0 and abs(avg_win / avg_loss) >= 2.0:
            strengths.append(f"Ratio G/P = {abs(avg_win/avg_loss):.1f}x → les gains compensent largement")
        # Meilleure session
        best_sess = max(session_data.items(), key=lambda x: sum(x[1]) if x[1] else float('-inf'))
        if best_sess[1] and sum(best_sess[1]) > 0:
            strengths.append(f"Session {best_sess[0]} très profitable ({sum(best_sess[1]):+,.0f}$)")
        # Meilleur symbole
        if sym_rows and sym_rows[0]['P&L $'] > 0:
            strengths.append(f"Meilleur symbole : {sym_rows[0]['Symbole']} ({sym_rows[0]['P&L $']:+,.0f}$)")
        
        if not strengths:
            strengths.append("Pas encore assez de données pour identifier les forces")
        
        for s in strengths:
            st.markdown(f"<div class='strength-box'>✅ {s}</div>", unsafe_allow_html=True)
    
    # Faiblesses
    with col_w:
        st.markdown("#### ⚠️ Faiblesses")
        weaknesses = []
        if wr < 40:
            weaknesses.append(f"Win Rate faible ({wr:.1f}%) — le modèle se trompe souvent")
        if pf < 1.0:
            weaknesses.append(f"Profit Factor < 1 ({pf:.2f}) — le bot PERD de l'argent")
        elif pf < 1.5:
            weaknesses.append(f"Profit Factor fragile ({pf:.2f}) — marge très fine")
        if avg_win > 0 and avg_loss != 0 and abs(avg_win / avg_loss) < 1.0:
            weaknesses.append(f"Ratio G/P < 1 ({abs(avg_win/avg_loss):.2f}) — les pertes sont plus grosses que les gains")
        
        # Sessions faibles
        for sess, p in session_data.items():
            if p and sum(p) < 0 and len(p) >= 3:
                weaknesses.append(f"Session {sess} négative ({sum(p):,.0f}$)")
        
        # Symboles perdants
        losers = [s for s in sym_rows if s['P&L $'] < 0]
        if len(losers) > len(sym_rows) * 0.5:
            weaknesses.append(f"{len(losers)}/{len(sym_rows)} symboles en perte — problème de sélection")
        
        if positions:
            deep_loss = [p for p in positions if p.profit < -100]
            if deep_loss:
                syms = ", ".join(set(p.symbol for p in deep_loss))
                weaknesses.append(f"Positions en forte perte non clôturées : {syms}")
        
        # Sur-trading
        sorted_t = sorted(trades, key=lambda t: t['time'])
        if len(sorted_t) > 3:
            gaps = [(sorted_t[i+1]['time'] - sorted_t[i]['time']).total_seconds() / 60 for i in range(len(sorted_t)-1)]
            if np.mean(gaps) < 3:
                weaknesses.append("Sur-trading détecté (< 3 min entre trades)")
        
        if not weaknesses:
            weaknesses.append("Aucune faiblesse majeure détectée 🎉")
        
        for w in weaknesses:
            st.markdown(f"<div class='weakness-box'>🔴 {w}</div>", unsafe_allow_html=True)
    
    # Recommandations
    with col_r:
        st.markdown("#### 💡 Recommandations")
        recos = []
        
        if wr < 45:
            recos.append("Ré-entraîner les modèles avec plus de données (augmenter TRAIN_SAMPLES)")
            recos.append("Ajouter un filtre de confiance : ne trader que si proba > 60%")
        if pf < 1.5:
            recos.append("Revoir le ratio SL/TP (actuellement 90/200 pts) — essayer 70/250")
        if avg_win > 0 and avg_loss != 0 and abs(avg_win / avg_loss) < 1.5:
            recos.append("Implémenter un trailing stop pour laisser courir les gains")
        
        # Session Other souvent faible
        other_p = session_data.get("Other", [])
        if other_p and sum(other_p) < 0:
            recos.append("Désactiver le trading en session 'Other' (faible liquidité)")
        
        recos.append("Ajouter un filtre de spread max avant ouverture de trade")
        recos.append("Monitorer le slippage réel vs le prix demandé")
        
        for r in recos:
            st.markdown(f"<div class='reco-box'>💡 {r}</div>", unsafe_allow_html=True)
    
    st.divider()

    # ─── JOURNAL DES DERNIERS TRADES ─────────────────────────────────
    st.subheader("📋 Journal des 50 derniers trades")
    recent = sorted(trades, key=lambda t: t['time'], reverse=True)[:50]
    if recent:
        df_journal = pd.DataFrame(recent)
        df_journal['time'] = df_journal['time'].apply(lambda x: x.strftime('%d/%m %H:%M'))
        df_journal['profit'] = df_journal['profit'].round(2)
        st.dataframe(
            df_journal[['time', 'symbol', 'type', 'volume', 'session', 'profit', 'comment']],
            width="stretch", hide_index=True
        )

    st.divider()

    # ═══════════════════════════════════════════════════════════════════
    # EXPORT DES MÉTRIQUES OPTIMALES POUR LE RÉENTRAÎNEMENT
    # ═══════════════════════════════════════════════════════════════════
    st.subheader("🔄 Métriques Optimales pour Réentraînement")
    st.caption("Extraites des performances réelles du bot — utilisez ce JSON pour guider le prochain walk-forward.")

    # Symboles à conserver vs retirer
    profitable_symbols = [s for s in sym_rows if s['P&L $'] > 0 and s['WR %'] >= 40]
    unprofitable_symbols = [s for s in sym_rows if s['P&L $'] <= 0 or s['WR %'] < 35]

    col_keep, col_drop = st.columns(2)
    with col_keep:
        st.markdown("#### ✅ Symboles à conserver")
        if profitable_symbols:
            st.dataframe(pd.DataFrame(profitable_symbols)[['Symbole', 'Trades', 'WR %', 'P&L $']], width="stretch", hide_index=True)
        else:
            st.info("Aucun symbole suffisamment profitable pour l'instant")
    with col_drop:
        st.markdown("#### ❌ Symboles à retirer / réentraîner")
        if unprofitable_symbols:
            st.dataframe(pd.DataFrame(unprofitable_symbols)[['Symbole', 'Trades', 'WR %', 'P&L $']], width="stretch", hide_index=True)
        else:
            st.success("Tous les symboles sont profitables 🎉")

    # Sessions recommandées
    st.markdown("#### 🕐 Sessions de trading recommandées")
    allowed_sessions, blocked_sessions = [], []
    for sess in ["Asia", "London", "New York", "Other"]:
        p = session_data.get(sess, [])
        if p and len([x for x in p if x > 0]) / len(p) * 100 >= 40 and sum(p) > 0:
            allowed_sessions.append(sess)
        else:
            blocked_sessions.append(sess)
    sc1, sc2 = st.columns(2)
    sc1.success(f"**Activer :** {', '.join(allowed_sessions) if allowed_sessions else 'Aucune'}")
    sc2.error(f"**Désactiver :** {', '.join(blocked_sessions) if blocked_sessions else 'Aucune'}")

    # Paramètres SL/TP + Walk-Forward suggérés
    st.markdown("#### 📐 Paramètres suggérés pour le prochain entraînement")
    real_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 2.0
    suggested_sl = 70 if real_ratio < 1.5 else 90
    suggested_tp = 250 if real_ratio < 1.5 else (180 if real_ratio > 3 else 200)
    suggested_samples = 100000 if len(trades) > 50 else 30000
    suggested_min_wr  = max(35.0, round(wr - 5, 0))
    suggested_min_pf  = max(1.2, round(pf * 0.7, 1))

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("SL suggéré", f"{suggested_sl} pts",  delta=f"{suggested_sl - 90:+d} vs actuel")
    c2.metric("TP suggéré", f"{suggested_tp} pts",  delta=f"{suggested_tp - 200:+d} vs actuel")
    c3.metric("TRAIN_SAMPLES", f"{suggested_samples:,}")
    c4.metric("WR min seuil",  f"{suggested_min_wr:.0f}%")
    c5.metric("PF min seuil",  f"{suggested_min_pf:.1f}")

    # Construire le JSON d'export
    retraining_config = {
        "generated_at": datetime.now().isoformat(),
        "period_analyzed": period,
        "total_trades": len(profits),
        "global_metrics": {
            "win_rate":      round(wr, 2),
            "profit_factor": round(pf, 2),
            "net_pnl":       round(net, 2),
            "avg_win":       round(avg_win, 2),
            "avg_loss":      round(avg_loss, 2),
            "ratio_gp":      round(real_ratio, 2),
        },
        "symbols_to_keep":    [s['Symbole'] for s in profitable_symbols],
        "symbols_to_retrain": [s['Symbole'] for s in unprofitable_symbols],
        "allowed_sessions":   allowed_sessions,
        "blocked_sessions":   blocked_sessions,
        "suggested_params": {
            "sl_points":         suggested_sl,
            "tp_points":         suggested_tp,
            "train_samples":     suggested_samples,
            "min_win_rate":      suggested_min_wr,
            "min_profit_factor": suggested_min_pf,
            "n_folds":           5,
        },
        "session_performance": {
            sess: {
                "trades":   len(session_data.get(sess, [])),
                "win_rate": round(len([x for x in session_data.get(sess, []) if x > 0]) / max(1, len(session_data.get(sess, [1]))) * 100, 1),
                "pnl":      round(sum(session_data.get(sess, [])), 2),
            } for sess in ["Asia", "London", "New York", "Other"]
        },
        "symbol_performance": {
            s['Symbole']: {"wr": s['WR %'], "pnl": s['P&L $'], "trades": s['Trades']}
            for s in sym_rows
        },
    }
    
    # Auto-sauvegarde silencieuse à chaque refresh
    try:
        import json as _json
        config_path = os.path.join("models_storage", "retraining_config.json")
        with open(config_path, 'w', encoding='utf-8') as _f:
            _json.dump(retraining_config, _f, indent=2, ensure_ascii=False)
    except Exception as e:
        st.error(f"Erreur d'auto-sauvegarde : {e}")

    # Interface d'export
    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        st.success("✅ Auto-sauvegardé")
        if st.button("💾 Force Export Manuel", key=f"export_btn_{refresh_idx}"):
            st.info("Manuel Export Triggered")
    with col_info:
        st.caption(f"Fichier : `models_storage/retraining_config.json` (Mis à jour: {datetime.now().strftime('%H:%M:%S')})")

    with st.expander("🔍 Aperçu de la config (JSON)", expanded=False):
        st.json(retraining_config)


# Identifiants de connexion (Synchronisés avec le moteur)
LOGIN    = 5049384235
PASSWORD = "LtS!OcK0"
SERVER   = "MetaQuotes-Demo"

def try_mt5_connect():
    if mt5.initialize(login=LOGIN, password=PASSWORD, server=SERVER):
        return True
    # Si échec, on tente sans paramètres (cas où MT5 est déjà loggé manuellement)
    if mt5.initialize():
        return True
    return False

if try_mt5_connect():
    # ─── PRÉPARATION DES ZONES D'AFFICHAGE (STABLE) ──────────────────
    st.markdown("<h1 style='text-align: center; color: #00d4ff; text-shadow: 0 0 15px #00d4ff;'>🛰️ RENAISSANCE AI | COMMAND CENTER</h1>", unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.markdown("### 🖥️ MODULE CONTROLS")
    refresh_rate = st.sidebar.slider("SYNC RATE (SEC)", 2, 30, 5)
    
    # Colonnes du haut (Ancres fixes)
    t1, t2, t3, t4 = st.columns([1,1,1,1])
    area_c1 = t1.empty()
    area_c2 = t2.empty()
    area_c3 = t3.empty()
    area_c4 = t4.empty()
    
    # Onglets principaux (Ancre fixe)
    main_display = st.empty()
    refresh_idx = 0

    while True:
        refresh_idx += 1
        acc = mt5.account_info()
        pos = mt5.positions_get()
        risk = get_risk_state()
        history = mt5.history_deals_get(datetime(2024, 1, 1), datetime.now())

        if 'last_good_data' not in st.session_state:
            st.session_state.last_good_data = None

        if acc is None:
            if st.session_state.last_good_data:
                # Utiliser les caches si MT5 est déconnecté temporairement
                acc, pos, risk, history = st.session_state.last_good_data
                st.sidebar.warning("📡 CONNEXION MT5 PERDUE - AFFICHAGE DERNIER ÉTAT")
            else:
                st.error("⚠️ DATA LINK SEVERED (INITIAL MT5 LINK REQUIRED)")
                time.sleep(5)
                continue
        else:
            # Sauvegarder l'état actuel comme "dernier bon état"
            st.session_state.last_good_data = (acc, pos, risk, history)

        # Calculs
        daily_pnl = acc.equity - (risk['balance_open'] if risk and risk['balance_open'] else acc.balance)
        daily_profit_pct = (daily_pnl / risk['balance_open']) * 100 if risk and risk['balance_open'] else 0

        # Maj Metrics (Injection directe)
        area_c1.metric("TOTAL CAPITAL", f"{acc.balance:,.2f}$")
        area_c2.metric("NET EQUITY", f"{acc.equity:,.2f}$ ({acc.profit:+.2f}$)")
        area_c3.metric("DAILY PnL", f"{daily_pnl:+.2f}$")
        
        # Logique des objectifs (Calculs)
        if 'last_reached' not in st.session_state:
             st.session_state.last_reached = None

        # Fonction interne pour l'animation d'emojis tombants
        def emoji_rain(emoji_char):
            st.markdown(f"""
            <div style="position:fixed; top:0; left:0; width:100vw; height:100vh; pointer-events:none; z-index:9999;">
                <style>
                @keyframes rain {{
                    0% {{ transform: translateY(-10vh) rotate(0deg); opacity: 1; }}
                    100% {{ transform: translateY(100vh) rotate(360deg); opacity: 0; }}
                }}
                .emoji {{ position: absolute; font-size: 2rem; animation: rain 3s linear infinite; }}
                </style>
                {"".join([f'<div class="emoji" style="left:{i*7}%; animation-delay:{i*0.2}s; top:-10%;">{emoji_char}</div>' for i in range(15)])}
            </div>
            """, unsafe_allow_html=True)

        p_buffet, p_soros, p_simons, p_mckay, p_dennis = 0.086, 0.107, 0.1846, 0.317, 0.4615
        tgt_msg, tgt_color, current_reached = "En cours d'ascension...", "#00d4ff", None
        
        if daily_profit_pct >= p_dennis:
            tgt_msg, tgt_color, current_reached = "🐢 RICHARD DENNIS ATTEINT", "#00ff88", "dennis"
        elif daily_profit_pct >= p_mckay:
            tgt_msg, tgt_color, current_reached = "🏛️ OBJECTIF MCKAY ATTEINT", "#ff00ff", "mckay"
        elif daily_profit_pct >= p_simons:
            tgt_msg, tgt_color, current_reached = "🧬 OBJECTIF SIMONS ATTEINT", "#00ff88", "simons"
        elif daily_profit_pct >= p_soros:
            tgt_msg, tgt_color, current_reached = "🏆 OBJECTIF SOROS ATTEINT", "#FFD700", "soros"
        elif daily_profit_pct >= p_buffet:
            tgt_msg, tgt_color, current_reached = "👍 OBJECTIF BUFFET ATTEINT", "#FF9900", "buffet"
            
        if current_reached and st.session_state.last_reached != current_reached:
             if current_reached == "buffet":
                 st.toast("🏅 Objectif Buffet atteint ! Bien démarré.", icon="🏅")
             elif current_reached == "soros":
                 st.balloons()
                 st.toast("🏆 Objectif Soros atteint ! On accélère.", icon="🏆")
             elif current_reached == "simons":
                 emoji_rain("🧬")
                 st.toast("🧬 Objectif Simons atteint ! Précision chirurgicale.", icon="🧬")
             elif current_reached == "mckay":
                 st.balloons()
                 emoji_rain("🏛️")
                 st.toast("🏛️ Objectif McKay atteint ! Niveau Institutionnel.", icon="🏛️")
             elif current_reached == "dennis":
                 st.balloons()
                 emoji_rain("🐢")
                 st.toast("🐢 RICHARD DENNIS ATTEINT : SESSION DE GÉNIE TERMINÉE !", icon="🐢")
             
             st.session_state.last_reached = current_reached
             
        fill_pct = min(100.0, max(0.0, (daily_profit_pct / p_dennis) * 100))
        m1, m2, m3, m4 = (p_buffet/p_dennis)*100, (p_soros/p_dennis)*100, (p_simons/p_dennis)*100, (p_mckay/p_dennis)*100

        # Maj Objectifs (Injection DIRECTE dans area_c4 sans container)
        area_c4.markdown(f"""
        <div style="background: rgba(30, 33, 48, 0.4); padding: 12px; border-radius: 12px; border-left: 5px solid {tgt_color}; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.3);">
            <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 5px;">
                <span style="font-size: 13px; color:#aaa; font-weight:bold;">🎯 OBJECTIFS</span>
                <span style="font-size: 14px; color:{tgt_color}; font-weight:bold; font-family:'Orbitron';">{daily_profit_pct:+.3f}%</span>
            </div>
            <div style="position: relative; height: 12px; font-size:8px; color: #ccc; margin-bottom: 2px;">
                <span style="position:absolute; left:{m1}%; transform:translateX(-50%);">B</span>
                <span style="position:absolute; left:{m2}%; transform:translateX(-50%);">So</span>
                <span style="position:absolute; left:{m3}%; transform:translateX(-50%);">Si</span>
                <span style="position:absolute; left:{m4}%; transform:translateX(-50%);">Mc</span>
                <span style="position:absolute; right:0;">RD</span>
            </div>
            <div style="width: 100%; height: 10px; background: rgba(255,255,255,0.05); border-radius: 5px; overflow: hidden; position:relative; border: 1px solid rgba(255,255,255,0.1);">
                <div style="width: {fill_pct}%; height: 100%; background: linear-gradient(90deg, #00d4ff, {tgt_color}); transition: width 0.5s;"></div>
                <div style="position:absolute; left: {m1}%; top:0; width:1px; height:100%; background:rgba(255,255,255,0.8);"></div>
                <div style="position:absolute; left: {m2}%; top:0; width:1px; height:100%; background:rgba(255,255,255,0.8);"></div>
                <div style="position:absolute; left: {m3}%; top:0; width:1px; height:100%; background:rgba(255,255,255,0.8);"></div>
                <div style="position:absolute; left: {m4}%; top:0; width:1px; height:100%; background:rgba(255,255,255,0.8);"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Onglets principaux (Persistent)
        with main_display.container():
            tab_hud, tab_scanner, tab_intel = st.tabs(["⚡ REAL-TIME HUD", "📡 MARKET SCANNER", "🧠 SUPERVISION & ANALYSE"])

            with tab_hud:
                col_left, col_right = st.columns([2, 1])
                
                with col_left:
                    st.subheader("📡 ACTIVE TRANSMISSIONS (POSITIONS)")
                    if pos:
                        df_pos = pd.DataFrame([p._asdict() for p in pos])
                        df_pos['type'] = df_pos['type'].apply(lambda x: "BUY" if x == 0 else "SELL")
                        df_pos['session'] = df_pos['time'].apply(lambda x: get_session_label(datetime.fromtimestamp(x).hour))
                        df_pos['pnl_total'] = df_pos['profit'] + df_pos['swap']
                        st.dataframe(
                            df_pos[['symbol', 'type', 'volume', 'price_open', 'price_current', 'sl', 'tp', 'pnl_total', 'session']].sort_values('pnl_total', ascending=False),
                            width="stretch", hide_index=True
                        )
                        
                        # Résumé positions
                        total_pnl = df_pos['pnl_total'].sum()
                        nb_win = len(df_pos[df_pos['pnl_total'] > 0])
                        nb_loss = len(df_pos[df_pos['pnl_total'] < 0])
                        pnl_color = "green" if total_pnl >= 0 else "red"
                        st.markdown(f"**Positions :** {len(pos)} | 🟢 {nb_win} gagnantes | 🔴 {nb_loss} perdantes | **P&L flottant : :{pnl_color}[{total_pnl:+,.2f}$]**")
                    else:
                        st.markdown("<h4 style='text-align:center; color:#555;'>No Active Trades</h4>", unsafe_allow_html=True)
                    
                    # Graphique d'Equity Real-time (simulé sur les derniers deals)
                    if history:
                        df_h = pd.DataFrame([d._asdict() for d in history if d.entry != 0])
                        if not df_h.empty:
                            df_h['cum_profit'] = df_h['profit'].cumsum()
                            fig = px.area(df_h, x=df_h.index, y='cum_profit', title="EQUITY CURVE", color_discrete_sequence=['#00d4ff'])
                            fig.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)', font_color='white', margin=dict(l=0,r=0,t=30,b=0))
                            st.plotly_chart(fig, width="stretch", key=f"equity_chart_{refresh_idx}")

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
                        st.plotly_chart(fig_gauge, width="stretch", key=f"risk_gauge_{refresh_idx}")
                    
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
                build_supervision_tab(refresh_idx)

        time.sleep(refresh_rate)
else:
    st.error("COMMAND CENTER OFFLINE: MT5 LINK REQUIRED")

