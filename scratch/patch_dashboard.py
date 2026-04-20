"""
Script de patch — ajoute le module d'export des métriques optimales
pour le réentraînement dans sniper_dashboard.py
"""

import re

PATH = r"d:\AI_HedgeFund\sniper_dashboard.py"

# Lire avec préservation de l'encodage
with open(PATH, encoding="utf-8") as f:
    content = f.read()

# Normaliser les fins de ligne pour la manipulation, on les restituera après
content_normalized = content.replace("\r\n", "\n")

MARKER = "    with st.expander(\"🔍 Aperçu de la config (JSON)\", expanded=False):\n        st.json(retraining_config)"

if MARKER in content_normalized:
    print("Module d'export déjà présent — rien à faire.")
    exit(0)

# Le bloc à trouver : fin du journal des trades, juste avant la fin de build_supervision_tab
OLD = """        st.dataframe(
            df_journal[['time', 'symbol', 'type', 'volume', 'session', 'profit', 'comment']],
            use_container_width=True, hide_index=True
        )


if mt5.initialize():"""

NEW = """        st.dataframe(
            df_journal[['time', 'symbol', 'type', 'volume', 'session', 'profit', 'comment']],
            use_container_width=True, hide_index=True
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
            st.dataframe(pd.DataFrame(profitable_symbols)[['Symbole', 'Trades', 'WR %', 'P&L $']], use_container_width=True, hide_index=True)
        else:
            st.info("Aucun symbole suffisamment profitable pour l'instant")
    with col_drop:
        st.markdown("#### ❌ Symboles à retirer / réentraîner")
        if unprofitable_symbols:
            st.dataframe(pd.DataFrame(unprofitable_symbols)[['Symbole', 'Trades', 'WR %', 'P&L $']], use_container_width=True, hide_index=True)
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

    st.divider()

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

    # Bouton d'export
    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        if st.button("💾 Exporter la config de réentraînement", key=f"export_btn_{refresh_idx}"):
            import json as _json
            config_path = os.path.join("models_storage", "retraining_config.json")
            with open(config_path, 'w', encoding='utf-8') as _f:
                _json.dump(retraining_config, _f, indent=2, ensure_ascii=False)
            st.success("✅ Sauvegardé dans `models_storage/retraining_config.json`")
    with col_info:
        st.caption("Ce JSON peut être lu par `fix1_walk_forward_validation.py` pour filtrer les symboles et ajuster les seuils automatiquement.")

    with st.expander("🔍 Aperçu de la config (JSON)", expanded=False):
        st.json(retraining_config)


if mt5.initialize():"""

if OLD in content_normalized:
    patched = content_normalized.replace(OLD, NEW, 1)
    # Réécrire avec CRLF
    with open(PATH, "w", encoding="utf-8", newline="\r\n") as f:
        f.write(patched)
    print("✅ Patch appliqué avec succès !")
else:
    print("⚠️  Marqueur non trouvé — affichage du contexte autour du journal :")
    idx = content_normalized.find("Journal des 50 derniers")
    print(repr(content_normalized[idx:idx+400]))
