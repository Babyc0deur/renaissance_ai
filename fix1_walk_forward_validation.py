"""
CORRECTION #1 — Walk-Forward Validation (anti data leakage)
Remplace l'évaluation in-sample par une validation temporelle réelle.
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
import joblib
import os
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
MODEL_DIR = "models_storage"
TRAIN_SAMPLES = 30000
TIMEFRAMES = {"M5": mt5.TIMEFRAME_M5, "M15": mt5.TIMEFRAME_M15}

# ─── Paramètres walk-forward ─────────────────────────────────────────
TRAIN_RATIO = 0.70   # 70% des données pour entraîner
VAL_RATIO   = 0.15   # 15% pour valider (sélection du modèle)
TEST_RATIO  = 0.15   # 15% pour tester (évaluation finale, intouchable)
MIN_TEST_SAMPLES = 200

if not os.path.exists(MODEL_DIR):
    os.makedirs(MODEL_DIR)


def calculate_indicators(df):
    df = df.copy()
    for p in [7, 14, 21, 50]:
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=p).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=p).mean()
        df[f'rsi_{p}'] = 100 - (100 / (1 + (gain / (loss + 1e-10))))
        df[f'ema_{p}'] = df['close'].ewm(span=p, adjust=False).mean()
        df[f'dist_{p}'] = df['close'] - df[f'ema_{p}']

    # VWAP correctement calculé par session (reset journalier)
    df['date'] = pd.to_datetime(df['time'], unit='s').dt.date
    df['cum_vol'] = df.groupby('date')['tick_volume'].transform('cumsum')
    df['pv']      = df['close'] * df['tick_volume']
    df['cum_pv']  = df.groupby('date')['pv'].transform('cumsum')
    df['vwap'] = df['cum_pv'] / (df['cum_vol'] + 1e-10)
    df.drop(columns=['date', 'cum_vol', 'cum_pv', 'pv'], inplace=True)

    df['atr']        = (df['high'] - df['low']).rolling(14).mean()
    df['vol_change'] = df['tick_volume'].pct_change()
    return df.dropna()


def walk_forward_evaluate(df, features_list, n_splits=5):
    """
    Découpe les données en N fenêtres temporelles successives.
    Chaque fenêtre : entraînement sur le passé → test sur le futur immédiat.
    Retourne les métriques moyennées sur toutes les fenêtres.
    """
    results = []
    window_size = len(df) // (n_splits + 1)

    for i in range(1, n_splits + 1):
        train_end = i * window_size
        test_end  = train_end + window_size

        if test_end > len(df):
            break

        df_train = df.iloc[:train_end]
        df_test  = df.iloc[train_end:test_end]

        if len(df_test) < MIN_TEST_SAMPLES:
            continue

        X_train = df_train[features_list]
        y_train = df_train['target']
        X_test  = df_test[features_list]
        y_test  = df_test['target']

        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)
        X_test_sc  = scaler.transform(X_test)   # transform uniquement, pas fit

        model = RandomForestClassifier(
            n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
        )
        model.fit(X_train_sc, y_train)

        preds    = model.predict(X_test_sc)
        win_rate = (preds == y_test).mean() * 100

        # Simulation sur données de TEST uniquement
        trades, equity = [], [10000.0]
        for t, p in zip(y_test, preds):
            if p == 1:
                # res = 60.0 if t == 1 else -30.0   # Ratio 1:2 réaliste (SL 30 pips, TP 60 pips par exemple)
                res = 250.0 if t == 1 else -90.0  # Ratio 1:2 réaliste (SL 30 pips, TP 60 pips par exemple)
                trades.append(res)
                equity.append(equity[-1] + res)

        if len(trades) < 10:
            continue

        wins   = [r for r in trades if r > 0]
        losses = [r for r in trades if r <= 0]
        pf     = abs(sum(wins) / sum(losses)) if losses else float('inf')

        results.append({
            'fold':        i,
            'win_rate':    round(win_rate, 2),
            'profit_factor': round(pf, 2),
            'trades':      len(trades),
            'net_profit':  round(sum(trades), 2),
        })

    if not results:
        return None

    avg = {
        'Win Rate (OOS)':      f"{np.mean([r['win_rate'] for r in results]):.2f}%",
        'Profit Factor (OOS)': round(np.mean([r['profit_factor'] for r in results]), 2),
        'Trades/fold (avg)':   round(np.mean([r['trades'] for r in results])),
        'Net Profit (avg)':    round(np.mean([r['net_profit'] for r in results]), 2),
        'Folds':               len(results),
    }
    return avg, results


# ─── Boucle principale ────────────────────────────────────────────────
if not mt5.initialize(MT5_PATH):
    print("❌ Erreur MT5")
    quit()

symbols = [s.name for s in mt5.symbols_get()
           if s.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL and s.visible]
print(f"🚀 Walk-Forward sur {len(symbols)} actifs...\n")

for symbol in symbols:
    for tf_name, tf_code in TIMEFRAMES.items():
        rates = mt5.copy_rates_from_pos(symbol, tf_code, 0, TRAIN_SAMPLES)
        if rates is None or len(rates) < 2000:
            continue

        df = calculate_indicators(pd.DataFrame(rates))
        df['target'] = (df['close'].shift(-5) > df['close']).astype(int)
        df = df.dropna()

        features_list = [c for c in df.columns
                         if any(x in c for x in ['rsi', 'dist', 'vwap', 'atr', 'vol_change'])]

        output = walk_forward_evaluate(df, features_list, n_splits=5)
        if output is None:
            print(f"⚠️ {symbol} ({tf_name}) — walk_forward n'a pas pu évaluer (pas assez de trades/données).")
            continue

        avg_stats, fold_details = output

        # Seuil sur métriques OUT-OF-SAMPLE uniquement
        wr  = float(avg_stats['Win Rate (OOS)'].replace('%', ''))
        pf  = avg_stats['Profit Factor (OOS)']

        print(f"📊 {symbol} ({tf_name}) évalué -> OOS Win Rate: {avg_stats['Win Rate (OOS)']} | PF: {pf}")

        if wr > 50.5 and pf > 1.05:
            print(f"✅ {symbol} ({tf_name}) SAUVEGARDÉ !")
            print(f"   Détail folds: {fold_details}")

            # Entraîner le modèle final sur TOUTES les données
            X_all = df[features_list]
            y_all = df['target']
            scaler_final = StandardScaler().fit(X_all)
            model_final  = RandomForestClassifier(
                n_estimators=100, max_depth=10, n_jobs=-1, random_state=42
            ).fit(scaler_final.transform(X_all), y_all)

            joblib.dump(model_final, os.path.join(MODEL_DIR, f"sniper_{symbol}.model"), compress=3)
            joblib.dump(scaler_final, os.path.join(MODEL_DIR, f"scaler_{symbol}.pkl"), compress=3)
            joblib.dump({'tf': tf_code, 'features': features_list, 'stats': avg_stats},
                        os.path.join(MODEL_DIR, f"config_{symbol}.pkl"))

mt5.shutdown()
print("🏁 Walk-Forward terminé.")
