"""
CORRECTION #4 — VWAP journalier correct + target pondérée par amplitude
Ces deux fonctions remplacent directement leurs équivalents dans
train_ultra_optimizer_rl.py et hybride_ai_ultra_engine.py.
"""

import pandas as pd
import numpy as np


def calculate_indicators_corrected(df: pd.DataFrame) -> pd.DataFrame:
    """
    Version corrigée avec :
    1. VWAP reset à chaque session (journée)
    2. vol_change stabilisé (pas de division par 0)
    3. Indicateurs supplémentaires : Bollinger Bands, stochastique
    """
    df = df.copy()

    # ── Indicateurs classiques ────────────────────────────────────────
    for p in [7, 14, 21, 50]:
        delta = df['close'].diff()
        gain  = (delta.where(delta > 0, 0)).rolling(p).mean()
        loss  = (-delta.where(delta < 0, 0)).rolling(p).mean()
        df[f'rsi_{p}']  = 100 - (100 / (1 + (gain / (loss + 1e-10))))
        df[f'ema_{p}']  = df['close'].ewm(span=p, adjust=False).mean()
        df[f'dist_{p}'] = df['close'] - df[f'ema_{p}']

    # ── VWAP corrigé : reset par session journalière ──────────────────
    # Conversion du timestamp MT5 (secondes Unix) → date
    df['_date'] = pd.to_datetime(df['time'], unit='s').dt.date

    df['_cum_vol'] = df.groupby('_date')['tick_volume'].transform('cumsum')
    df['_pv']      = df['close'] * df['tick_volume']
    df['_cum_pv']  = df.groupby('_date')['_pv'].transform('cumsum')
    df['vwap']     = df['_cum_pv'] / (df['_cum_vol'] + 1e-10)
    df.drop(columns=['_date', '_cum_vol', '_pv', '_cum_pv'], inplace=True)

    # ── ATR ───────────────────────────────────────────────────────────
    df['atr'] = (df['high'] - df['low']).rolling(14).mean()

    # ── Vol change (clampé pour éviter les valeurs extrêmes) ─────────
    raw_vol_change = df['tick_volume'].pct_change()
    df['vol_change'] = raw_vol_change.clip(-5, 5)

    # ── Bollinger Bands (20 périodes, 2 sigma) ────────────────────────
    bb_mid         = df['close'].rolling(20).mean()
    bb_std         = df['close'].rolling(20).std()
    df['bb_upper'] = bb_mid + 2 * bb_std
    df['bb_lower'] = bb_mid - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (bb_mid + 1e-10)
    df['bb_pct']   = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-10)

    # ── Stochastique %K / %D (14 périodes) ───────────────────────────
    low14  = df['low'].rolling(14).min()
    high14 = df['high'].rolling(14).max()
    df['stoch_k'] = 100 * (df['close'] - low14) / (high14 - low14 + 1e-10)
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()

    return df.dropna()


def build_target_weighted(df: pd.DataFrame, horizon: int = 5, min_move_atr: float = 0.3) -> pd.Series:
    """
    Target améliorée : signal BUY seulement si le mouvement futur
    dépasse un seuil minimum (exprimé en multiples d'ATR).

    Classe 1 = hausse significative dans les N bougies
    Classe 0 = baisse significative OU mouvement trop faible (bruit)

    Paramètres :
    - horizon       : nombre de bougies forward (défaut 5)
    - min_move_atr  : multiple d'ATR minimum pour être un signal (défaut 0.3)
    """
    future_close  = df['close'].shift(-horizon)
    price_change  = future_close - df['close']
    threshold     = df['atr'] * min_move_atr

    # Signal fort haussier uniquement
    target = np.where(price_change > threshold, 1, 0)
    return pd.Series(target, index=df.index)


# ── Démonstration ──────────────────────────────────────────────────────
if __name__ == "__main__":
    import MetaTrader5 as mt5

    mt5.initialize()
    raw = mt5.copy_rates_from_pos("EURUSD", mt5.TIMEFRAME_M5, 0, 500)
    df  = pd.DataFrame(raw)

    df_feat = calculate_indicators_corrected(df)
    df_feat['target'] = build_target_weighted(df_feat, horizon=5, min_move_atr=0.3)

    print(df_feat[['close', 'vwap', 'bb_pct', 'stoch_k', 'target']].tail(10))
    print(f"\nDistribution des targets : {df_feat['target'].value_counts().to_dict()}")
    mt5.shutdown()
