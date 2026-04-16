"""
MOTEUR PRINCIPAL — Version corrigée intégrant les 4 corrections
Importe RiskManager (fix3) et utilise les indicateurs corrigés (fix4).
"""

import MetaTrader5 as mt5
import pandas as pd
import joblib
import os
import time
import logging
import colorlog
from rich.console import Console
from logging.handlers import RotatingFileHandler
from datetime import datetime

console = Console()

from fix3_kill_switch   import RiskManager
from fix4_vwap_correct  import calculate_indicators_corrected

# ─── Logging ──────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logger = logging.getLogger("SniperAI")
logger.setLevel(logging.DEBUG)
fh = RotatingFileHandler("logs/sniper_engine.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s"))

color_formatter = colorlog.ColoredFormatter(
    "%(log_color)s[%(asctime)s] ⚡ %(levelname)-8s ➤ %(message)s",
    datefmt="%H:%M:%S",
    reset=True,
    log_colors={
        'DEBUG':    'cyan',
        'INFO':     'green',
        'WARNING':  'yellow',
        'ERROR':    'bold_red',
        'CRITICAL': 'bg_red,white',
    }
)

ch = logging.StreamHandler()
ch.setLevel(logging.INFO)
ch.setFormatter(color_formatter)

logger.addHandler(fh)
logger.addHandler(ch)

# ─── Paramètres ───────────────────────────────────────────────────────
MT5_PATH  = r"C:\Program Files\MetaTrader 5\terminal64.exe"
MODEL_DIR = "models_storage"
MAGIC     = 202604
CACHE     = {}
ERROR_COUNTS = {}
MAX_SYMBOL_ERRORS = 10

risk = RiskManager(
    max_daily_loss_pct=4.0,
    max_daily_loss_fixed=400.0,
    max_drawdown_pct=10.0,
    max_open_trades=1000,
    max_trades_per_day=1000
)


def compute_lot_size(symbol: str, sl_pips: int = 100) -> float:
    acc  = mt5.account_info()
    info = mt5.symbol_info(symbol)
    if acc is None or info is None:
        return 0.01

    # Prudence : risque de 0.05% par defaut
    risk_percent = 0.001
    risk_amount = acc.balance * risk_percent
    
    # Log levier au premier pass
    if not hasattr(compute_lot_size, "_logged"):
        logger.info(f"LEVIER COMPTE : 1:{acc.leverage}")
        compute_lot_size._logged = True
    
    # Calcul valeur du point (Pip Value)
    # Pour MT5 : info.trade_tick_value est la valeur monétaire d'une variation de tick_size
    tick_val = info.trade_tick_value
    tick_size = info.trade_tick_size
    
    if tick_size == 0: return 0.01
    
    # Combien de lots pour risquer risk_amount sur un stop de X points
    # sl_value = sl_points * tick_val / tick_size
    sl_points = sl_pips * info.point # Si on considère pips comme multiplicateur de point
    # On va utiliser une approche plus simple et robuste :
    # Si le stop est de 300 points : sl_distance = 300 * info.point
    sl_distance = sl_pips * info.point
    
    # lot = risk_amount / (distance_en_points / tick_size * tick_val)
    lot = risk_amount / ( (sl_distance / tick_size) * tick_val )
    
    # Normalisation selon le broker (volume_step)
    step = info.volume_step
    lot = floor(lot / step) * step
    
    lot = max(info.volume_min, min(lot, info.volume_max))
    return round(lot, 2) # On garde 2 par sécu mais le volume_step est plus important

from math import floor


def open_trade(symbol: str, side: int):
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if info is None or tick is None:
        raise RuntimeError(f"Info/tick indisponible pour {symbol}")

    digits = info.digits
    price = round(tick.ask if side == mt5.ORDER_TYPE_BUY else tick.bid, digits)
    
    # Respect du stops_level (distance minimale imposee par le broker)
    min_dist = max(info.trade_stops_level, 100) * info.point
    sl_dist  = max(100 * info.point, min_dist)
    tp_dist  = max(350 * info.point, min_dist * 2)

    sl    = round(price - sl_dist if side == mt5.ORDER_TYPE_BUY else price + sl_dist, digits)
    tp    = round(price + tp_dist if side == mt5.ORDER_TYPE_BUY else price - tp_dist, digits)
    lot   = compute_lot_size(symbol)

    request = {
        "action":       mt5.TRADE_ACTION_DEAL,
        "symbol":       symbol, "volume": lot, "type": side,
        "price":        0.0, # 0.0 pour exécution au marché sur de nombreux brokers
        "magic":        MAGIC, "comment": "",
        "type_time":    mt5.ORDER_TIME_GTC,
    }
    
    # Pre-check marge
    # Pour eval d'une requete au prix du marche, MT5 peut remonter margin=0 si symbol/mode pose probleme
    check_res = mt5.order_check(request)
    if check_res and check_res.margin == 0.0:
        logger.warning(f"Trade ignoré {symbol} | Marge requise estimée à 0.0. Trade annulé selon les instructions.")
        return # On stoppe l'execution du trade proprement
    
    # Essayer plusieurs modes de remplissage pour compatibilité broker
    filling_modes = [mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN]
    res = None
    last_error_code = "None"

    for mode in filling_modes:
        request["type_filling"] = mode
        res = mt5.order_send(request)
        if res and res.retcode == mt5.TRADE_RETCODE_DONE:
            direction = "BUY" if side == mt5.ORDER_TYPE_BUY else "SELL"
            logger.info(f"TRADE OUVERT | {symbol} | {direction} | lot={lot} | mode={mode}")
            
            # Application du SL/TP (Mode ECN)
            ticket = res.order
            sl_request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "symbol": symbol,
                "position": ticket,
                "sl": sl, "tp": tp
            }
            res_sl = mt5.order_send(sl_request)
            if res_sl and res_sl.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"SL/TP APPLIQUES | {symbol} | SL={sl} TP={tp}")
            else:
                logger.warning(f"Echec SL/TP pour {symbol} : {res_sl.retcode if res_sl else 'None'}")
                
            risk.record_trade()
            return
        last_error_code = res.retcode if res else "None"
        if res:
             logger.debug(f"{symbol} | Tentative mode={mode} echec code={res.retcode}")

    # Diagnostic marge
    margin_required = mt5.order_check(request).margin if mt5.order_check(request) else "Inconnue"
    logger.error(f"Echec Final {symbol} | lot={lot} sl={sl} tp={tp} | Marge Requise Estimee: {margin_required} | code={last_error_code}")
    # On ne lève plus d'exception RuntimeError ici pour ne pas planter le script en boucle
    # raise RuntimeError(f"Trade rejete {symbol} code={last_error_code}")
    logger.warning(f"Trade annulé pour {symbol} suite aux rejets successifs. Le système continue.")
    return False


# ─── Démarrage ────────────────────────────────────────────────────────
LOGIN    = 12010591
PASSWORD = "Ps!3BU[1Y"
SERVER   = "FundingPips2-SIM"

if not mt5.initialize(path=MT5_PATH, login=LOGIN, password=PASSWORD, server=SERVER):
    logger.critical(f"Échec MT5 (Login) : {mt5.last_error()}")
    if not mt5.login(LOGIN, password=PASSWORD, server=SERVER):
        logger.critical(f"Second échec Login : {mt5.last_error()}")
        raise SystemExit(1)

risk.initialize()
logger.info("=== MOTEUR SNIPER AI v2 DÉMARRÉ ===")

while True:
    # Vérification globale du risque avant tout
    ok, reason = risk.can_trade()
    if not ok:
        logger.warning(f"Trading suspendu : {reason}")
        if risk.is_killed:
            logger.critical("Moteur arrêté par kill-switch.")
            mt5.shutdown()
            break
        time.sleep(60)
        continue

    configs = [f for f in os.listdir(MODEL_DIR) if f.startswith("config_")]

    with console.status("[bold green]⚡ SNIPER AI: BALAYAGE DES MARCHÉS...[/bold green]", spinner="bouncingBar"):
        for f in configs:
            symbol = f.replace("config_", "").replace(".pkl", "")

            if ERROR_COUNTS.get(symbol, 0) >= MAX_SYMBOL_ERRORS:
                continue

            try:
                if mt5.positions_get(symbol=symbol):
                    continue

                # Recharger si fichier modifié
                model_path    = os.path.join(MODEL_DIR, f"sniper_{symbol}.model")
                current_mtime = os.path.getmtime(model_path)
                if symbol not in CACHE or CACHE[symbol]['mtime'] != current_mtime:
                    c = joblib.load(os.path.join(MODEL_DIR, f))
                    CACHE[symbol] = {
                        'm':     joblib.load(model_path),
                        's':     joblib.load(os.path.join(MODEL_DIR, f"scaler_{symbol}.pkl")),
                        'tf':    c['tf'], 'feats': c['features'],
                        'mtime': current_mtime,
                    }
                    logger.info(f"Modèle {symbol} (re)chargé.")

                data  = CACHE[symbol]
                rates = mt5.copy_rates_from_pos(symbol, data['tf'], 0, 100)
                if rates is None or len(rates) < 50:
                    continue

                df_feat  = calculate_indicators_corrected(pd.DataFrame(rates))
                X        = df_feat[data['feats']].iloc[-1:]
                X_scaled = data['s'].transform(X)

                if data['m'].predict(X_scaled)[0] == 1:
                    can, why = risk.can_trade(symbol)
                    if can:
                        open_trade(symbol, mt5.ORDER_TYPE_BUY)
                    else:
                        logger.debug(f"{symbol} signal ignoré : {why}")

                ERROR_COUNTS[symbol] = 0

            except Exception as e:
                ERROR_COUNTS[symbol] = ERROR_COUNTS.get(symbol, 0) + 1
                logger.error(f"{symbol} | Erreur ({ERROR_COUNTS[symbol]}/{MAX_SYMBOL_ERRORS}) : {e}")

    time.sleep(30)
