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
import threading
import sys

console = Console()

from fix3_kill_switch   import RiskManager
from fix4_vwap_correct  import calculate_indicators_corrected

# ─── Logging ──────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logger = logging.getLogger("Renaissance AI")
logger.setLevel(logging.DEBUG)
fh = RotatingFileHandler("logs/renaissance_engine.log", maxBytes=2_000_000, backupCount=5, encoding="utf-8")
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
CONFIDENCE_THRESHOLD = 0.60 # Seuil de certitude requis (0.60 = 60%)

risk = RiskManager(
    max_daily_loss_pct=100.0,
    max_daily_loss_fixed=5000.0,
    max_drawdown_pct=10.0,
    max_open_trades=1000,
    max_trades_per_day=1000,
    target_mckay_pct=0.317,
    target_dennis_pct=0.4615
)

COOLDOWN = {}
OPEN_POSITIONS = set()


def compute_lot_size(symbol: str, sl_pips: int = 70) -> float:
    acc  = mt5.account_info()
    info = mt5.symbol_info(symbol)
    if acc is None or info is None:
        return 0.01

    # Prudence : risque de 0.107% par defaut
    risk_percent = 0.00107
    risk_amount = acc.balance * risk_percent
    
    # Ajustement dynamique du stop pour le calcul du lot
    current_sl_pips = sl_pips
    
    # Log levier au premier pass
    if not hasattr(compute_lot_size, "_logged"):
        logger.info(f"LEVIER COMPTE : 1:{acc.leverage}")
        compute_lot_size._logged = True
    
    # Calcul valeur du point
    tick_val = info.trade_tick_value
    tick_size = info.trade_tick_size
    
    if tick_size == 0: return 0.01
    
    sl_distance = current_sl_pips * info.point
    
    # lot = risk_amount / (distance_en_points / tick_size * tick_val)
    lot = risk_amount / ( (sl_distance / tick_size) * tick_val )
    
    # Normalisation selon le broker (volume_step)
    step = info.volume_step
    lot = floor(lot / step) * step
    
    lot = max(info.volume_min, min(lot, info.volume_max))
    # Sécurité absolue
    lot = min(lot, 15.0) 
    return round(lot, 2)

from math import floor

POSITION_STATES = {}

def close_partial(pos, amount_to_close):
    symbol = pos.symbol
    info = mt5.symbol_info(symbol)
    if info is None: return None
    step = info.volume_step
    
    amount_to_close = floor(amount_to_close / step) * step
    amount_to_close = max(info.volume_min, min(amount_to_close, info.volume_max))
    
    if amount_to_close >= pos.volume:
        amount_to_close = pos.volume - step
        if amount_to_close < info.volume_min:
            return None
            
    tick = mt5.symbol_info_tick(symbol)
    if tick is None: return None
    close_price = tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask
    close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY
    
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": round(amount_to_close, 2),
        "type": close_type,
        "position": pos.ticket,
        "price": close_price,
        "magic": MAGIC,
        "comment": "Partial",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    
    res = mt5.order_send(request)
    if res and res.retcode != mt5.TRADE_RETCODE_DONE:
        request["type_filling"] = mt5.ORDER_FILLING_RETURN
        res = mt5.order_send(request)
        
    return res

def move_sl_to_breakeven(pos, breakeven_price):
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": pos.symbol,
        "position": pos.ticket,
        "sl": breakeven_price,
        "tp": pos.tp
    }
    return mt5.order_send(request)

def close_all_filtered(filter_mode='all'):
    """Fermeture d'urgence ou sélective des positions."""
    positions = mt5.positions_get()
    if not positions:
        logger.info("Aucune position ouverte à fermer.")
        return

    closed_count = 0
    for pos in positions:
        # Profit net incluant swap et commission si dispo
        profit = pos.profit + getattr(pos, 'swap', 0) + getattr(pos, 'commission', 0)
        
        should_close = False
        if filter_mode == 'all':
            should_close = True
        elif filter_mode == 'winners' and profit > 0:
            should_close = True
        elif filter_mode == 'losers' and profit < 0:
            should_close = True
            
        if should_close:
            symbol = pos.symbol
            tick = mt5.symbol_info_tick(symbol)
            if tick is None: continue
            
            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": pos.volume,
                "type": mt5.ORDER_TYPE_SELL if pos.type == mt5.ORDER_TYPE_BUY else mt5.ORDER_TYPE_BUY,
                "position": pos.ticket,
                "price": tick.bid if pos.type == mt5.ORDER_TYPE_BUY else tick.ask,
                "magic": MAGIC,
                "comment": f"Man: {filter_mode[:3]}",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": mt5.ORDER_FILLING_IOC,
            }
            res = mt5.order_send(request)
            if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                closed_count += 1
            else:
                # Fallback remplissage
                request["type_filling"] = mt5.ORDER_FILLING_RETURN
                mt5.order_send(request)
    
    logger.warning(f"ACTION MANUELLE : {closed_count} positions fermées (Filtre: {filter_mode}).")

def user_command_loop():
    """Boucle d'écoute pour les commandes utilisateur en arrière-plan."""
    while True:
        try:
            print("\n" + "═"*40)
            print("  COMMANDES DE GESTION D'URGENCE")
            print("  [1] TOUT FERMER")
            print("  [2] FERMER LES GAGNANTS")
            print("  [3] FERMER LES PERDANTS")
            print("  [Q] ARRÊTER LE SCRIPT")
            print("═"*40)
            
            choice = input("Option > ").strip().lower()
            
            if choice == '1':
                close_all_filtered('all')
            elif choice == '2':
                close_all_filtered('winners')
            elif choice == '3':
                close_all_filtered('losers')
            elif choice == 'q':
                logger.critical("Interruption utilisateur : Arrêt total...")
                os._exit(0)
            else:
                print("⚠️ Option invalide.")
        except Exception as e:
            print(f"Erreur commande : {e}")
        time.sleep(0.5)

def manage_positions():
    positions = mt5.positions_get()
    if positions is None:
        return
        
    current_tickets = [p.ticket for p in positions]
    for t in list(POSITION_STATES.keys()):
        if t not in current_tickets:
            del POSITION_STATES[t]
            
    for pos in positions:
        ticket = pos.ticket
        if ticket not in POSITION_STATES:
            POSITION_STATES[ticket] = {'partial_tp_taken': False, 'partial_sl_taken': False}
            
        state = POSITION_STATES[ticket]
        symbol = pos.symbol
        vol = pos.volume
        price_open = pos.price_open
        current_price = pos.price_current
        sl = pos.sl
        tp = pos.tp
        type_ = pos.type
        
        if sl == 0.0 or tp == 0.0:
            continue
            
        if type_ == mt5.ORDER_TYPE_BUY:
            tp_dist = tp - price_open
            sl_dist = price_open - sl
            
            if not state['partial_tp_taken'] and tp_dist > 0:
                mid_tp = price_open + tp_dist * 0.5
                if current_price >= mid_tp:
                    res = close_partial(pos, vol * 0.5)
                    move_sl_to_breakeven(pos, price_open)
                    state['partial_tp_taken'] = True
                    logger.info(f"[{symbol}] Buy 50% TP atteint, partial 50% pris et BE.")
                    
            if not state['partial_sl_taken'] and sl_dist > 0:
                mid_sl = price_open - sl_dist * 0.5
                if current_price <= mid_sl:
                    res = close_partial(pos, vol * 0.5)
                    state['partial_sl_taken'] = True
                    logger.info(f"[{symbol}] Buy 50% SL atteint, volume reduit par 2.")
                    
        elif type_ == mt5.ORDER_TYPE_SELL:
            tp_dist = price_open - tp
            sl_dist = sl - price_open

            if not state['partial_tp_taken'] and tp_dist > 0:
                mid_tp = price_open - tp_dist * 0.5
                if current_price <= mid_tp:
                    res = close_partial(pos, vol * 0.5)
                    move_sl_to_breakeven(pos, price_open)
                    state['partial_tp_taken'] = True
                    logger.info(f"[{symbol}] Sell 50% TP atteint, partial 50% pris et BE.")
                    
            if not state['partial_sl_taken'] and sl_dist > 0:
                mid_sl = price_open + sl_dist * 0.5
                if current_price >= mid_sl:
                    res = close_partial(pos, vol * 0.5)
                    state['partial_sl_taken'] = True
                    logger.info(f"[{symbol}] Sell 50% SL atteint, volume reduit par 2.")


def open_trade(symbol: str, side: int):
    info = mt5.symbol_info(symbol)
    tick = mt5.symbol_info_tick(symbol)
    if info is None or tick is None:
        raise RuntimeError(f"Info/tick indisponible pour {symbol}")

    digits = info.digits
    price = round(tick.ask if side == mt5.ORDER_TYPE_BUY else tick.bid, digits)
    
    # Respect du stops_level (distance minimale imposee par le broker)
    min_dist = max(info.trade_stops_level, 70) * info.point
    
    sl_dist  = max(70 * info.point, min_dist)
    tp_dist  = max(200 * info.point, min_dist * 2.5)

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
LOGIN    = 5049384235
PASSWORD = "LtS!OcK0"
SERVER   = "MetaQuotes-Demo"



if not mt5.initialize(path=MT5_PATH, login=LOGIN, password=PASSWORD, server=SERVER):
    logger.critical(f"Échec MT5 (Login) : {mt5.last_error()}")
    if not mt5.login(LOGIN, password=PASSWORD, server=SERVER):
        logger.critical(f"Second échec Login : {mt5.last_error()}")
        raise SystemExit(1)

risk.initialize()
logger.info("=== SCRIPT DÉMARRÉ ===")

# Lancer le thread d'interaction utilisateur
cmd_thread = threading.Thread(target=user_command_loop, daemon=True)
cmd_thread.start()
logger.info("Thread de contrôle manuel activé.")

while True:
    ok, reason = risk.can_trade()
    if not ok:
        if risk.is_killed:
            # Mode Sentinelle : On a fini la journée, mais on garde la connexion pour le dashboard
            logger.warning(f"💎 MODE SENTINELLE ACTIF : {reason}")
            # On laisse passer un peu de temps pour rafraîchir les stats mais on ne fait plus RIEN
            time.sleep(30)
            continue
        else:
            logger.warning(f"Trading suspendu temporairement : {reason}")
            time.sleep(60)
            continue

    manage_positions()

    configs = [f for f in os.listdir(MODEL_DIR) if f.startswith("config_")]

    with console.status("[bold green]⚡ RENAISSANCE AI: BALAYAGE DES ENVIRONS...[/bold green]", spinner="bouncingBar"):
        for f in configs:
            symbol = f.replace("config_", "").replace(".pkl", "")

            if "XAU" in symbol or "GOLD" in symbol:
                continue

            if ERROR_COUNTS.get(symbol, 0) >= MAX_SYMBOL_ERRORS:
                continue

            try:
                positions = mt5.positions_get(symbol=symbol)
                
                # Gestion du Cooldown (anti-spam de trades)
                if positions:
                    OPEN_POSITIONS.add(symbol)
                    continue
                else:
                    if symbol in OPEN_POSITIONS:
                        # Le trade vient de se fermer (SL, BE ou TP), on active le cooldown
                        OPEN_POSITIONS.remove(symbol)
                        COOLDOWN[symbol] = time.time()
                        logger.info(f"[{symbol}] Trade clôturé. Entrée en pause pendant 15 minutes pour éviter le sur-trading.")
                        continue
                    
                    if symbol in COOLDOWN:
                        if time.time() - COOLDOWN[symbol] < 900: # 15 minutes de pause
                            continue
                        else:
                            del COOLDOWN[symbol]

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

                probs = data['m'].predict_proba(X_scaled)[0]
                # Ordre des classes généralement : [-1, 0, 1]
                # Donc probs[0] = Vente, probs[1] = Neutre, probs[2] = Achat
                
                prob_sell = probs[0]
                prob_buy  = probs[2]

                if prob_buy >= CONFIDENCE_THRESHOLD:
                    can, why = risk.can_trade(symbol)
                    if can:
                        logger.info(f"Signal ACHAT détecté pour {symbol} avec une confiance de {prob_buy:.2f}")
                        open_trade(symbol, mt5.ORDER_TYPE_BUY)
                    else:
                        logger.debug(f"{symbol} signal (Achat) ignoré : {why}")
                elif prob_sell >= CONFIDENCE_THRESHOLD:
                    can, why = risk.can_trade(symbol)
                    if can:
                        logger.info(f"Signal VENTE détecté pour {symbol} avec une confiance de {prob_sell:.2f}")
                        open_trade(symbol, mt5.ORDER_TYPE_SELL)
                    else:
                        logger.debug(f"{symbol} signal (Vente) ignoré : {why}")
                # Si aucune probabilité n'atteint le seuil, on reste neutre

                ERROR_COUNTS[symbol] = 0

            except Exception as e:
                ERROR_COUNTS[symbol] = ERROR_COUNTS.get(symbol, 0) + 1
                logger.error(f"{symbol} | Erreur ({ERROR_COUNTS[symbol]}/{MAX_SYMBOL_ERRORS}) : {e}")

    with console.status("[bold cyan]⏳ MARCHÉS SCANNÉS — En attente d'opportunités (60s)...[/bold cyan]", spinner="dots"):
        for _ in range(60):
            time.sleep(1)
