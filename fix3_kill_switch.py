"""
CORRECTION #3 — Kill-switch & gestion du drawdown
Module autonome à importer dans le moteur principal.
"""

import MetaTrader5 as mt5
import logging
import json
import os
from datetime import datetime, date

logger = logging.getLogger("SniperAI.RiskManager")


class RiskManager:
    """
    Gestionnaire de risque centralisé.

    Paramètres configurables :
    - max_daily_loss_pct   : perte journalière max en % du solde (défaut 3%)
    - max_daily_loss_fixed : perte journalière max en USD absolu (défaut 100$)
    - max_drawdown_pct     : drawdown max depuis le pic d'equity (défaut 8%)
    - max_open_trades      : nombre max de positions simultanées (défaut 5)
    - max_trades_per_day   : nombre max de trades par jour (défaut 20)
    """

    STATE_FILE = "logs/risk_state.json"

    def __init__(
        self,
        max_daily_loss_pct:   float = 5.0,
        max_daily_loss_fixed: float = 1000.0,
        max_drawdown_pct:     float = 8.0,
        max_open_trades:      int   = 10,
        max_trades_per_day:   int   = 20,
        target_buffet_pct:    float = 0.086,
        target_soros_pct:     float = 0.107,
        target_simons_pct:    float = 0.1846,
        target_mckay_pct:     float = 0.317,
        target_dennis_pct:     float = 0.4615,
    ):
        self.max_daily_loss_pct   = max_daily_loss_pct
        self.max_daily_loss_fixed = max_daily_loss_fixed
        self.max_drawdown_pct     = max_drawdown_pct
        self.max_open_trades      = max_open_trades
        self.max_trades_per_day   = max_trades_per_day
        self.target_buffet_pct    = target_buffet_pct
        self.target_soros_pct     = target_soros_pct
        self.target_simons_pct    = target_simons_pct
        self.target_mckay_pct     = target_mckay_pct
        self.target_dennis_pct    = target_dennis_pct

        self._state = self._load_state()
        self._killed = False
        self._targets_logged = {"buffet": False, "soros": False, "simons": False, "mckay": False}

    # ─── Persistance de l'état ────────────────────────────────────────
    def _load_state(self) -> dict:
        os.makedirs("logs", exist_ok=True)
        today = str(date.today())
        if os.path.exists(self.STATE_FILE):
            try:
                with open(self.STATE_FILE) as f:
                    s = json.load(f)
                if s.get("date") == today:
                    return s
            except Exception:
                pass
        # Nouvel état pour aujourd'hui
        return {
            "date":          today,
            "trades_today":  0,
            "balance_open":  None,   # solde à l'ouverture de session
            "peak_equity":   None,   # pic d'equity depuis le démarrage
        }

    def _save_state(self):
        with open(self.STATE_FILE, "w") as f:
            json.dump(self._state, f, indent=2)

    # ─── Initialisation en début de session ───────────────────────────
    def initialize(self):
        """Appeler une seule fois au démarrage du moteur."""
        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError("Impossible de récupérer les infos du compte.")

        if self._state["balance_open"] is None:
            self._state["balance_open"] = acc.balance
            self._state["peak_equity"]  = acc.equity
            self._save_state()

        logger.info(
            f"RiskManager initialisé | Solde: {acc.balance}$ | "
            f"Limite perte jour: {self.max_daily_loss_pct}% ou {self.max_daily_loss_fixed}$ | "
            f"Drawdown max: {self.max_drawdown_pct}%"
        )

    # ─── Vérification avant chaque trade ─────────────────────────────
    def can_trade(self, symbol: str = "") -> tuple[bool, str]:
        """
        Retourne (True, "") si le trade est autorisé.
        Retourne (False, raison) si bloqué.
        """
        if self._killed:
            return False, "Kill-switch activé — moteur arrêté"

        acc = mt5.account_info()
        if acc is None:
            return False, "Impossible de lire l'état du compte"

        # Mise à jour du pic d'equity
        if acc.equity > (self._state["peak_equity"] or 0):
            self._state["peak_equity"] = acc.equity
            self._save_state()

        balance_open = self._state["balance_open"] or acc.balance

        # 1. Perte journalière en %
        daily_loss_pct = ((balance_open - acc.equity) / balance_open) * 100
        if daily_loss_pct >= self.max_daily_loss_pct:
            return self._kill(
                f"Perte journaliere {daily_loss_pct:.2f}% >= limite {self.max_daily_loss_pct}%"
            )

        # 2. Perte journalière en montant fixe
        daily_loss_usd = balance_open - acc.equity
        if daily_loss_usd >= self.max_daily_loss_fixed:
            return self._kill(
                f"Perte journaliere {daily_loss_usd:.2f}$ >= limite {self.max_daily_loss_fixed}$"
            )

        # 3. Drawdown depuis le pic
        peak = self._state["peak_equity"] or acc.equity
        drawdown_pct = ((peak - acc.equity) / peak) * 100
        if drawdown_pct >= self.max_drawdown_pct:
            return self._kill(
                f"Drawdown {drawdown_pct:.2f}% >= limite {self.max_drawdown_pct}%"
            )

        # 4. Nombre de positions ouvertes
        open_positions = len(mt5.positions_get() or [])
        if open_positions >= self.max_open_trades:
            return False, f"Max positions ouvertes atteint ({open_positions}/{self.max_open_trades})"

        # 5. Nombre de trades du jour
        if self._state["trades_today"] >= self.max_trades_per_day:
            return False, f"Max trades/jour atteint ({self._state['trades_today']})"

        # 6. Objectifs de Profit
        daily_profit_pct = ((acc.equity - balance_open) / balance_open) * 100
        
        if daily_profit_pct >= self.target_dennis_pct:
             return self._kill(
                f"OBJECTIF RICHARD DENNIS ATTEINT ({daily_profit_pct:.4f}%) >= {self.target_dennis_pct}% - Fermeture session."
            )
        
        if daily_profit_pct >= self.target_mckay_pct and not self._targets_logged["mckay"]:
            logger.info(f"🏛️ OBJECTIF MCKAY ATTEINT : {daily_profit_pct:.4f}%")
            self._targets_logged["mckay"] = True

        if daily_profit_pct >= self.target_simons_pct and not self._targets_logged["simons"]:
            logger.info(f"🧬 OBJECTIF SIMONS ATTEINT : {daily_profit_pct:.4f}%")
            self._targets_logged["simons"] = True

        if daily_profit_pct >= self.target_soros_pct and not self._targets_logged["soros"]:
            logger.info(f"🏆 OBJECTIF SOROS ATTEINT : {daily_profit_pct:.4f}%")
            self._targets_logged["soros"] = True
            
        if daily_profit_pct >= self.target_buffet_pct and not self._targets_logged["buffet"]:
            logger.info(f"🏅 OBJECTIF BUFFET ATTEINT : {daily_profit_pct:.4f}%")
            self._targets_logged["buffet"] = True

        return True, ""

    def record_trade(self):
        """Appeler après chaque trade ouvert avec succès."""
        self._state["trades_today"] += 1
        self._save_state()
        logger.info(f"Trade enregistré — total aujourd'hui: {self._state['trades_today']}")

    def _kill(self, reason: str) -> tuple[bool, str]:
        """Active le kill-switch et log l'événement."""
        if not self._killed:
            self._killed = True
            logger.critical(f"KILL-SWITCH ACTIVE -- {reason}")
            self._close_all_positions()
        return False, reason

    def _close_all_positions(self):
        """Ferme toutes les positions ouvertes en urgence."""
        positions = mt5.positions_get()
        if not positions:
            return

        logger.warning(f"Fermeture urgente de {len(positions)} position(s)...")
        for pos in positions:
            close_type = mt5.ORDER_TYPE_SELL if pos.type == 0 else mt5.ORDER_TYPE_BUY
            tick = mt5.symbol_info_tick(pos.symbol)
            price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask
            request = {
                "action":       mt5.TRADE_ACTION_DEAL,
                "symbol":       pos.symbol,
                "volume":       pos.volume,
                "type":         close_type,
                "position":     pos.ticket,
                "price":        price,
                "magic":        pos.magic,
                "type_time":    mt5.ORDER_TIME_GTC,
            }
            filling_modes = [mt5.ORDER_FILLING_FOK, mt5.ORDER_FILLING_IOC, mt5.ORDER_FILLING_RETURN]
            closed = False
            for mode in filling_modes:
                request["type_filling"] = mode
                res = mt5.order_send(request)
                if res and res.retcode == mt5.TRADE_RETCODE_DONE:
                    logger.info(f"Position fermee : {pos.symbol} ticket={pos.ticket} | mode={mode}")
                    closed = True
                    break
            
            if not closed:
                logger.error(f"Echec closure {pos.symbol} apres tous modes : {res.retcode if res else 'None'}")

    @property
    def is_killed(self) -> bool:
        return self._killed

    def status(self) -> dict:
        """Retourne un résumé de l'état du gestionnaire de risque."""
        acc = mt5.account_info()
        if acc is None:
            return {"error": "compte non disponible"}
        balance_open = self._state["balance_open"] or acc.balance
        peak         = self._state["peak_equity"]  or acc.equity
        return {
            "killed":          self._killed,
            "equity":          acc.equity,
            "daily_loss_pct":  round(((balance_open - acc.equity) / balance_open) * 100, 2),
            "drawdown_pct":    round(((peak - acc.equity) / peak) * 100, 2),
            "trades_today":    self._state["trades_today"],
            "open_positions":  len(mt5.positions_get() or []),
        }
