"""
SUPERVISION EN TEMPS RÉEL — Renaissance AI
Dashboard terminal qui suit les performances live du bot pour identifier
ses forces, faiblesses et les axes d'amélioration.

Usage : python supervision.py
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import time
import os
from datetime import datetime, timedelta
from collections import defaultdict
from math import floor

from rich.console import Console
from rich.layout import Layout
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.columns import Columns
from rich import box
from rich.progress import BarColumn, Progress, TextColumn

# ─── Config ───────────────────────────────────────────────────────────
MT5_PATH = r"C:\Program Files\MetaTrader 5\terminal64.exe"
LOGIN    = 5049384235
PASSWORD = "LtS!OcK0"
SERVER   = "MetaQuotes-Demo"
MAGIC    = 202604
REFRESH  = 3  # secondes entre chaque refresh

console = Console()

# ─── Connexion MT5 ────────────────────────────────────────────────────
if not mt5.initialize(path=MT5_PATH, login=LOGIN, password=PASSWORD, server=SERVER):
    console.print(f"[bold red]Erreur connexion MT5 : {mt5.last_error()}[/bold red]")
    raise SystemExit(1)

console.print("[bold green]✔ Connecté à MT5[/bold green]")

# ─── Historique de session en mémoire ─────────────────────────────────
session_history = []  # liste de dicts pour les trades fermés cette session


def get_session_label(hour: int) -> str:
    if 0 <= hour < 8:   return "Asia"
    if 8 <= hour < 14:  return "London"
    if 14 <= hour < 22: return "New York"
    return "Other"


def fetch_closed_today() -> list[dict]:
    """Récupère les trades fermés depuis minuit aujourd'hui."""
    today = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
    deals = mt5.history_deals_get(today, datetime.now())
    if deals is None:
        return []

    trades = []
    for d in deals:
        if d.magic != MAGIC:
            continue
        if d.entry != mt5.DEAL_ENTRY_OUT:  # seulement les clôtures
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
        })
    return trades


def build_account_panel() -> Panel:
    """Panneau infos compte."""
    acc = mt5.account_info()
    if acc is None:
        return Panel("[red]Compte indisponible[/red]", title="Compte")

    balance = acc.balance
    equity  = acc.equity
    margin  = acc.margin
    free_m  = acc.margin_free
    pnl     = equity - balance
    pnl_col = "[green]" if pnl >= 0 else "[red]"

    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold cyan")
    t.add_column()
    t.add_row("Balance",         f"[white]{balance:,.2f} $[/white]")
    t.add_row("Equity",          f"[white]{equity:,.2f} $[/white]")
    t.add_row("P&L flottant",    f"{pnl_col}{pnl:+,.2f} $[/{pnl_col[1:-1]}]")
    t.add_row("Marge utilisée",  f"[yellow]{margin:,.2f} $[/yellow]")
    t.add_row("Marge libre",     f"[green]{free_m:,.2f} $[/green]")
    t.add_row("Levier",          f"[white]1:{acc.leverage}[/white]")

    return Panel(t, title="[bold yellow]💰 Compte[/bold yellow]", border_style="yellow")


def build_positions_table() -> Panel:
    """Tableau des positions ouvertes avec état détaillé."""
    positions = mt5.positions_get()
    if not positions:
        return Panel("[dim]Aucune position ouverte[/dim]", title="[bold cyan]📊 Positions Ouvertes[/bold cyan]", border_style="cyan")

    t = Table(box=box.SIMPLE_HEAD, header_style="bold magenta", show_lines=False)
    t.add_column("Symbole",   style="cyan",   no_wrap=True)
    t.add_column("Dir",       justify="center")
    t.add_column("Lot",       justify="right")
    t.add_column("Ouverture", justify="right", style="dim")
    t.add_column("Actuel",    justify="right")
    t.add_column("SL",        justify="right", style="red")
    t.add_column("TP",        justify="right", style="green")
    t.add_column("P&L $",     justify="right")
    t.add_column("Session",   justify="center")

    for pos in sorted(positions, key=lambda p: p.profit, reverse=True):
        pnl    = pos.profit + getattr(pos, 'swap', 0)
        pnl_s  = f"[green]+{pnl:,.2f}[/green]" if pnl >= 0 else f"[red]{pnl:,.2f}[/red]"
        dir_s  = "[green]▲ BUY[/green]"  if pos.type == mt5.ORDER_TYPE_BUY else "[red]▼ SELL[/red]"

        # Progression vers TP ou SL
        hour   = datetime.fromtimestamp(pos.time).hour
        sess   = get_session_label(hour)
        sess_c = {"Asia": "yellow", "London": "blue", "New York": "green", "Other": "dim"}[sess]

        t.add_row(
            pos.symbol,
            dir_s,
            f"{pos.volume:.2f}",
            f"{pos.price_open:.5f}",
            f"{pos.price_current:.5f}",
            f"{pos.sl:.5f}" if pos.sl else "—",
            f"{pos.tp:.5f}" if pos.tp else "—",
            pnl_s,
            f"[{sess_c}]{sess}[/{sess_c}]",
        )

    total_pnl = sum(p.profit + getattr(p, 'swap', 0) for p in positions)
    col = "green" if total_pnl >= 0 else "red"
    t.add_section()
    t.add_row("", "", "", "", "", "", "[bold]TOTAL[/bold]", f"[bold {col}]{total_pnl:+,.2f}[/bold {col}]", "")

    return Panel(t, title=f"[bold cyan]📊 Positions Ouvertes ({len(positions)})[/bold cyan]", border_style="cyan")


def build_performance_panel(trades: list[dict]) -> Panel:
    """Stats de performance globale sur les trades fermés aujourd'hui."""
    if not trades:
        return Panel("[dim]Aucun trade fermé aujourd'hui[/dim]", title="[bold green]📈 Performance du Jour[/bold green]", border_style="green")

    profits  = [t['profit'] for t in trades]
    wins     = [p for p in profits if p > 0]
    losses   = [p for p in profits if p <= 0]
    wr       = len(wins) / len(profits) * 100 if profits else 0
    net      = sum(profits)
    pf       = abs(sum(wins) / sum(losses)) if losses else float('inf')
    avg_win  = np.mean(wins)  if wins   else 0
    avg_loss = np.mean(losses) if losses else 0
    max_dd   = 0.0
    peak = 0.0
    running = 0.0
    for p in profits:
        running += p
        if running > peak: peak = running
        dd = peak - running
        if dd > max_dd: max_dd = dd

    wr_col  = "green" if wr >= 50 else ("yellow" if wr >= 40 else "red")
    net_col = "green" if net >= 0 else "red"
    pf_col  = "green" if pf >= 1.5 else ("yellow" if pf >= 1.0 else "red")

    t = Table.grid(padding=(0, 2))
    t.add_column(style="bold cyan", width=22)
    t.add_column(width=18)
    t.add_row("Trades fermés",   f"[white]{len(profits)}[/white]")
    t.add_row("Win Rate",        f"[{wr_col}]{wr:.1f}%[/{wr_col}]")
    t.add_row("Profit Factor",   f"[{pf_col}]{pf:.2f}[/{pf_col}]")
    t.add_row("P&L Net",         f"[{net_col}]{net:+,.2f} $[/{net_col}]")
    t.add_row("Gain moy. ✅",    f"[green]+{avg_win:,.2f} $[/green]")
    t.add_row("Perte moy. ❌",   f"[red]{avg_loss:,.2f} $[/red]")
    t.add_row("Ratio G/P",       f"[white]{abs(avg_win/avg_loss):.2f}[/white]" if avg_loss else "[dim]—[/dim]")
    t.add_row("Max Drawdown",    f"[red]{max_dd:,.2f} $[/red]")
    t.add_row("Gagnants",        f"[green]{len(wins)}[/green]")
    t.add_row("Perdants",        f"[red]{len(losses)}[/red]")

    return Panel(t, title="[bold green]📈 Performance du Jour[/bold green]", border_style="green")


def build_session_panel(trades: list[dict]) -> Panel:
    """Analyse par session de trading."""
    sessions = {"Asia": [], "London": [], "New York": [], "Other": []}
    for t in trades:
        sessions[t['session']].append(t['profit'])

    tbl = Table(box=box.SIMPLE_HEAD, header_style="bold magenta")
    tbl.add_column("Session",  style="bold")
    tbl.add_column("Trades",   justify="right")
    tbl.add_column("WR %",     justify="right")
    tbl.add_column("P&L $",    justify="right")
    tbl.add_column("Moy. $/T", justify="right")
    tbl.add_column("Verdict",  justify="center")

    colors = {"Asia": "yellow", "London": "blue", "New York": "green", "Other": "dim"}
    for sess, profits in sessions.items():
        if not profits:
            tbl.add_row(f"[{colors[sess]}]{sess}[/{colors[sess]}]", "0", "—", "—", "—", "[dim]Pas de données[/dim]")
            continue
        wins = [p for p in profits if p > 0]
        wr   = len(wins) / len(profits) * 100
        net  = sum(profits)
        avg  = net / len(profits)
        wr_c = "green" if wr >= 50 else "yellow" if wr >= 40 else "red"
        net_c = "green" if net >= 0 else "red"

        # Verdict
        if wr >= 55 and net > 0: verdict = "⭐ FORTE"
        elif wr >= 45 and net > 0: verdict = "✅ Bonne"
        elif wr >= 40: verdict = "⚠️ Moyenne"
        else: verdict = "❌ Faible"

        tbl.add_row(
            f"[{colors[sess]}]{sess}[/{colors[sess]}]",
            str(len(profits)),
            f"[{wr_c}]{wr:.1f}%[/{wr_c}]",
            f"[{net_c}]{net:+,.0f}[/{net_c}]",
            f"[{net_c}]{avg:+,.1f}[/{net_c}]",
            verdict,
        )

    return Panel(tbl, title="[bold yellow]🌍 Performance par Session[/bold yellow]", border_style="yellow")


def build_symbol_panel(trades: list[dict]) -> Panel:
    """Performance par symbole."""
    sym_data = defaultdict(list)
    for t in trades:
        sym_data[t['symbol']].append(t['profit'])

    tbl = Table(box=box.SIMPLE_HEAD, header_style="bold magenta")
    tbl.add_column("Symbole",  style="cyan", no_wrap=True)
    tbl.add_column("Trades",   justify="right")
    tbl.add_column("WR %",     justify="right")
    tbl.add_column("P&L $",    justify="right")
    tbl.add_column("Best",     justify="right", style="green")
    tbl.add_column("Worst",    justify="right", style="red")
    tbl.add_column("Score")

    rows = []
    for sym, profits in sym_data.items():
        wins = [p for p in profits if p > 0]
        wr   = len(wins) / len(profits) * 100 if profits else 0
        net  = sum(profits)
        rows.append((sym, profits, wins, wr, net))

    rows.sort(key=lambda x: x[4], reverse=True)  # tri par P&L

    for sym, profits, wins, wr, net in rows:
        wr_c  = "green" if wr >= 50 else "yellow" if wr >= 40 else "red"
        net_c = "green" if net >= 0 else "red"
        score = "🔥" * min(3, int(wr / 33)) if net > 0 else "💀"
        tbl.add_row(
            sym,
            str(len(profits)),
            f"[{wr_c}]{wr:.1f}%[/{wr_c}]",
            f"[{net_c}]{net:+,.0f}[/{net_c}]",
            f"+{max(profits):,.0f}" if profits else "—",
            f"{min(profits):,.0f}" if profits else "—",
            score,
        )

    return Panel(tbl, title="[bold magenta]🎯 Performance par Symbole[/bold magenta]", border_style="magenta")


def build_analysis_panel(trades: list[dict], positions) -> Panel:
    """Analyse des faiblesses et recommandations automatiques."""
    lines = []

    # ─ Analyse trades fermés ─
    if trades:
        profits  = [t['profit'] for t in trades]
        wins     = [p for p in profits if p > 0]
        losses   = [p for p in profits if p <= 0]
        wr       = len(wins) / len(profits) * 100 if profits else 0
        avg_win  = np.mean(wins) if wins else 0
        avg_loss = abs(np.mean(losses)) if losses else 0

        # Win rate par session
        best_sess = max(
            {"Asia": [t for t in trades if t['session']=="Asia"],
             "London": [t for t in trades if t['session']=="London"],
             "New York": [t for t in trades if t['session']=="New York"]}.items(),
            key=lambda x: sum(t['profit'] for t in x[1]) if x[1] else float('-inf')
        )

        lines.append("[bold cyan]🔍 Observations :[/bold cyan]")

        if wr < 40:
            lines.append("  [red]⚠ Win rate très faible (<40%) → revoir les seuils de prédiction[/red]")
        elif wr < 50:
            lines.append("  [yellow]⚠ Win rate moyen (40-50%) → dataset plus large recommandé[/yellow]")
        else:
            lines.append("  [green]✔ Win rate satisfaisant[/green]")

        if avg_win > 0 and avg_loss > 0:
            ratio = avg_win / avg_loss
            if ratio < 1.0:
                lines.append(f"  [red]⚠ Ratio G/P = {ratio:.2f} → couper les pertes plus tôt (ajuster SL)[/red]")
            elif ratio < 1.5:
                lines.append(f"  [yellow]⚠ Ratio G/P = {ratio:.2f} → améliorer le TP ou ajouter trailing stop[/yellow]")
            else:
                lines.append(f"  [green]✔ Bon ratio G/P = {ratio:.2f}[/green]")

        if best_sess[1]:
            lines.append(f"  [green]⭐ Meilleure session : [bold]{best_sess[0]}[/bold][/green]")

        # Détection sur-trading
        times = [t['time'] for t in trades]
        if len(times) > 1:
            gaps = [(times[i+1]-times[i]).seconds/60 for i in range(len(times)-1)]
            if np.mean(gaps) < 3:
                lines.append("  [red]⚠ Sur-trading détecté (trades < 3min d'intervalle)[/red]")

    else:
        lines.append("[dim]En attente de données sur les trades fermés...[/dim]")

    # ─ Analyse positions ouvertes ─
    if positions:
        winning = [p for p in positions if p.profit > 0]
        losing  = [p for p in positions if p.profit < 0]
        lines.append(f"\n[bold cyan]📊 Positions actuelles :[/bold cyan]")
        lines.append(f"  Gagnantes: [green]{len(winning)}[/green] | Perdantes: [red]{len(losing)}[/red]")

        deep_losses = [p for p in losing if p.profit < -100]
        if deep_losses:
            syms = ", ".join(set(p.symbol for p in deep_losses))
            lines.append(f"  [red]⚠ Positions en forte perte : {syms}[/red]")

    lines.append(f"\n[bold cyan]💡 Axes d'amélioration :[/bold cyan]")
    lines.append("  • Augmenter TRAIN_SAMPLES dans walk_forward pour plus de robustesse")
    lines.append("  • Activer le trailing stop sur les positions gagnantes > 50% TP")
    lines.append("  • Filtrer les trades en session 'Other' (faible liquidité)")
    lines.append("  • Ajouter un filtre de spread max avant ouverture")

    return Panel("\n".join(lines), title="[bold red]🧠 Analyse & Recommandations[/bold red]", border_style="red")


def build_header() -> Panel:
    now = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    acc = mt5.account_info()
    server = acc.server if acc else "—"
    name   = acc.name   if acc else "—"
    t = Text()
    t.append("  RENAISSANCE AI — SUPERVISION EN TEMPS RÉEL   ", style="bold white on dark_blue")
    t.append(f"  {now}  ", style="dim cyan")
    t.append(f"  Serveur: {server} | Compte: {name}  ", style="dim")
    return Panel(t, border_style="blue", padding=(0, 0))


# ─── Boucle principale ────────────────────────────────────────────────
def render_dashboard() -> Layout:
    trades    = fetch_closed_today()
    positions = mt5.positions_get() or []

    layout = Layout()
    layout.split_column(
        Layout(build_header(),                          name="header",  size=3),
        Layout(name="top",                                              size=10),
        Layout(build_positions_table(),                 name="mid"),
        Layout(name="bottom"),
        Layout(name="analysis",                                         size=20),
    )

    layout["top"].split_row(
        Layout(build_account_panel(),                   name="account"),
        Layout(build_performance_panel(trades),         name="perf"),
    )
    layout["bottom"].split_row(
        Layout(build_session_panel(trades),             name="sessions"),
        Layout(build_symbol_panel(trades),              name="symbols"),
    )
    layout["analysis"].update(build_analysis_panel(trades, positions))

    return layout


console.print("[bold green]🚀 Démarrage de la supervision...[/bold green]")
console.print("[dim]Appuyez sur Ctrl+C pour quitter.[/dim]\n")
time.sleep(1)

try:
    with Live(render_dashboard(), refresh_per_second=1/REFRESH, screen=True) as live:
        while True:
            live.update(render_dashboard())
            time.sleep(REFRESH)
except KeyboardInterrupt:
    mt5.shutdown()
    console.print("\n[bold yellow]Supervision arrêtée.[/bold yellow]")
