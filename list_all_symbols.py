import MetaTrader5 as mt5
mt5.initialize()
symbols = mt5.symbols_get()
for s in symbols:
    if s.trade_mode == mt5.SYMBOL_TRADE_MODE_FULL:
        print(f"Actif disponible: {s.name}")
mt5.shutdown()