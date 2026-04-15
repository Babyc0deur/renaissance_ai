Voici le guide ultime pour déployer votre écosystème de trading Auto-Optimisé (M1, M5, M15) intégrant LSTM, CNN et Apprentissage par Renforcement.

Étape 1 : Structure du projet (Windows)
Créez un dossier C:\AI_HedgeFund\ avec l'arborescence suivante :
/data/ (contiendra les exports .csv de MT5)
/models/ (contiendra les cerveaux LSTM/CNN entraînés)
ai_trading_server.py (Le serveur Flask)
ai_hyper_optimizer.py (L'optimiseur génétique de paramètres)
ai_master_brain.py (L'IA hybride LSTM + CNN + RL)
config_ia.json (Les paramètres actuels)
