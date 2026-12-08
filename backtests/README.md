# Backtests — croisement de moyennes mobiles (SMA 50/200)

Stratégie testée : **long 100 % quand SMA(50) > SMA(200) sur la clôture, sinon cash.**
Données journalières Yahoo Finance (yfinance), prix ajustés (dividendes inclus).

## Fichiers

| Fichier | Rôle |
|---|---|
| `sma_crossover_backtest.py` | Backtest principal : un marché, un jeu de paramètres, résultats in-sample / out-of-sample + journal des trades |
| `robustness.py` | Test de robustesse : 15 couples de paramètres × 4 marchés (SPY depuis 1993, QQQ, IWM, EFA) |
| `quantconnect/main.py` | Même stratégie en `QCAlgorithm` pour QuantConnect / LEAN (non exécuté ici) |

## Garde-fous appliqués

1. **Pas de biais d'anticipation** : signal sur la clôture du jour t, exécution à l'ouverture de t+1 (`shift(1)`), rendements mesurés d'ouverture à ouverture.
2. **Frictions** : 0,10 % de commission + 0,05 % de slippage à chaque achat et à chaque vente.
3. **Découpage** : 70 % premiers jours = in-sample, 30 % derniers = out-of-sample, chaque partie tradée séparément.
4. **Mesures** : rendement total, CAGR, Sharpe annualisé (taux sans risque = 0), perte maximale, profit factor, taux de réussite, nombre de trades, comparaison au buy & hold sur les mêmes jours et aux mêmes prix.
5. **Option `--cash-yield`** : le cash rapporte le taux des bons du Trésor à 13 semaines (^IRX), avec un jour de décalage.

## Utilisation

```bash
pip install pandas numpy yfinance
python sma_crossover_backtest.py                         # SPY 2015 → aujourd'hui, 50/200
python sma_crossover_backtest.py --cash-yield            # avec rémunération du cash
python sma_crossover_backtest.py --ticker QQQ --fast 20 --slow 100 --start 2010-01-01
python sma_crossover_backtest.py --csv mes_donnees.csv   # hors ligne : Date,Open,High,Low,Close
python robustness.py                                     # grille paramètres × marchés (~1 min)
```

Pour tester vos propres règles, modifiez `generate_signals()` : elle doit renvoyer
l'exposition voulue (0 à 1) connue à la clôture de chaque jour.

QuantConnect : copiez `quantconnect/main.py` dans un projet Python, puis lancez-le deux
fois avec les paramètres `start` / `end` (in-sample puis out-of-sample, dates en tête du fichier).

## Résultats (exécution du 8 décembre 2026)

**SPY 50/200, 2015 → 2026, frais inclus, cash rémunéré :**

| | Stratégie IS | Buy & hold IS | Stratégie OOS | Buy & hold OOS |
|---|---|---|---|---|
| CAGR | 7,8 % | 12,9 % | 11,2 % | 16,4 % |
| Sharpe | 0,61 | 0,78 | 0,78 | 1,06 |
| Perte maximale | −32,1 % | −32,1 % | −19,8 % | −19,8 % |
| Trades | 5 | 1 | 2 | 1 |

**Robustesse (60 combinaisons paramètres × marchés, historiques longs avec 2000-02 et 2008) :**

- En in-sample, la plupart des combinaisons battent le buy & hold en Sharpe (SPY 93 %, QQQ 100 %, EFA 93 %), grâce aux krachs de 2000 et 2008.
- En out-of-sample, **aucune des 60 ne bat le buy & hold en rendement (0 %)**, et seulement 0 à 53 % selon le marché le battent en Sharpe.
- Le couple qui était le meilleur en in-sample a un avantage de Sharpe **négatif** en out-of-sample sur les 4 marchés.
- La stratégie réduit souvent la perte maximale (53 à 100 % des combinaisons selon le marché), mais au prix de 1 à 10 points de rendement annuel en moins.

Conclusion : il n'y a pas d'avantage robuste. Au mieux, c'est une assurance contre les
marchés baissiers lents, qui coûte cher en rendement.
