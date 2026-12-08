#!/usr/bin/env python3
"""
Robustness check for the SMA crossover (answers critique points 1-3):

  * Parameter grid: is 50/200 special, or does any fast/slow pair do the same?
  * Several markets: SPY, QQQ, IWM, EFA (not just the one we looked at).
  * Long history: SPY from 1993, so the 2000-02 and 2008 bear markets are in.

Same engine and guardrails as sma_crossover_backtest.py: signal at close t,
fill at open t+1, 0.15% cost per side, 70/30 IS/OOS split, cash earns ^IRX.

Usage:  python robustness.py [--no-cash-yield]
"""
from __future__ import annotations

import argparse

import pandas as pd

from sma_crossover_backtest import (Config, buy_and_hold, generate_signals,
                                    load_cash_returns, load_data, metrics,
                                    run_segment)

MARKETS = {"SPY": "1993-01-01", "QQQ": "1999-03-10", "IWM": "2000-05-26",
           "EFA": "2001-08-27"}
FAST = [10, 20, 50, 100]
SLOW = [100, 150, 200, 250]


def evaluate(df: pd.DataFrame, cfg: Config, cash: pd.Series | None) -> dict:
    d = df.copy()
    d["target"] = generate_signals(d, cfg)
    cols = ["Open", "target"]
    if cash is not None:
        d["cash"] = cash
        cols.append("cash")
    usable = d.dropna(subset=["target"])
    split = int(len(usable) * cfg.is_fraction)
    out = {}
    for name, seg in (("IS", usable.iloc[:split]), ("OOS", usable.iloc[split:])):
        s = metrics(run_segment(seg[cols], cfg.cost_per_side))
        b = metrics(buy_and_hold(seg[cols], cfg.cost_per_side))
        out[name] = {"CAGR": s["CAGR"], "dCAGR": s["CAGR"] - b["CAGR"],
                     "Sharpe": s["Sharpe"], "dSharpe": s["Sharpe"] - b["Sharpe"],
                     "MaxDD": s["Max Drawdown"], "BH_MaxDD": b["Max Drawdown"],
                     "Trades": s["Trades"]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cash-yield", action="store_true")
    a = ap.parse_args()

    rows = []
    for ticker, start in MARKETS.items():
        cfg0 = Config(ticker=ticker, start=start)
        df = load_data(cfg0)
        cash = None if a.no_cash_yield else load_cash_returns(df.index)
        for f in FAST:
            for s in SLOW:
                if f >= s:
                    continue
                cfg = Config(ticker=ticker, start=start, fast=f, slow=s)
                r = evaluate(df, cfg, cash)
                rows.append({"ticker": ticker, "fast": f, "slow": s,
                             **{f"{seg}_{k}": v for seg, m in r.items()
                                for k, v in m.items()}})
    res = pd.DataFrame(rows)

    pd.set_option("display.width", 200)
    show = res[["ticker", "fast", "slow", "IS_dCAGR", "IS_dSharpe", "OOS_dCAGR",
                "OOS_dSharpe", "OOS_MaxDD", "OOS_BH_MaxDD", "IS_Trades",
                "OOS_Trades"]].copy()
    for c in ["IS_dCAGR", "OOS_dCAGR", "OOS_MaxDD", "OOS_BH_MaxDD"]:
        show[c] = show[c].map("{:+.2%}".format)
    for c in ["IS_dSharpe", "OOS_dSharpe"]:
        show[c] = show[c].map("{:+.2f}".format)
    print("\nd* = strategy minus buy & hold on the same segment\n")
    print(show.to_string(index=False))

    print("\n=== Summary per market (share of the grid that beats buy & hold) ===")
    summ = res.groupby("ticker").agg(
        pairs=("fast", "size"),
        IS_beats_sharpe=("IS_dSharpe", lambda x: (x > 0).mean()),
        OOS_beats_sharpe=("OOS_dSharpe", lambda x: (x > 0).mean()),
        OOS_beats_cagr=("OOS_dCAGR", lambda x: (x > 0).mean()),
    )
    summ["OOS_shallower_dd"] = (res.assign(b=res["OOS_MaxDD"] > res["OOS_BH_MaxDD"])
                                .groupby("ticker")["b"].mean())
    # Does the best in-sample pair stay good out of sample? (selection test)
    best = res.loc[res.groupby("ticker")["IS_dSharpe"].idxmax(),
                   ["ticker", "fast", "slow", "IS_dSharpe", "OOS_dSharpe"]]
    for c in summ.columns[1:]:
        summ[c] = summ[c].map("{:.0%}".format)
    print(summ.to_string())
    print("\n=== Pair picked by best IS Sharpe edge -> its OOS edge ===")
    print(best.to_string(index=False, float_format="{:+.2f}".format))


if __name__ == "__main__":
    main()
