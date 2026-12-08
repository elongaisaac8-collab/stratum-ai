#!/usr/bin/env python3
"""
Self-contained, bias-aware daily backtest (pandas + yfinance).

DEFAULT STRATEGY (edit `generate_signals` to plug in your own rules):
    Market    : SPY, daily bars, 2015-01-01 -> today
    Entry     : SMA(50) of close crosses ABOVE SMA(200) on closed bar t  -> go long 100%
    Exit      : SMA(50) of close crosses BELOW SMA(200) on closed bar t  -> go flat
    Long-only, no leverage, no shorting.

GUARDRAILS
    1. No lookahead: signal is computed on the CLOSE of bar t; the order is filled
       at the OPEN of bar t+1 (explicit .shift(1)). P&L is accounted open-to-open,
       so the position entered at open[t+1] earns open[t+2]/open[t+1]-1, and so on.
    2. Friction: commission + slippage charged on every side (entry AND exit),
       proportional to the notional traded (|delta position|).
    3. Split: first 70% of usable bars = in-sample, last 30% = out-of-sample.
       Indicators use only past data, so warm-up from IS legitimately feeds OOS;
       each segment is traded independently (starts flat, force-closed at end).
    4. Metrics: Total Return, CAGR, Sharpe (ann., rf=0), Max DD, Profit Factor,
       Win Rate, Trade Count, plus Buy-and-Hold on the identical segment/fills.

Usage:
    pip install pandas numpy yfinance
    python sma_crossover_backtest.py                       # defaults
    python sma_crossover_backtest.py --ticker QQQ --start 2010-01-01 --fast 20 --slow 100
    python sma_crossover_backtest.py --csv my_ohlc.csv     # offline: Date,Open,High,Low,Close
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    ticker: str = "SPY"
    start: str = "2015-01-01"
    end: str | None = None
    fast: int = 50
    slow: int = 200
    commission: float = 0.0010   # 0.10% per side
    slippage: float = 0.0005     # 0.05% per side (on top of commission)
    is_fraction: float = 0.70
    cash_yield: bool = False     # earn 13-week T-bill rate (^IRX) while flat

    @property
    def cost_per_side(self) -> float:
        return self.commission + self.slippage


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_data(cfg: Config, csv_path: str | None = None) -> pd.DataFrame:
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=[0], index_col=0)
    else:
        import yfinance as yf

        # auto_adjust=True -> Open/High/Low/Close all split+dividend adjusted
        # consistently, so open-to-open returns include dividends.
        df = yf.download(cfg.ticker, start=cfg.start, end=cfg.end,
                         auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):  # yfinance >= 0.2.48 layout
            df.columns = df.columns.get_level_values(0)
    if df is None or df.empty:
        sys.exit(f"No data returned for {cfg.ticker}. Check network / ticker.")
    df = df[["Open", "High", "Low", "Close"]].astype(float).dropna()
    df = df[~df.index.duplicated(keep="first")].sort_index()
    if (df["Open"] <= 0).any():
        sys.exit("Non-positive prices in data; refusing to continue.")
    return df


def load_cash_returns(index: pd.DatetimeIndex) -> pd.Series:
    """
    Per-interval T-bill return for the open[t] -> open[t+1] interval, using the
    ^IRX yield known at close[t-1] (shifted, so no lookahead).
    """
    import yfinance as yf

    irx = yf.download("^IRX", start=index[0] - pd.Timedelta(days=10),
                      auto_adjust=False, progress=False)["Close"]
    if isinstance(irx, pd.DataFrame):
        irx = irx.iloc[:, 0]
    rate = (irx / 100.0).reindex(index, method="ffill").shift(1).fillna(0.0)
    days = pd.Series(index, index=index).diff().shift(-1).dt.days.fillna(0)
    return ((1.0 + rate) ** (days / 365.0) - 1.0).rename("cash")


# --------------------------------------------------------------------------- #
# Strategy: returns desired exposure (0..1) decided at the CLOSE of each bar.
# --------------------------------------------------------------------------- #
def generate_signals(df: pd.DataFrame, cfg: Config) -> pd.Series:
    """Target exposure known at close of bar t. NaN during indicator warm-up."""
    fast = df["Close"].rolling(cfg.fast, min_periods=cfg.fast).mean()
    slow = df["Close"].rolling(cfg.slow, min_periods=cfg.slow).mean()
    target = (fast > slow).astype(float)
    target[slow.isna()] = np.nan
    return target.rename("target")


# --------------------------------------------------------------------------- #
# Backtest engine (one segment)
# --------------------------------------------------------------------------- #
def run_segment(seg: pd.DataFrame, cost: float) -> dict:
    """
    seg columns: Open, target (decided at close t), optional cash (T-bill
    return of the interval, earned on the un-invested fraction).
    Position held over the open[t] -> open[t+1] interval = target[t-1]  (shift(1)).
    """
    seg = seg.copy()
    # Fill at NEXT bar's open: this is the anti-lookahead shift.
    pos = seg["target"].shift(1).fillna(0.0)
    pos.iloc[-1] = 0.0            # force flat at the final open of the segment
    # Open-to-open return of the interval that starts at open[t].
    fwd_ret = seg["Open"].shift(-1) / seg["Open"] - 1.0
    fwd_ret.iloc[-1] = 0.0        # no interval after the last open

    turnover = pos.diff().abs()
    turnover.iloc[0] = abs(pos.iloc[0])
    cost_ret = turnover * cost    # charged at the open where the fill happens

    net = pos * fwd_ret - cost_ret
    if "cash" in seg:
        net = net + (1.0 - pos) * seg["cash"].fillna(0.0)
    equity = (1.0 + net).cumprod()

    # ---- trade list (entry/exit at opens) ---------------------------------- #
    trades = []
    in_trade, t_eq = False, 1.0
    for i in range(len(seg)):
        if not in_trade and pos.iloc[i] > 0:
            in_trade, t_eq, entry_i = True, 1.0, i
        if in_trade:
            t_eq *= (1.0 + net.iloc[i])
            # trade ends when the NEXT bar is flat (exit cost booked at that bar)
            if i + 1 < len(seg) and pos.iloc[i + 1] == 0:
                t_eq *= (1.0 - cost_ret.iloc[i + 1])
                trades.append({"entry": seg.index[entry_i], "exit": seg.index[i + 1],
                               "return": t_eq - 1.0})
                in_trade = False
    return {"net": net, "equity": equity, "trades": pd.DataFrame(trades),
            "exposure": float(pos.mean())}


def buy_and_hold(seg: pd.DataFrame, cost: float) -> dict:
    bh = seg.copy()
    bh["target"] = 1.0
    return run_segment(bh, cost)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def metrics(res: dict) -> dict:
    net, eq, tr = res["net"], res["equity"], res["trades"]
    total = eq.iloc[-1] - 1.0
    years = (eq.index[-1] - eq.index[0]).days / 365.25
    cagr = (eq.iloc[-1]) ** (1 / years) - 1 if years > 0 and eq.iloc[-1] > 0 else np.nan
    sd = net.std(ddof=1)
    sharpe = net.mean() / sd * np.sqrt(TRADING_DAYS) if sd > 0 else np.nan
    dd = eq / eq.cummax() - 1.0
    n = len(tr)
    if n:
        wins, losses = tr.loc[tr["return"] > 0, "return"], tr.loc[tr["return"] <= 0, "return"]
        pf = wins.sum() / abs(losses.sum()) if losses.sum() != 0 else np.inf
        wr = len(wins) / n
    else:
        pf, wr = np.nan, np.nan
    return {"Total Return": total, "CAGR": cagr, "Sharpe": sharpe,
            "Max Drawdown": dd.min(), "Profit Factor": pf, "Win Rate": wr,
            "Trades": n, "Exposure": res["exposure"]}


def fmt(m: dict) -> dict:
    pct = lambda x: "n/a" if pd.isna(x) else f"{x:+.2%}"
    num = lambda x: "n/a" if pd.isna(x) else ("inf" if np.isinf(x) else f"{x:.2f}")
    return {"Total Return": pct(m["Total Return"]), "CAGR": pct(m["CAGR"]),
            "Sharpe (ann.)": num(m["Sharpe"]), "Max Drawdown": pct(m["Max Drawdown"]),
            "Profit Factor": num(m["Profit Factor"]),
            "Win Rate": "n/a" if pd.isna(m["Win Rate"]) else f"{m['Win Rate']:.1%}",
            "Trade Count": str(m["Trades"]), "Time in Market": f"{m['Exposure']:.1%}"}


# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticker", default=Config.ticker)
    ap.add_argument("--start", default=Config.start)
    ap.add_argument("--end", default=None)
    ap.add_argument("--fast", type=int, default=Config.fast)
    ap.add_argument("--slow", type=int, default=Config.slow)
    ap.add_argument("--commission", type=float, default=Config.commission)
    ap.add_argument("--slippage", type=float, default=Config.slippage)
    ap.add_argument("--cash-yield", action="store_true",
                    help="earn ^IRX T-bill yield while flat (yfinance only)")
    ap.add_argument("--csv", default=None, help="offline OHLC csv instead of yfinance")
    ap.add_argument("--trades-out", default=None, help="write trade list csv here")
    a = ap.parse_args()
    cfg = Config(a.ticker, a.start, a.end, a.fast, a.slow, a.commission,
                 a.slippage, cash_yield=a.cash_yield)

    df = load_data(cfg, a.csv)
    df["target"] = generate_signals(df, cfg)
    cols = ["Open", "target"]
    if cfg.cash_yield:
        df["cash"] = load_cash_returns(df.index)
        cols.append("cash")
    usable = df.dropna(subset=["target"])
    split = int(len(usable) * cfg.is_fraction)
    segments = {"IN-SAMPLE": usable.iloc[:split], "OUT-OF-SAMPLE": usable.iloc[split:]}

    print(f"\n{cfg.ticker} | SMA({cfg.fast})/SMA({cfg.slow}) long/flat | "
          f"cost/side = {cfg.commission:.2%} comm + {cfg.slippage:.2%} slip "
          f"= {cfg.cost_per_side:.2%} | cash yield: {'^IRX' if cfg.cash_yield else 'none'}")
    print(f"Data: {df.index[0].date()} -> {df.index[-1].date()} ({len(df)} bars); "
          f"usable after warm-up: {len(usable)} bars\n")

    all_trades = []
    for name, seg in segments.items():
        strat = run_segment(seg[cols], cfg.cost_per_side)
        bench = buy_and_hold(seg[cols], cfg.cost_per_side)
        ms, mb = metrics(strat), metrics(bench)
        mb["Trades"] = 1
        table = pd.DataFrame({"Strategy": fmt(ms), "Buy & Hold": fmt(mb)})
        print(f"=== {name}: {seg.index[0].date()} -> {seg.index[-1].date()} "
              f"({len(seg)} bars) ===")
        print(table.to_string())
        print(f"Excess CAGR vs B&H: {ms['CAGR'] - mb['CAGR']:+.2%}   "
              f"Sharpe diff: {ms['Sharpe'] - mb['Sharpe']:+.2f}\n")
        if not strat["trades"].empty:
            all_trades.append(strat["trades"].assign(segment=name))

    if all_trades:
        trades = pd.concat(all_trades, ignore_index=True)
        print("Trade log:")
        print(trades.assign(**{"return": trades["return"].map("{:+.2%}".format)})
              .to_string(index=False))
        if a.trades_out:
            trades.to_csv(a.trades_out, index=False)


if __name__ == "__main__":
    main()
