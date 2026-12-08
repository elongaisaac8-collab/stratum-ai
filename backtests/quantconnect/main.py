# QuantConnect (LEAN) version of sma_crossover_backtest.py
# Paste into a QuantConnect Python project (main.py) or run with the LEAN CLI.
#
# Same rules and guardrails:
#   * SMA(50) > SMA(200) on the CLOSED daily bar -> long 100%, else flat.
#   * Orders are MarketOnOpen: decided after bar t closes, filled at the open of t+1.
#   * 0.10% commission per side (custom fee model) + 0.05% slippage per side.
#   * IS / OOS: run the project twice with the parameters below
#       IS : start=2015-10-16  end=2023-08-02
#       OOS: start=2023-08-03  end=<today>
#     (indicators are warmed up from data BEFORE `start`, so OOS needs no IS bars)
#   * Benchmark: SPY buy-and-hold (QC's built-in benchmark curve).
#
# QC reports Net Profit, CAGR, Sharpe, Drawdown, Win Rate, Profit-Loss Ratio and
# Total Orders; profit factor and trade count are also logged in on_end_of_algorithm.
from AlgorithmImports import *


class PercentFeeModel(FeeModel):
    """Commission = rate x traded notional, on every fill."""

    def __init__(self, rate: float):
        super().__init__()
        self.rate = rate

    def get_order_fee(self, parameters: OrderFeeParameters) -> OrderFee:
        notional = parameters.security.price * abs(parameters.order.absolute_quantity)
        return OrderFee(CashAmount(notional * self.rate, "USD"))


class SmaCrossoverGuarded(QCAlgorithm):

    def initialize(self) -> None:
        start = self.get_parameter("start", "2015-10-16")
        end = self.get_parameter("end", "2023-08-02")
        self.fast_n = int(self.get_parameter("fast", "50"))
        self.slow_n = int(self.get_parameter("slow", "200"))
        commission = float(self.get_parameter("commission", "0.001"))
        slippage = float(self.get_parameter("slippage", "0.0005"))

        y, m, d = map(int, start.split("-"))
        self.set_start_date(y, m, d)
        y, m, d = map(int, end.split("-"))
        self.set_end_date(y, m, d)
        self.set_cash(100_000)

        sec = self.add_equity("SPY", Resolution.DAILY,
                              data_normalization_mode=DataNormalizationMode.ADJUSTED)
        sec.set_fee_model(PercentFeeModel(commission))
        sec.set_slippage_model(ConstantSlippageModel(slippage))
        self.symbol = sec.symbol
        self.set_benchmark(self.symbol)

        self.fast = self.sma(self.symbol, self.fast_n, Resolution.DAILY)
        self.slow = self.sma(self.symbol, self.slow_n, Resolution.DAILY)
        # Warm up on data before `start`, so trading can begin on day one.
        self.set_warm_up(self.slow_n + 5, Resolution.DAILY)

        self.entry_value = None
        self.trade_pnls: list[float] = []

    def on_data(self, data: Slice) -> None:
        # Daily bars arrive after the close: anything we order here is for tomorrow.
        if self.is_warming_up or not self.slow.is_ready:
            return
        if not data.bars.contains_key(self.symbol):
            return
        if self.transactions.get_open_orders(self.symbol):
            return  # an order from yesterday has not filled yet

        want_long = self.fast.current.value > self.slow.current.value
        held = self.portfolio[self.symbol].quantity

        if want_long and held == 0:
            # Size on the close we know; keep a buffer for the next-day gap and costs.
            qty = int(self.portfolio.total_portfolio_value * 0.98
                      / data.bars[self.symbol].close)
            if qty > 0:
                self.market_on_open_order(self.symbol, qty, tag="entry")
        elif not want_long and held > 0:
            self.market_on_open_order(self.symbol, -held, tag="exit")

    def on_order_event(self, event: OrderEvent) -> None:
        if event.status != OrderStatus.FILLED:
            return
        if event.fill_quantity > 0:
            self.entry_value = self.portfolio.total_portfolio_value
        elif self.entry_value is not None:
            self.trade_pnls.append(self.portfolio.total_portfolio_value - self.entry_value)
            self.entry_value = None

    def on_end_of_algorithm(self) -> None:
        # Mark any open trade at the end of the segment.
        if self.entry_value is not None:
            self.trade_pnls.append(self.portfolio.total_portfolio_value - self.entry_value)
        wins = [p for p in self.trade_pnls if p > 0]
        losses = [p for p in self.trade_pnls if p <= 0]
        pf = sum(wins) / abs(sum(losses)) if losses and sum(losses) != 0 else float("inf")
        n = len(self.trade_pnls)
        self.log(f"Trades={n} WinRate={len(wins) / n if n else 0:.1%} ProfitFactor={pf:.2f}")
        self.set_runtime_statistic("Trade Count", str(n))
        self.set_runtime_statistic("Profit Factor", f"{pf:.2f}")
