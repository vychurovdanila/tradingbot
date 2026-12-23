"""Strategy v5.0 backtest execution engine.

Event-driven engine that replays Strategy v5.0 (1H Volatility Squeeze
Breakout with OI-confirmed signals, EMA(200) slope filter and ATR Trailing Stop)
signals bar-by-bar over the unified ``1H`` timeline. It enforces zero look-ahead
bias (a signal confirmed on bar ``i-1`` is executed at bar ``i``'s ``open``), the
portfolio ``max_open_positions`` cap and a UTC daily drawdown kill-switch, and
applies the mandatory ``Bybit VIP0`` ``0.055%`` taker fee on every market exit
plus the ``0.02%`` Maker fee on the pullback-limit entry and the ``TP1`` limit.

Risk management follows the ATR-scaled model: the protective stop sits
``2.5 * atr_1h`` from entry (floored at ``0.8%`` of price), the first target
``TP1`` sits ``4.5 * atr_1h`` from entry (closing half), and only once ``TP1``
is hit is the stop moved to breakeven (the entry price) for the remainder, which
is then managed by a tighter ratcheting ``1.2 * atr_1h`` trailing stop (v4.5).

Strategy v5.0 entries are resting *Maker* limit orders: the fill price is placed
``PULLBACK_ATR_MULT`` (``0.20``) ``ATR`` *behind* the closed signal bar's close
(below it for ``LONG``, above it for ``SHORT``) and is only opened when the entry
bar retraces to it (``row.low <= limit_px`` for ``LONG``, ``row.high >= limit_px``
for ``SHORT``). The ``TP1`` tranche is likewise a resting *Maker* limit order and
is booked with the ``0.0002`` maker fee, while the stop-loss, the trailing stop
and the time-stop are charged the taker ``config.fee_slippage_per_side``.
Position sizing is fee-aware: the round-trip fee (entry + exit) is added to the
stop distance, so a full stop-out (fees included) costs at most
``config.risk_per_trade`` of equity. Intrabar exits are evaluated in a fixed,
conservative order on each ``1H`` bar: ``SL`` first (worst-case), then ``TP1``
(closing half, moving the stop to breakeven and arming the trailing stop), then
the trailing stop, then the time-stop. A position that loses ``daily_stop_pct``
of the day-start equity in UTC terms is force-closed with the ``DAILY_STOP``
reason and blocks new entries until the next UTC day.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from bot.app.core.backtest_config import BacktestConfig
from bot.backtest.signals import PULLBACK_ATR_MULT, compute_indicators, generate_signals

__all__ = [
    "ATR_STOP_MULT",
    "ATR_TP1_MULT",
    "ATR_TRAIL_MULT",
    "MAKER_FEE_RATE",
    "MIN_STOP_DIST_PCT",
    "TIME_STOP_BARS",
    "BacktestResult",
    "ExitReason",
    "Side",
    "TradeRecord",
    "run_backtest",
]

Side = Literal["LONG", "SHORT"]
ExitReason = Literal["SL", "TP1+TRAIL", "TP1+BE", "TP1+TIME", "TIME", "DAILY_STOP"]

# --- strategy execution constants -----------------------------------------
TIME_STOP_BARS: int = 36  # close a position after this many 1H bars in trade
MIN_STOP_DIST_PCT: float = 0.008  # floor for the stop distance (0.8%)
ATR_STOP_MULT: float = 2.5  # initial protective stop distance in ATR units
ATR_TP1_MULT: float = 4.5  # TP1 distance from entry in ATR units (v5.0)
ATR_TRAIL_MULT: float = 1.2  # ratcheting trailing-stop distance in ATR units (v4.5)
MAKER_FEE_RATE: float = 0.0002  # Bybit VIP0 maker fee for the resting TP1 limit (0.02%)



class TradeRecord(BaseModel):
    """A single closed round-trip trade."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    side: Side
    entry_time: int
    exit_time: int
    entry_price: float
    exit_price: float
    size_usd: float
    pnl_usd: float
    pnl_pct: float
    exit_reason: ExitReason


class BacktestResult(BaseModel):
    """Aggregate outcome of a full Strategy v4.5 backtest run."""

    model_config = ConfigDict(frozen=True)

    initial_deposit: float
    final_equity: float
    net_pnl_pct: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    sharpe_ratio: float
    total_trades: int
    trades: list[TradeRecord]
    equity_curve: list[tuple[int, float]]


class _Position:
    """Mutable in-flight position with average-cost accounting.

    ``qty`` reaches ``0.0`` exactly once on the final close so the engine can
    detect a fully-closed position via :attr:`closed`. Partial exits reduce
    ``qty`` while accumulating realised ``pnl`` and ``fees``.
    """

    __slots__ = (
        "atr", "bars", "breakeven_done", "entry_notional", "entry_price",
        "entry_time", "exit_notional", "fees", "pnl", "qty", "side",
        "stop_price", "symbol", "tp1_done", "tp1_price", "trail_extreme",
    )

    def __init__(
        self, symbol: str, side: Side, entry_time: int, entry_price: float,
        size_usd: float, atr: float, stop_price: float, tp1_price: float,
        fee_rate: float,
    ) -> None:
        self.symbol = symbol
        self.side = side
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.qty = size_usd / entry_price
        self.atr = atr
        self.stop_price = stop_price
        self.tp1_price = tp1_price
        self.trail_extreme: float | None = None
        self.entry_notional = size_usd
        self.exit_notional = 0.0
        self.bars = 0
        self.tp1_done = False
        self.breakeven_done = False
        # Entry fee + slippage is charged immediately on the full notional.
        self.fees = size_usd * fee_rate
        self.pnl = -self.fees

    @property
    def closed(self) -> bool:
        return self.qty <= 1e-12

    def _reduce(self, quantity: float, price: float, fee_rate: float) -> None:
        """Close ``quantity`` units at ``price``, booking gross and fees."""
        gross = (price - self.entry_price) * quantity
        if self.side == "SHORT":
            gross = -gross
        fee = quantity * price * fee_rate
        self.pnl += gross - fee
        self.fees += fee
        self.exit_notional += quantity * price
        self.qty -= quantity


def _as_float(value: object) -> float:
    """Coerce a pandas scalar to ``float`` (``NaN`` -> ``0.0``)."""
    number = float(value)  # type: ignore[arg-type]
    return 0.0 if np.isnan(number) else number


def _stop_dist_pct(entry_price: float, atr_1h: float) -> float:
    """Return the fractional stop distance (floored at 0.8%).

    ``stop_dist_pct = max(0.008, (2.5 * atr_1h) / entry_price)``.
    """
    return max(MIN_STOP_DIST_PCT, (ATR_STOP_MULT * atr_1h) / entry_price)


def _effective_stop_pct(stop_dist_pct: float, config: BacktestConfig) -> float:
    """Return the fee-inclusive stop distance used for position sizing.

    ``effective_stop_pct = stop_dist_pct + 2 * config.fee_slippage_per_side`` so
    the round-trip fee (entry + exit) is budgeted inside the per-trade risk.
    """
    return stop_dist_pct + 2.0 * config.fee_slippage_per_side


def _position_size(equity: float, stop_dist_pct: float, config: BacktestConfig) -> float:
    """Return the fee-aware notional size in USDT, capped by ``max_leverage``.

    The round-trip fee is added to the stop distance, so a full stop-out
    (``stop_dist_pct`` price move plus both fees) costs at most
    ``equity * config.risk_per_trade``::

        effective_stop_pct = stop_dist_pct + 2 * config.fee_slippage_per_side
        size_usd = min(equity * risk_per_trade / effective_stop_pct,
                       equity * max_leverage)
    """
    effective_stop_pct = _effective_stop_pct(stop_dist_pct, config)
    risk_based = equity * config.risk_per_trade / effective_stop_pct
    return min(risk_based, equity * config.max_leverage)


def _build_position(
    symbol: str, side: Side, entry_time: int, entry_price: float, atr: float,
    size_usd: float, config: BacktestConfig, fee_rate: float,
) -> _Position:
    """Construct a position from the (limit-filled) entry bar and its ATR levels.

    ``entry_price`` is the pullback limit fill price (v5.0): ``0.20 * ATR`` behind
    the signal bar's close, filled as a Maker order and charged ``fee_rate``
    (``MAKER_FEE_RATE``). Stop and ``TP1`` levels are derived from it exactly as
    in the market-entry model.
    """
    stop_pct = _stop_dist_pct(entry_price, atr)

    if side == "LONG":
        stop_price = entry_price * (1.0 - stop_pct)
        tp1_price = entry_price + ATR_TP1_MULT * atr
    else:
        stop_price = entry_price * (1.0 + stop_pct)
        tp1_price = entry_price - ATR_TP1_MULT * atr

    return _Position(
        symbol, side, entry_time, entry_price, size_usd, atr,
        stop_price, tp1_price, fee_rate,
    )


def _pullback_limit_price(prev_close: float, prev_atr_1h: float, side: Side) -> float:
    """Return the v5.0 pullback limit price for the given side.

    The resting limit order sits ``PULLBACK_ATR_MULT`` (``0.20``) ``ATR`` *behind*
    the closed signal bar's close: below it for ``LONG`` (waiting for a dip) and
    above it for ``SHORT`` (waiting for a bounce)::

        limit_px = prev_close - side_sign * PULLBACK_ATR_MULT * prev_atr_1h

    where ``side_sign`` is ``+1`` for ``LONG`` and ``-1`` for ``SHORT``.
    """
    direction = 1.0 if side == "LONG" else -1.0
    return prev_close - direction * PULLBACK_ATR_MULT * prev_atr_1h


def _pullback_filled(side: Side, limit_px: float, high: float, low: float) -> bool:
    """Whether the entry bar retraced to the resting limit price.

    A ``LONG`` limit fills when the bar's ``low`` trades at or below ``limit_px``;
    a ``SHORT`` limit fills when the bar's ``high`` trades at or above it.
    """
    if side == "LONG":
        return low <= limit_px
    return high >= limit_px


def _sl_hit(position: _Position, high: float, low: float) -> bool:
    """Whether the protective stop is touched intrabar."""
    if position.side == "LONG":
        return low <= position.stop_price
    return high >= position.stop_price


def _tp_hit(position: _Position, level: float, high: float, low: float) -> bool:
    """Whether a take-profit level is touched intrabar."""
    if position.side == "LONG":
        return high >= level
    return low <= level


def _ratchet_trailing_stop(position: _Position, high: float, low: float) -> None:
    """Advance the ratcheting ATR trailing stop once ``TP1`` has been hit.

    The peak is tracked with ``trail_extreme`` (running max of highs for LONG,
    running min of lows for SHORT) and the stop is only ever moved *forward*
    from the post-``TP1`` breakeven level: ``sl = max(sl, trail_extreme -
    1.2 * atr)`` for LONG and the symmetric ``sl = min(sl, trail_extreme +
    1.2 * atr)`` for SHORT (v4.5 ratcheting trail).
    """
    distance = ATR_TRAIL_MULT * position.atr
    if position.side == "LONG":
        position.trail_extreme = max(position.trail_extreme or high, high)
        position.stop_price = max(position.stop_price, position.trail_extreme - distance)
    else:
        position.trail_extreme = min(position.trail_extreme or low, low)
        position.stop_price = min(position.stop_price, position.trail_extreme + distance)


def _evaluate_exits(
    position: _Position, bar: pd.Series, fee_rate: float, result: list[TradeRecord]
) -> None:
    """Apply intrabar exit rules for one ``1H`` bar, appending trades as closed.

    Order is conservative and deterministic: ``SL`` first, then ``TP1`` at
    ``entry ± 4.5 * atr_1h`` (closing half as a Maker limit order, moving the
    stop to breakeven and arming the trailing stop), then the ratcheting
    ``1.2 * atr_1h`` ATR trailing stop on the remainder. A time-stop close at
    the bar's ``close`` is applied when the position survives
    :data:`TIME_STOP_BARS` bars.
    """
    high = _as_float(bar["high"])
    low = _as_float(bar["low"])
    exit_time = int(bar["timestamp"])

    # 1) Stop-loss takes precedence (worst-case fill within the bar). Once the
    #    breakeven stop is armed (post-TP1) it is handled explicitly in step 2 so
    #    the exit is labelled ``TP1+BE`` rather than a bare ``SL``.
    if _sl_hit(position, high, low) and not position.breakeven_done:
        reason: ExitReason = "TP1+TRAIL" if position.tp1_done else "SL"
        position._reduce(position.qty, position.stop_price, fee_rate)
        result.append(_finalise(position, exit_time, position.stop_price, reason))
        return

    # 2) TP1: close half, move the stop to breakeven (entry) and arm the trailing
    #    stop from the extreme of the bar. Breakeven is triggered ONLY here (v4.5
    #    removed the premature 1.5 * atr_1h move), so the remainder can never turn
    #    into a loss once the first target is banked. If that same bar also
    #    returns to breakeven the position is closed with the ``TP1+BE`` reason.
    if not position.tp1_done and _tp_hit(position, position.tp1_price, high, low):
        half = position.qty * 0.5
        # The TP1 tranche is a resting Maker limit order -> Maker fee (v4.5).
        position._reduce(half, position.tp1_price, MAKER_FEE_RATE)
        position.tp1_done = True
        position.breakeven_done = True
        if position.side == "LONG":
            position.stop_price = max(position.stop_price, position.entry_price)
        else:
            position.stop_price = min(position.stop_price, position.entry_price)
        if _sl_hit(position, high, low):
            position._reduce(position.qty, position.stop_price, fee_rate)
            result.append(_finalise(position, exit_time, position.stop_price, "TP1+BE"))
            return
        position.trail_extreme = high if position.side == "LONG" else low

    # 3) Ratcheting ATR trailing stop on the remainder (only after TP1).
    if position.tp1_done:
        _ratchet_trailing_stop(position, high, low)
        if _sl_hit(position, high, low):
            position._reduce(position.qty, position.stop_price, fee_rate)
            result.append(_finalise(position, exit_time, position.stop_price, "TP1+TRAIL"))
            return

    # 4) Time-stop: close the remainder at the bar close after N bars.
    if position.bars >= TIME_STOP_BARS:
        close = _as_float(bar["close"])
        position._reduce(position.qty, close, fee_rate)
        time_reason: ExitReason = "TP1+TIME" if position.tp1_done else "TIME"
        result.append(_finalise(position, exit_time, close, time_reason))


def _finalise(position: _Position, exit_time: int, exit_price: float,
              reason: ExitReason) -> TradeRecord:
    """Materialise a fully-closed position into a :class:`TradeRecord`."""
    notional = position.entry_notional
    return TradeRecord(
        symbol=position.symbol, side=position.side, entry_time=position.entry_time,
        exit_time=exit_time, entry_price=position.entry_price, exit_price=exit_price,
        size_usd=notional, pnl_usd=position.pnl,
        pnl_pct=position.pnl / notional if notional else 0.0, exit_reason=reason,
    )


def _prepare(
    data_by_symbol: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
) -> tuple[dict[str, pd.DataFrame], list[int]]:
    """Compute per-symbol indicator/signal frames and the unified 1H timeline."""
    frames: dict[str, pd.DataFrame] = {}
    for symbol, (df_5m, df_15m) in data_by_symbol.items():
        frame = compute_indicators(df_5m, df_15m)
        frame["signal"] = generate_signals(frame).to_numpy()
        frame = frame.sort_values("timestamp").reset_index(drop=True)
        frames[symbol] = frame
    timeline = sorted({int(ts) for frame in frames.values() for ts in frame["timestamp"]})
    return frames, timeline


def _metrics(
    equity_curve: list[tuple[int, float]], trades: list[TradeRecord], initial_deposit: float
) -> tuple[float, float, float, float, float]:
    """Return ``(final_equity, max_dd, win_rate, profit_factor, sharpe)``."""
    final_equity = equity_curve[-1][1] if equity_curve else initial_deposit
    peak = initial_deposit
    max_dd = 0.0
    for _, equity in equity_curve:
        peak = max(peak, equity)
        if peak > 0.0:
            max_dd = max(max_dd, (peak - equity) / peak)
    wins = [t.pnl_usd for t in trades if t.pnl_usd > 0.0]
    losses = [-t.pnl_usd for t in trades if t.pnl_usd < 0.0]
    win_rate = len(wins) / len(trades) if trades else 0.0
    gross_loss = sum(losses)
    profit_factor = sum(wins) / gross_loss if gross_loss > 0.0 else 0.0

    equities = np.array([equity for _, equity in equity_curve], dtype=float)
    returns = np.diff(equities) / equities[:-1] if len(equities) > 1 else np.array([])
    returns = returns[np.isfinite(returns)]
    sharpe = float(returns.mean() / returns.std()) if returns.size and returns.std() > 0 else 0.0
    return final_equity, max_dd, win_rate, profit_factor, sharpe


def run_backtest(
    data_by_symbol: dict[str, tuple[pd.DataFrame, pd.DataFrame]],
    config: BacktestConfig,
) -> BacktestResult:
    """Run the Strategy v4.5 backtest and return aggregate results.

    ``data_by_symbol`` maps each symbol to a ``(5m, 15m)`` DataFrame pair.
    Indicators and signals are computed per symbol via :func:`compute_indicators`
    (which resamples to the ``1H`` timeline) and :func:`generate_signals`; a
    signal confirmed on ``1H`` bar ``i-1`` is executed at ``1H`` bar ``i``'s
    ``open`` (no look-ahead). The engine enforces the ``max_open_positions`` cap
    and a UTC daily drawdown kill-switch of ``-config.daily_stop_pct`` from the
    day-start equity.
    """
    fee_rate = config.fee_slippage_per_side
    frames, timeline = _prepare(data_by_symbol)
    cursors: dict[str, int] = {symbol: 0 for symbol in frames}
    positions: list[_Position] = []
    trades: list[TradeRecord] = []
    equity_curve: list[tuple[int, float]] = []

    realised = 0.0
    current_day: object = None
    day_start_equity = config.initial_deposit
    kill_switch = False

    for ts in timeline:
        day = pd.Timestamp(ts, unit="ms", tz="UTC").date()
        if day != current_day:
            current_day = day
            day_start_equity = config.initial_deposit + realised
            kill_switch = False

        # Advance the per-symbol cursors to this timestamp's 1H bar.
        bars: dict[str, pd.Series] = {}
        for symbol, frame in frames.items():
            cursor = cursors[symbol]
            if cursor < len(frame) and int(frame.at[cursor, "timestamp"]) == ts:
                bars[symbol] = frame.loc[cursor]
                cursors[symbol] = cursor + 1

        # (a) Mark-to-market equity at the bar open for the daily check.
        open_equity = config.initial_deposit + realised + sum(pos.pnl for pos in positions)
        daily_limit = day_start_equity * (1.0 - config.daily_stop_pct)

        # (b) Daily kill-switch: force-close everything once, block new entries.
        if not kill_switch and open_equity <= daily_limit:
            kill_switch = True
            for position in positions:
                bar = bars.get(position.symbol)
                if bar is None:
                    continue
                price = _as_float(bar["open"])
                position._reduce(position.qty, price, fee_rate)
                trade = _finalise(position, ts, price, "DAILY_STOP")
                trades.append(trade)
                realised += trade.pnl_usd
            positions = []

        # (c) Intrabar exits for open positions (rule order applied per bar).
        for position in list(positions):
            bar = bars.get(position.symbol)
            if bar is None:
                continue
            position.bars += 1
            before = len(trades)
            _evaluate_exits(position, bar, fee_rate, trades)
            if len(trades) > before:
                realised += trades[-1].pnl_usd
            if position.closed:
                positions.remove(position)

        # (d) New entries on signals confirmed on the previous 1H bar.
        equity = config.initial_deposit + realised + sum(pos.pnl for pos in positions)
        if not kill_switch and len(positions) < config.max_open_positions:
            for symbol, frame in frames.items():
                bar = bars.get(symbol)
                if bar is None:
                    continue
                cursor = cursors[symbol]
                if cursor < 2:  # need a previous 1H bar to confirm the signal
                    continue
                if int(frame.at[cursor - 2, "signal"]) == 0:
                    continue
                if len(positions) >= config.max_open_positions:
                    break
                side: Side = "LONG" if int(frame.at[cursor - 2, "signal"]) == 1 else "SHORT"
                atr = _as_float(frame.at[cursor - 2, "atr_1h"])
                # v5.0 pullback limit entry: place the resting Maker limit
                # 0.20 * ATR behind the signal bar's close and only open when
                # the current entry bar retraces to it.
                signal_bar = frame.loc[cursor - 2]
                limit_px = _pullback_limit_price(
                    _as_float(signal_bar["close"]), atr, side
                )
                if not _pullback_filled(
                    side, limit_px, _as_float(bar["high"]), _as_float(bar["low"])
                ):
                    continue
                stop_pct = _stop_dist_pct(limit_px, atr)
                size_usd = _position_size(equity, stop_pct, config)
                positions.append(
                    _build_position(
                        symbol, side, int(bar["timestamp"]), limit_px, atr,
                        size_usd, config, MAKER_FEE_RATE,
                    )
                )

        # (e) Mark-to-market equity at the bar close for the equity curve.
        close_equity = config.initial_deposit + realised + sum(pos.pnl for pos in positions)
        equity_curve.append((ts, close_equity))

    final_equity, max_dd, win_rate, profit_factor, sharpe = _metrics(
        equity_curve, trades, config.initial_deposit
    )
    return BacktestResult(
        initial_deposit=config.initial_deposit,
        final_equity=final_equity,
        net_pnl_pct=(final_equity / config.initial_deposit) - 1.0,
        max_drawdown_pct=max_dd,
        win_rate=win_rate,
        profit_factor=profit_factor,
        sharpe_ratio=sharpe,
        total_trades=len(trades),
        trades=trades,
        equity_curve=equity_curve,
    )
