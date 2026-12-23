"""Isolated risk engine for the live Strategy v5.0 trading bot.

All risk logic lives here (see ``AGENTS.md``): position sizing that accounts for
Bybit taker fees and slippage, a daily UTC kill-switch and the concurrency cap
on open positions. The :class:`RiskManager` only ever *decides* — it never talks
to the exchange for orders; it merely reuses the gateway's precision helpers so
that every quantity and price it returns is already valid for submission.

Strategy v5.0 enters on a pullback: the plan's ``entry_price`` is a resting limit
price ``0.20 * ATR`` behind the signal bar's close, with the stop and first
take-profit measured from that limit entry.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal, final

from pydantic import BaseModel, ConfigDict, Field

from bot.app.core.live_config import LiveConfig
from bot.app.exchange.bybit_gateway import BybitGateway

__all__ = ["RiskManager", "TradePlan"]

# Minimum stop distance (0.8%) so a tiny ATR can never produce a razor-thin stop.
_MIN_STOP_DIST_PCT: float = 0.008

# Stop distance expressed in ATR units (2.5 ATR below/above entry).
_STOP_ATR_MULT: float = 2.5

# Fraction of the position closed at the first take-profit.
_TP1_FRACTION: float = 0.5

# First take-profit distance expressed in ATR units.
_TP1_ATR_MULT: float = 4.5

# Strategy v5.0 pullback limit entry: the resting limit order sits this many
# ATRs *behind* the signal bar's close (below it for LONG, above it for SHORT).
_PULLBACK_ATR_MULT: float = 0.20

# Side literal shared by the trade plan and sizing branch.
_Side = Literal["LONG", "SHORT"]


@final
class TradePlan(BaseModel):
    """Fully specified, exchange-ready plan for a single trade.

    Quantities and prices are already rounded to the instrument precision by the
    :class:`~bot.app.exchange.bybit_gateway.BybitGateway`, so a caller can submit
    them without any further adjustment.
    """

    model_config = ConfigDict(extra="forbid")

    symbol: str = Field(min_length=1, description="CCXT unified symbol.")
    side: _Side = Field(description="Position side: LONG or SHORT.")
    entry_price: float = Field(
        gt=0.0, description="Rounded pullback limit entry price (v5.0)."
    )
    qty: float = Field(gt=0.0, description="Total rounded position quantity.")
    tp1_qty: float = Field(gt=0.0, description="Rounded quantity closed at TP1.")
    stop_loss: float = Field(gt=0.0, description="Rounded stop-loss trigger price.")
    tp1_price: float = Field(gt=0.0, description="Rounded first take-profit price.")
    atr_1h: float = Field(ge=0.0, description="1h ATR used for sizing and stops.")


@final
class RiskManager:
    """Stateful risk gate and position sizer for the live engine.

    Tracks the equity observed at the start of the current UTC day, the current
    UTC day itself and the two manual/automatic halt flags. The daily kill-switch
    trips when equity falls at least :attr:`LiveConfig.daily_stop_pct` below the
    day's opening equity; it is automatically re-armed on the next UTC rollover.
    """

    def __init__(self, config: LiveConfig) -> None:
        self.config = config
        self.day_start_equity: float = 0.0
        self.current_utc_day: date | None = None
        self.paused: bool = False
        self.killed: bool = False

    # --- equity tracking -------------------------------------------------
    def update_equity(self, equity: float, now_utc: datetime) -> None:
        """Record ``equity`` observed at ``now_utc`` (timezone-aware UTC).

        On a UTC day rollover (including the very first observation) the opening
        equity baseline is reset and the daily kill-switch is re-armed. The
        kill-switch latches ``True`` when the drawdown from the day's opening
        equity reaches ``-config.daily_stop_pct``.
        """
        today = now_utc.date()
        if self.current_utc_day is None or today != self.current_utc_day:
            self.current_utc_day = today
            self.day_start_equity = equity
            self.killed = False

        if self.day_start_equity > 0.0:
            drawdown = (equity - self.day_start_equity) / self.day_start_equity
            if drawdown <= -self.config.daily_stop_pct:
                self.killed = True

    # --- trade admission -------------------------------------------------
    def can_open_trade(self, open_positions_count: int) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for a new entry given the open count.

        ``reason`` is an empty string when the trade is allowed and a Russian
        human-readable explanation when it is blocked.
        """
        if self.killed:
            return False, "Достигнут дневной лимит убытка — торговля остановлена."
        if self.paused:
            return False, "Торговля приостановлена вручную."
        if open_positions_count >= self.config.max_open_positions:
            reason = f"Достигнут лимит одновременно открытых позиций ({self.config.max_open_positions})."
            return False, reason
        return True, ""

    # --- sizing ----------------------------------------------------------
    def build_trade_plan(
        self,
        symbol: str,
        signal: int,
        entry_price: float,
        atr_1h: float,
        equity: float,
        gateway: BybitGateway,
    ) -> TradePlan | None:
        """Build a fee-aware :class:`TradePlan` for ``signal`` or ``None``.

        ``signal`` is positive for LONG and negative for SHORT; ``0`` (or an
        entry price of zero) yields ``None``. Strategy v5.0 enters on a pullback:
        the resting limit price is ``entry_price - side * 0.20 * atr_1h`` (below
        the signal close for LONG, above it for SHORT). The stop distance is the
        larger of :data:`_MIN_STOP_DIST_PCT` and ``2.5 * atr_1h / limit_entry``;
        the sizing budget adds the round-trip fee/slippage so the planned risk
        per trade holds *after* costs, and is capped by ``equity * max_leverage``.
        """
        if signal == 0 or entry_price <= 0.0:
            return None

        side: _Side = "LONG" if signal > 0 else "SHORT"
        side_sign = 1.0 if side == "LONG" else -1.0

        # Strategy v5.0: the entry is a resting limit order placed a 0.20 * ATR
        # pullback *behind* the signal bar's close (below for LONG, above for
        # SHORT). The stop and TP1 are measured from this limit entry, and the
        # position is sized against it so the planned risk holds after costs.
        limit_entry = gateway.round_price(
            symbol, entry_price - side_sign * _PULLBACK_ATR_MULT * atr_1h
        )
        if limit_entry <= 0.0:
            return None

        stop_dist_pct = max(_MIN_STOP_DIST_PCT, (_STOP_ATR_MULT * atr_1h) / limit_entry)
        effective_stop_pct = stop_dist_pct + 2.0 * self.config.fee_slippage_per_side

        size_usd = min(
            equity * self.config.risk_per_trade / effective_stop_pct,
            equity * self.config.max_leverage,
        )
        qty = gateway.round_qty(symbol, size_usd / limit_entry)
        if qty <= 0.0:
            return None

        tp1_qty = gateway.round_qty(symbol, qty * _TP1_FRACTION)
        if tp1_qty <= 0.0:
            return None

        if side == "LONG":
            raw_stop = limit_entry * (1.0 - stop_dist_pct)
            raw_tp1 = limit_entry + _TP1_ATR_MULT * atr_1h
        else:
            raw_stop = limit_entry * (1.0 + stop_dist_pct)
            raw_tp1 = limit_entry - _TP1_ATR_MULT * atr_1h

        return TradePlan(
            symbol=symbol,
            side=side,
            entry_price=limit_entry,
            qty=qty,
            tp1_qty=tp1_qty,
            stop_loss=gateway.round_price(symbol, raw_stop),
            tp1_price=gateway.round_price(symbol, raw_tp1),
            atr_1h=atr_1h,
        )
