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

import time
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

# Human-readable label used by :meth:`RiskManager.pop_expired_pauses` when the
# *portfolio-wide* pause (macro/global news) expires.
_PORTFOLIO_LABEL: str = "весь портфель"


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
        # Automatic news-guard state (see ``bot/main.py``). ``paused_until`` is a
        # portfolio-wide deadline (a macro/global headline) while
        # ``_symbol_paused_until`` holds one deadline per coin-specific headline.
        # Both are epoch-second floats so a caller can pass an explicit ``now``
        # and tests stay deterministic.
        self.paused_until: float | None = None
        self._symbol_paused_until: dict[str, float] = {}
        # Labels whose pause expired during cleanup; drained once by
        # :meth:`pop_expired_pauses` so the scheduler sends a single calm
        # "trading resumed" notice per expiry.
        self._expired_labels: list[str] = []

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

    # --- automatic news-guard pauses --------------------------------------
    @staticmethod
    def _symbol_label(symbol: str) -> str:
        """Return the short human-readable coin label for ``symbol``.

        ``"XRP/USDT:USDT"`` becomes ``"XRP"`` so an expiry notice reads
        naturally in Russian without the exchange suffix.
        """
        base = symbol.split("/", 1)[0].strip()
        return base.upper() if base else symbol

    def pause_for(self, seconds: int) -> float:
        """Pause the *whole portfolio* for ``seconds``; return the deadline.

        Used for macro/global headlines. The deadline is an epoch-second float
        and is cleared automatically by :meth:`pop_expired_pauses` once elapsed.
        """
        self.paused_until = time.time() + float(seconds)
        return self.paused_until

    def pause_symbol_for(self, symbol: str, seconds: int) -> float:
        """Pause a single ``symbol`` for ``seconds``; return the deadline.

        Used for coin-specific headlines. Repeated calls for the same symbol
        extend the deadline to the latest value.
        """
        deadline = time.time() + float(seconds)
        self._symbol_paused_until[symbol] = deadline
        return deadline

    def resume_symbol(self, symbol: str) -> None:
        """Clear any coin-specific pause for ``symbol`` (no-op when absent)."""
        self._symbol_paused_until.pop(symbol, None)

    def is_paused(self, now: float | None = None) -> bool:
        """Return ``True`` while trading is halted manually or by a timed pause.

        A manual :attr:`paused` flag always wins. A timed portfolio pause
        (:attr:`paused_until`) blocks trading until it elapses; the expired entry
        is cleaned up here and buffered for the next :meth:`pop_expired_pauses`.
        """
        moment = time.time() if now is None else now
        if self.paused:
            return True
        if self.paused_until is None:
            return False
        if self.paused_until <= moment:
            self.paused_until = None
            self._expired_labels.append(_PORTFOLIO_LABEL)
            return False
        return True

    def is_symbol_paused(self, symbol: str, now: float | None = None) -> bool:
        """Return ``True`` while ``symbol`` (or the whole portfolio) is paused.

        Returns ``True`` when the global :meth:`is_paused` is active *or* a
        coin-specific deadline for ``symbol`` has not yet elapsed. An expired
        symbol entry is removed here (and buffered for :meth:`pop_expired_pauses`)
        so the pause is automatically lifted with no manual re-enable.
        """
        moment = time.time() if now is None else now
        if self.is_paused(moment):
            return True
        deadline = self._symbol_paused_until.get(symbol)
        if deadline is None:
            return False
        if deadline <= moment:
            del self._symbol_paused_until[symbol]
            self._expired_labels.append(self._symbol_label(symbol))
            return False
        return True

    def pop_expired_pauses(self, now: float | None = None) -> list[str]:
        """Return labels whose 2h pause just expired and clear them.

        Collects every deadline (portfolio-wide and per-symbol) that has elapsed
        as of ``now``, removes it and returns human-readable Russian labels such
        as ``"весь портфель"`` or ``"XRP"``. Returns at most one entry per target
        so the scheduler can send a single calm "trading resumed" notice. Labels
        buffered by :meth:`is_paused` / :meth:`is_symbol_paused` are drained too.
        """
        moment = time.time() if now is None else now
        if self.paused_until is not None and self.paused_until <= moment:
            self.paused_until = None
            self._expired_labels.append(_PORTFOLIO_LABEL)
        for symbol, deadline in list(self._symbol_paused_until.items()):
            if deadline <= moment:
                del self._symbol_paused_until[symbol]
                self._expired_labels.append(self._symbol_label(symbol))
        labels = list(dict.fromkeys(self._expired_labels))
        self._expired_labels.clear()
        return labels

    # --- trade admission -------------------------------------------------
    def can_open_trade(
        self, open_positions_count: int, symbol: str | None = None
    ) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for a new entry given the open count.

        ``reason`` is an empty string when the trade is allowed and a Russian
        human-readable explanation when it is blocked. When ``symbol`` is
        provided a coin-specific (or portfolio-wide) news pause also blocks it.
        """
        if self.killed:
            return False, "Достигнут дневной лимит убытка — торговля остановлена."
        if self.paused:
            return False, "Торговля приостановлена вручную."
        if symbol is not None and self.is_symbol_paused(symbol):
            label = self._symbol_label(symbol)
            return False, f"Новостная пауза: вход по {label} временно заблокирован."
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
