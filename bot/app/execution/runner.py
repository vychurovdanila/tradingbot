"""Live 1H execution runner for the Strategy v5.0 trading bot.

:class:`LiveRunner` drives one hourly trading cycle shortly after each ``1H``
candle close. It is the only component that coordinates the exchange gateway,
the isolated :class:`~bot.app.risk.manager.RiskManager` and the Telegram
notifier:

1. Refresh equity and hand it to the risk manager (daily UTC kill-switch).
2. For every configured pair, fetch market frames, compute indicators and read
   the latest closed-bar signal.
3. Manage any open position (TP1 hit, ATR trailing stop, 36-bar time-stop).
4. Open a new position when a fresh signal passes the risk gate and the
   Smart Money Crowd Guard (retail ``buyRatio`` from the Bybit V5
   ``/v5/market/account-ratio`` endpoint).

Open positions are persisted in SQLite (:attr:`LiveConfig.db_path`, standard
``sqlite3``) so bot state survives container restarts. All user-facing Telegram
messages are Russian; code, comments and logs stay English (``AGENTS.md``).
"""

from __future__ import annotations

import sqlite3
from collections import deque
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import aiohttp
import pandas as pd
from loguru import logger

from bot.app.core.live_config import LiveConfig
from bot.app.exchange.bybit_gateway import BybitGateway
from bot.app.notifications.telegram import TelegramNotifier
from bot.app.risk.manager import RiskManager
from bot.backtest.signals import compute_indicators, generate_signals

__all__ = ["ClosedTrade", "LiveRunner", "OpenPosition"]

# ATR multiple used to ratchet the trailing stop behind the extreme price.
_TRAIL_ATR_MULT: Final[float] = 1.2

# Hard time-stop: close the position after this many closed 1H bars.
_MAX_BARS_HELD: Final[int] = 36

# Maximum number of just-closed trades buffered for the AI post-mortem drain.
_MAX_CLOSED_TRADES: Final[int] = 20

# Number of trailing 15m candles requested per pair (needs > EMA200 on 1H).
_FRAME_LIMIT_15M: Final[int] = 900
_FRAME_LIMIT_5M: Final[int] = 100

# SQLite table/DDL for the persisted open positions.
_POSITIONS_TABLE: Final[str] = "open_positions"
_CREATE_TABLE_SQL: Final[str] = f"""
CREATE TABLE IF NOT EXISTS {_POSITIONS_TABLE} (
    symbol TEXT PRIMARY KEY,
    side TEXT NOT NULL,
    entry_price REAL NOT NULL,
    qty REAL NOT NULL,
    tp1_qty REAL NOT NULL,
    stop_loss REAL NOT NULL,
    tp1_price REAL NOT NULL,
    atr_1h REAL NOT NULL,
    tp1_hit INTEGER NOT NULL,
    trail_extreme REAL NOT NULL,
    bars_held INTEGER NOT NULL
)
"""

# Ordered column names (matches the dataclass field order, ``symbol`` first).
_COLUMNS: Final[tuple[str, ...]] = (
    "symbol",
    "side",
    "entry_price",
    "qty",
    "tp1_qty",
    "stop_loss",
    "tp1_price",
    "atr_1h",
    "tp1_hit",
    "trail_extreme",
    "bars_held",
)

# --- Smart Money Crowd Guard (Bybit V5 account-ratio) ----------------------
# Public endpoint reporting the share of retail accounts long vs short for a
# linear perpetual; the live engine reads the latest ``1h`` bucket.
_CROWD_RATIO_URL: Final[str] = "https://api.bybit.com/v5/market/account-ratio"
_CROWD_RATIO_PERIOD: Final[str] = "1h"
_CROWD_RATIO_CATEGORY: Final[str] = "linear"
_CROWD_RATIO_TIMEOUT: Final[float] = 5.0
# Neutral fallback used whenever the ratio cannot be fetched (network error,
# empty payload): 0.50 keeps both sides tradeable instead of blocking entries.
_CROWD_RATIO_FALLBACK: Final[float] = 0.50
# Overcrowding thresholds: above/below these the retail crowd is one-sided.
_CROWD_LONG_MAX_BUY_RATIO: Final[float] = 0.70
_CROWD_SHORT_MIN_BUY_RATIO: Final[float] = 0.30


async def fetch_crowd_buy_ratio(symbol: str) -> float:
    """Return the latest retail account ``buyRatio`` for ``symbol``.

    Queries the public Bybit V5 ``/v5/market/account-ratio`` endpoint (linear
    category, ``1h`` bucket, latest row). ``symbol`` is a CCXT unified symbol
    (``BTC/USDT:USDT``); it is reduced to the Bybit ticker
    (``BTC`` + ``USDT``). Any failure — network error, malformed payload or an
    empty result set — degrades to :data:`_CROWD_RATIO_FALLBACK` so the live
    cycle never crashes on crowd data.
    """
    base = symbol.split("/")[0]
    params: dict[str, str] = {
        "category": _CROWD_RATIO_CATEGORY,
        "symbol": f"{base}USDT",
        "period": _CROWD_RATIO_PERIOD,
        "limit": "1",
    }
    try:
        timeout = aiohttp.ClientTimeout(total=_CROWD_RATIO_TIMEOUT)
        async with (
            aiohttp.ClientSession(timeout=timeout) as session,
            session.get(_CROWD_RATIO_URL, params=params) as response,
        ):
            payload = await response.json()
        items = payload.get("result", {}).get("list", [])
        if not items:
            return _CROWD_RATIO_FALLBACK
        return float(items[0]["buyRatio"])
    except Exception as exc:  # noqa: BLE001 - crowd data is non-critical
        logger.warning(
            "smart-money crowd guard: buyRatio fetch failed for {}: {}", symbol, exc
        )
        return _CROWD_RATIO_FALLBACK


@dataclass
class OpenPosition:
    """Mutable state of a single live position persisted across restarts.

    ``side`` is the *position* side (``LONG``/``SHORT``). ``trail_extreme`` is
    the best price reached since entry (highest high for ``LONG``, lowest low for
    ``SHORT``) used to ratchet the trailing stop. ``tp1_hit`` records whether the
    first take-profit has already moved the stop to break-even.
    """

    symbol: str
    side: str
    entry_price: float
    qty: float
    tp1_qty: float
    stop_loss: float
    tp1_price: float
    atr_1h: float
    tp1_hit: bool
    trail_extreme: float
    bars_held: int

    def as_row(self) -> tuple[Any, ...]:
        """Return the position as a SQLite row in :data:`_COLUMNS` order."""
        return (
            self.symbol,
            self.side,
            self.entry_price,
            self.qty,
            self.tp1_qty,
            self.stop_loss,
            self.tp1_price,
            self.atr_1h,
            int(self.tp1_hit),
            self.trail_extreme,
            self.bars_held,
        )

    @classmethod
    def from_row(cls, row: tuple[Any, ...]) -> OpenPosition:
        """Rebuild an :class:`OpenPosition` from a SQLite row."""
        values = dict(zip(_COLUMNS, row, strict=True))
        values["tp1_hit"] = bool(values["tp1_hit"])
        return cls(**values)


@dataclass
class ClosedTrade:
    """Record of one just-closed live position for AI post-mortem review.

    Captured in :meth:`LiveRunner._close_position` and drained by the news/analyst
    scheduler in ``bot/main.py`` so each closed trade gets a GigaChat review with
    a distinct Pip-Boy cover prompt. ``exit_price`` is the last known close price
    (or the stop price for an exchange-side stop), and ``pnl`` is signed USDT.
    """

    symbol: str
    side: str
    entry_price: float
    exit_price: float
    qty: float
    reason: str
    pnl: float
    closed_at: datetime


class LiveRunner:
    """Coordinates the hourly live trading cycle for Strategy v5.0.

    The runner owns a persistent SQLite connection for the open-position table
    and holds references to the gateway, risk manager and notifier. Position
    state is mirrored in :attr:`_positions` (keyed by symbol) and rewritten to
    SQLite after every change.
    """

    def __init__(
        self,
        config: LiveConfig,
        gateway: BybitGateway,
        risk_manager: RiskManager,
        notifier: TelegramNotifier,
    ) -> None:
        self.config = config
        self.gateway = gateway
        self.risk_manager = risk_manager
        self.notifier = notifier
        self._positions: dict[str, OpenPosition] = {}
        self._conn: sqlite3.Connection | None = None
        # Bounded buffer of just-closed trades, drained by the analyst scheduler
        # in ``bot/main.py`` for GigaChat post-mortems (never persisted).
        self.closed_trades: deque[ClosedTrade] = deque(maxlen=_MAX_CLOSED_TRADES)
        # Timed pause state (news guard): ``paused`` mirrors ``risk_manager.paused``
        # so a scheduled auto-resume can be driven from the hourly cycle itself.
        self.paused: bool = False
        self.pause_until: datetime | None = None
        self._init_db()

    # --- persistence ------------------------------------------------------
    def _init_db(self) -> None:
        """Open (creating parent dirs) the SQLite DB and ensure the table."""
        path = Path(self.config.db_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.execute(_CREATE_TABLE_SQL)
        self._conn.commit()
        self._positions = self._load_positions()

    def _load_positions(self) -> dict[str, OpenPosition]:
        """Return all persisted positions keyed by symbol."""
        assert self._conn is not None
        cursor = self._conn.execute(f"SELECT {', '.join(_COLUMNS)} FROM {_POSITIONS_TABLE}")
        return {row[0]: OpenPosition.from_row(row) for row in cursor.fetchall()}

    def _save_position(self, position: OpenPosition) -> None:
        """Upsert ``position`` into SQLite and the in-memory cache."""
        assert self._conn is not None
        placeholders = ", ".join("?" for _ in _COLUMNS)
        self._conn.execute(
            f"INSERT OR REPLACE INTO {_POSITIONS_TABLE} "
            f"({', '.join(_COLUMNS)}) VALUES ({placeholders})",
            position.as_row(),
        )
        self._conn.commit()
        self._positions[position.symbol] = position

    def _delete_position(self, symbol: str) -> None:
        """Remove ``symbol`` from SQLite and the in-memory cache."""
        assert self._conn is not None
        self._conn.execute(f"DELETE FROM {_POSITIONS_TABLE} WHERE symbol = ?", (symbol,))
        self._conn.commit()
        self._positions.pop(symbol, None)

    def close(self) -> None:
        """Close the SQLite connection if it is open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    # --- Smart Money Crowd Guard ------------------------------------------
    async def _get_crowd_buy_ratio(self, symbol: str) -> float:
        """Return the retail ``buyRatio`` for ``symbol`` with a neutral fallback."""
        return await fetch_crowd_buy_ratio(symbol)

    # --- control (news guard) ---------------------------------------------
    async def pause_for_hours(self, hours: float) -> datetime:
        """Pause trading for ``hours`` and return the scheduled resume time.

        Sets both the runner's :attr:`paused` / :attr:`pause_until` state and the
        risk manager's ``paused`` flag so :meth:`RiskManager.can_open_trade`
        blocks every new entry until :meth:`_maybe_auto_resume` clears it.
        """
        now_utc = datetime.now(UTC)
        self.pause_until = now_utc + timedelta(hours=hours)
        self.paused = True
        self.risk_manager.paused = True
        logger.info(
            "control: trading paused for {}h until {} (UTC)",
            hours,
            self.pause_until.isoformat(),
        )
        return self.pause_until

    async def kill_all(self) -> None:
        """Close every tracked open position at market (news guard kill).

        Thin, explicitly-named wrapper around :meth:`emergency_kill` so the
        Telegram inline action and the ``/kill`` command share one code path.
        """
        logger.info("control: kill_all requested")
        await self.emergency_kill()

    def _maybe_auto_resume(self, now_utc: datetime) -> None:
        """Clear the timed pause once :attr:`pause_until` has elapsed."""
        if self.paused and self.pause_until is not None and now_utc >= self.pause_until:
            self.paused = False
            self.pause_until = None
            self.risk_manager.paused = False
            logger.info("control: timed pause elapsed, trading auto-resumed")

    # --- status -----------------------------------------------------------
    def status_text(self) -> str:
        """Return a Russian status summary for the ``/status`` command."""
        if not self._positions:
            positions_block = "Открытых позиций нет."
        else:
            lines = []
            for position in self._positions.values():
                lines.append(
                    f"• {position.symbol} {position.side} "
                    f"вход={position.entry_price:.6g} qty={position.qty:.6g} "
                    f"SL={position.stop_loss:.6g} баров={position.bars_held}"
                )
            positions_block = "\n".join(lines)
        pause_until_text = (
            self.pause_until.strftime("%Y-%m-%d %H:%M UTC")
            if self.pause_until is not None
            else "—"
        )
        state = (
            f"kill={self.risk_manager.killed}, pause={self.risk_manager.paused}, "
            f"pause_until={pause_until_text}"
        )
        return (
            "📊 <b>Статус торгового бота</b>\n"
            f"Эквити на начало дня: {self.risk_manager.day_start_equity:.2f} USDT\n"
            f"Режим: {state}\n"
            f"Открыто позиций: {len(self._positions)}/{self.config.max_open_positions}\n"
            f"{positions_block}"
        )

    # --- hourly cycle -----------------------------------------------------
    async def run_hourly_cycle(self) -> None:
        """Execute one full trading cycle across every configured pair."""
        now_utc = datetime.now(UTC)
        self._maybe_auto_resume(now_utc)
        equity = await self.gateway.get_equity_usdt()
        self.risk_manager.update_equity(equity, now_utc)
        logger.info("live cycle start: equity={:.2f} USDT", equity)

        for symbol in self.config.pairs:
            try:
                await self._process_pair(symbol, equity, now_utc)
            except Exception as exc:  # noqa: BLE001 - one bad pair must not abort the cycle
                logger.exception("live cycle: pair {} failed: {}", symbol, exc)

    async def _process_pair(self, symbol: str, equity: float, now_utc: datetime) -> None:
        """Fetch frames, manage an open position and/or open a new one."""
        df_5m, df_15m = await self.gateway.fetch_market_frames(
            symbol, limit_15m=_FRAME_LIMIT_15M, limit_5m=_FRAME_LIMIT_5M
        )
        bars = compute_indicators(df_5m, df_15m)
        signals = generate_signals(bars)
        if bars.empty:
            return

        last = bars.iloc[-1]
        signal = int(signals.iloc[-1])
        close_price = float(last["close"])
        high_price = float(last["high"])
        low_price = float(last["low"])
        atr_1h = float(last["atr_1h"]) if pd.notna(last["atr_1h"]) else 0.0

        position = self._positions.get(symbol)
        if position is not None:
            await self._update_position(
                position, high_price, low_price, close_price
            )
            return

        if signal == 0:
            return

        allowed, reason = self.risk_manager.can_open_trade(len(self._positions))
        if not allowed:
            logger.info("live cycle: entry blocked for {}: {}", symbol, reason)
            return

        # Smart Money Crowd Guard: fade an overcrowded retail crowd. The retail
        # account ratio is contrarian — a one-sided book (``buyRatio`` > 0.70 for
        # longs, < 0.30 for shorts) means the move is already crowded.
        buy_ratio = await self._get_crowd_buy_ratio(symbol)
        if signal > 0 and buy_ratio > _CROWD_LONG_MAX_BUY_RATIO:
            logger.info(
                "smart-money crowd guard: skipping LONG {} due to overcrowded retail buyRatio={:.3f}",
                symbol,
                buy_ratio,
            )
            return
        if signal < 0 and buy_ratio < _CROWD_SHORT_MIN_BUY_RATIO:
            logger.info(
                "smart-money crowd guard: skipping SHORT {} due to overcrowded retail buyRatio={:.3f}",
                symbol,
                buy_ratio,
            )
            return

        await self._open_position(symbol, signal, close_price, atr_1h, equity, now_utc)

    async def _open_position(
        self,
        symbol: str,
        signal: int,
        entry_price: float,
        atr_1h: float,
        equity: float,
        now_utc: datetime,
    ) -> None:
        """Build a risk plan, place entry + TP1 orders and persist the state."""
        plan = self.risk_manager.build_trade_plan(
            symbol, signal, entry_price, atr_1h, equity, self.gateway
        )
        if plan is None:
            logger.info("live cycle: no tradeable plan for {} (signal={})", symbol, signal)
            return

        order_side = "buy" if plan.side == "LONG" else "sell"
        filled = await self.gateway.place_pullback_limit_entry(
            plan.symbol, order_side, plan.qty, plan.entry_price, plan.stop_loss
        )
        if filled is None:
            logger.info(
                "live cycle: pullback limit entry for {} unfilled within the wait window; skipping",
                symbol,
            )
            return

        tp_side = "sell" if plan.side == "LONG" else "buy"
        await self.gateway.place_limit_tp(symbol, tp_side, plan.tp1_qty, plan.tp1_price)

        position = OpenPosition(
            symbol=symbol,
            side=plan.side,
            entry_price=plan.entry_price,
            qty=plan.qty,
            tp1_qty=plan.tp1_qty,
            stop_loss=plan.stop_loss,
            tp1_price=plan.tp1_price,
            atr_1h=plan.atr_1h,
            tp1_hit=False,
            trail_extreme=plan.entry_price,
            bars_held=0,
        )
        self._save_position(position)

        # Prefer the rich entry card (1-tap copyable <code> levels + a Bybit
        # deep-link button); fall back to the plain message for notifier stand-ins
        # that predate ``send_signal_card`` (e.g. older test fakes).
        if hasattr(self.notifier, "send_signal_card"):
            await self.notifier.send_signal_card(
                symbol,
                plan.side,
                entry_price=plan.entry_price,
                stop_loss=plan.stop_loss,
                tp1_price=plan.tp1_price,
                trail_distance=_TRAIL_ATR_MULT * plan.atr_1h,
            )
        else:
            direction = "ЛОНГ" if plan.side == "LONG" else "ШОРТ"
            await self.notifier.send_message(
                f"🚀 <b>Открыта позиция</b> {direction} {symbol}\n"
                f"Вход: {plan.entry_price:.6g}\n"
                f"Объём: {plan.qty:.6g}\n"
                f"Стоп-лосс: {plan.stop_loss:.6g}\n"
                f"Тейк-профит 1: {plan.tp1_price:.6g}\n"
                f"Время (UTC): {now_utc:%Y-%m-%d %H:%M}"
            )

    # --- position management ---------------------------------------------
    async def _update_position(
        self,
        position: OpenPosition,
        high_price: float,
        low_price: float,
        close_price: float,
    ) -> None:
        """Advance one open position: TP1, trailing stop, or time-stop close."""
        position.bars_held += 1
        is_long = position.side == "LONG"

        # TP1: partial take-profit handled on the exchange; move the stop to BE.
        if not position.tp1_hit:
            hit = close_price >= position.tp1_price if is_long else close_price <= position.tp1_price
            if hit:
                position.tp1_hit = True
                position.stop_loss = position.entry_price
                await self.gateway.modify_stop_loss(
                    position.symbol, position.side, position.stop_loss
                )
                await self.notifier.send_message(
                    f"🎯 <b>Достигнут TP1</b> {position.symbol}\n"
                    f"Стоп-лосс переведён в безубыток: {position.stop_loss:.6g}"
                )

        # Trailing stop ratchet: extreme price +/- 1.2 * atr_1h.
        if is_long:
            position.trail_extreme = max(position.trail_extreme, high_price)
            candidate = position.trail_extreme - _TRAIL_ATR_MULT * position.atr_1h
            improved = candidate > position.stop_loss
        else:
            position.trail_extreme = min(position.trail_extreme, low_price)
            candidate = position.trail_extreme + _TRAIL_ATR_MULT * position.atr_1h
            improved = candidate < position.stop_loss

        if position.atr_1h > 0.0 and improved:
            position.stop_loss = candidate
            await self.gateway.modify_stop_loss(
                position.symbol, position.side, position.stop_loss
            )

        # Hard time-stop after _MAX_BARS_HELD closed 1H bars.
        if position.bars_held >= _MAX_BARS_HELD:
            await self._close_position(
                position, "Истёк лимит времени удержания (36 баров).", close_price
            )
            return

        self._save_position(position)

    async def _close_position(
        self, position: OpenPosition, reason: str, exit_price: float = 0.0
    ) -> None:
        """Close ``position`` at market and drop it from the persisted state.

        ``exit_price`` is the last known close price (or the stop price) used to
        compute the realized ``pnl`` recorded on :attr:`closed_trades` for the AI
        post-mortem; it defaults to ``0`` for an emergency market close where no
        price is at hand, in which case the trade is still queued with a neutral
        ``0`` PnL so the operator still receives a review.
        """
        close_side = "sell" if position.side == "LONG" else "buy"
        await self.gateway.close_position_market(
            position.symbol, close_side, position.qty
        )
        exit_value = exit_price if exit_price > 0.0 else position.stop_loss
        direction = 1.0 if position.side == "LONG" else -1.0
        pnl = (exit_value - position.entry_price) * position.qty * direction
        self.closed_trades.append(
            ClosedTrade(
                symbol=position.symbol,
                side=position.side,
                entry_price=position.entry_price,
                exit_price=exit_value,
                qty=position.qty,
                reason=reason,
                pnl=pnl,
                closed_at=datetime.now(UTC),
            )
        )
        self._delete_position(position.symbol)
        await self.notifier.send_message(
            f"🏁 <b>Позиция закрыта</b> {position.symbol}\n"
            f"Причина: {reason}\n"
            f"Объём: {position.qty:.6g}\n"
            f"Результат: {pnl:+.4f} USDT"
        )

    # --- emergency --------------------------------------------------------
    async def emergency_kill(self) -> None:
        """Close every tracked open position at market and alert Telegram."""
        if not self._positions:
            await self.notifier.send_message("⚠️ Аварийная остановка: открытых позиций нет.")
            return
        await self.notifier.send_message(
            f"🛑 <b>Аварийная остановка</b>: закрываю {len(self._positions)} позиций."
        )
        for position in list(self._positions.values()):
            try:
                await self._close_position(position, "Аварийная остановка (/kill).")
            except Exception as exc:  # noqa: BLE001 - keep closing the rest
                logger.exception(
                    "emergency_kill: failed to close {}: {}", position.symbol, exc
                )



