"""Unit tests for the Smart Money Crowd Guard in :mod:`bot.app.execution.runner`.

The network is never touched: the private ``_get_crowd_buy_ratio`` seam is
monkeypatched to fixed values so the contrarian entry filter (skip ``LONG`` when
retail ``buyRatio`` > 0.70, skip ``SHORT`` when ``buyRatio`` < 0.30) is verified
in isolation. The gateway, risk manager and notifier are replaced by lightweight
fakes, mirroring the style of ``tests/test_news_guard.py``.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from bot.app.core.live_config import LiveConfig
from bot.app.execution.runner import LiveRunner

# A closed-bar row rich enough for ``_process_pair`` (only ``close``, ``high``,
# ``low`` and ``atr_1h`` are read by the runner).
_LAST_BAR: dict[str, float] = {
    "close": 100.0,
    "high": 101.0,
    "low": 99.0,
    "atr_1h": 1.0,
}
_SYMBOL = "BTC/USDT:USDT"


def _make_config(db_path: Path) -> LiveConfig:
    """Build a ``LiveConfig`` pointing the runner at a temporary SQLite file."""
    return LiveConfig(
        _env_file=None,
        bybit_api_key="test-key",
        bybit_api_secret="test-secret",
        telegram_bot_token="test-token",
        telegram_admin_id=1,
        db_path=str(db_path),
        pairs=[_SYMBOL],
    )


class _FakeGateway:
    """Gateway stub recording whether an entry order was placed."""

    def __init__(self) -> None:
        self.entries: list[tuple[str, str, float, float, float]] = []
        self.tp_orders: list[tuple[str, str, float, float]] = []

    async def fetch_market_frames(
        self, symbol: str, limit_15m: int, limit_5m: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        return pd.DataFrame(), pd.DataFrame()

    def round_price(self, symbol: str, price: float) -> float:
        return round(price, 2)

    def round_qty(self, symbol: str, qty: float) -> float:
        return round(qty, 6)

    async def place_pullback_limit_entry(
        self, symbol: str, side: str, qty: float, price: float, stop: float
    ) -> dict[str, Any]:
        self.entries.append((symbol, side, qty, price, stop))
        return {"id": "entry-1", "status": "closed"}

    async def place_limit_tp(
        self, symbol: str, side: str, qty: float, price: float
    ) -> dict[str, Any]:
        self.tp_orders.append((symbol, side, qty, price))
        return {"id": "tp-1", "status": "open"}

    async def modify_stop_loss(self, symbol: str, side: str, stop: float) -> None:
        return None

    async def close_position_market(self, symbol: str, side: str, qty: float) -> None:
        return None


class _FakeRiskManager:
    """Risk gate stub that always admits the trade and returns a fixed plan."""

    def __init__(self) -> None:
        self.paused = False
        self.killed = False
        self.day_start_equity = 0.0
        self.current_utc_day: Any = None

    def update_equity(self, equity: float, now_utc: datetime) -> None:
        return None

    def can_open_trade(self, open_positions_count: int) -> tuple[bool, str]:
        return True, ""

    def build_trade_plan(
        self,
        symbol: str,
        signal: int,
        entry_price: float,
        atr_1h: float,
        equity: float,
        gateway: Any,
    ) -> SimpleNamespace:
        side = "LONG" if signal > 0 else "SHORT"
        return SimpleNamespace(
            symbol=symbol,
            side=side,
            entry_price=entry_price,
            qty=0.1,
            tp1_qty=0.05,
            stop_loss=entry_price * 0.99,
            tp1_price=entry_price * 1.01,
            atr_1h=atr_1h,
        )


class _FakeNotifier:
    """Notifier stub that records signal cards and discards plain messages."""

    def __init__(self) -> None:
        self.signal_cards: list[dict[str, Any]] = []

    async def send_message(self, text: str) -> None:
        return None

    async def send_signal_card(
        self,
        symbol: str,
        side: str,
        *,
        entry_price: float,
        stop_loss: float,
        tp1_price: float,
        trail_distance: float,
    ) -> None:
        self.signal_cards.append(
            {
                "symbol": symbol,
                "side": side,
                "entry_price": entry_price,
                "stop_loss": stop_loss,
                "tp1_price": tp1_price,
                "trail_distance": trail_distance,
            }
        )


def _make_runner(
    tmp_path: Path,
    *,
    signal: int,
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[LiveRunner, _FakeGateway]:
    """Build a runner wired to fakes with a fixed signal and last bar."""
    config = _make_config(tmp_path / "runner.sqlite3")
    gateway = _FakeGateway()
    runner = LiveRunner(config, gateway, _FakeRiskManager(), _FakeNotifier())  # type: ignore[arg-type]

    # Fake the market-data pipeline: one closed bar with a fixed signal.
    monkeypatch.setattr(
        "bot.app.execution.runner.compute_indicators",
        lambda df_5m, df_15m: pd.DataFrame([_LAST_BAR]),
    )
    monkeypatch.setattr(
        "bot.app.execution.runner.generate_signals",
        lambda bars: pd.Series([signal]),
    )
    return runner, gateway


def _run_process_pair(
    runner: LiveRunner,
    monkeypatch: pytest.MonkeyPatch,
    buy_ratio: float,
) -> _FakeGateway:
    """Run one ``_process_pair`` with the crowd ratio stubbed to ``buy_ratio``."""

    async def _fake_ratio(self: LiveRunner, symbol: str) -> float:
        return buy_ratio

    monkeypatch.setattr(LiveRunner, "_get_crowd_buy_ratio", _fake_ratio)
    gateway = runner.gateway
    asyncio.run(runner._process_pair(_SYMBOL, equity=1000.0, now_utc=datetime.now(UTC)))
    return gateway  # type: ignore[return-value]


def test_long_skipped_when_retail_crowd_is_overbought(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``buyRatio == 0.75`` blocks a ``LONG`` entry (overcrowded retail longs)."""
    runner, _ = _make_runner(tmp_path, signal=1, monkeypatch=monkeypatch)
    gateway = _run_process_pair(runner, monkeypatch, buy_ratio=0.75)
    assert gateway.entries == []


def test_short_skipped_when_retail_crowd_is_oversold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``buyRatio == 0.25`` blocks a ``SHORT`` entry (overcrowded retail shorts)."""
    runner, _ = _make_runner(tmp_path, signal=-1, monkeypatch=monkeypatch)
    gateway = _run_process_pair(runner, monkeypatch, buy_ratio=0.25)
    assert gateway.entries == []


def test_long_entry_proceeds_when_crowd_is_neutral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``buyRatio == 0.55`` lets a ``LONG`` entry through."""
    runner, _ = _make_runner(tmp_path, signal=1, monkeypatch=monkeypatch)
    gateway = _run_process_pair(runner, monkeypatch, buy_ratio=0.55)
    assert [entry[1] for entry in gateway.entries] == ["buy"]


def test_short_entry_proceeds_when_crowd_is_neutral(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``buyRatio == 0.55`` lets a ``SHORT`` entry through."""
    runner, _ = _make_runner(tmp_path, signal=-1, monkeypatch=monkeypatch)
    gateway = _run_process_pair(runner, monkeypatch, buy_ratio=0.55)
    assert [entry[1] for entry in gateway.entries] == ["sell"]


def test_open_position_sends_signal_card_with_plan_levels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live ``LONG`` entry emits a signal card carrying the plan's levels.

    The card must carry the symbol, side, entry, stop-loss, TP1 and the ATR
    derived trailing distance so the admin gets 1-tap copyable levels plus the
    Bybit deep link on every entry.
    """
    runner, _ = _make_runner(tmp_path, signal=1, monkeypatch=monkeypatch)
    _run_process_pair(runner, monkeypatch, buy_ratio=0.55)

    notifier = runner.notifier
    assert len(notifier.signal_cards) == 1  # type: ignore[attr-defined]
    card = notifier.signal_cards[0]  # type: ignore[attr-defined]
    assert card["symbol"] == _SYMBOL
    assert card["side"] == "LONG"
    assert card["entry_price"] == _LAST_BAR["close"]
    assert card["stop_loss"] == _LAST_BAR["close"] * 0.99
    assert card["tp1_price"] == _LAST_BAR["close"] * 1.01
    # Trailing distance mirrors the engine's ``1.2 * ATR`` ratchet.
    assert card["trail_distance"] == 1.2 * _LAST_BAR["atr_1h"]
