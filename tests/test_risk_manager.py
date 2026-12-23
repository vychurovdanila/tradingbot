"""Unit tests for :mod:`bot.app.risk.manager`.

The exchange is never touched: :class:`BybitGateway` precision helpers are
exercised with a fixed :class:`MarketSpecs` table, mirroring the style of
``tests/test_bybit_gateway.py``. All risk logic (daily UTC kill-switch, open
position cap, fee-aware sizing) is verified in isolation.
"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any
from unittest.mock import MagicMock

import pytest

from bot.app.core.live_config import LiveConfig
from bot.app.exchange import bybit_gateway
from bot.app.exchange.bybit_gateway import BybitGateway, MarketSpecs
from bot.app.risk.manager import RiskManager, TradePlan

pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestDeprecationWarning",
    "ignore::DeprecationWarning",
)

SYMBOL = "BTC/USDT:USDT"

# Fixed BTC-like instrument rules shared by the precision-aware tests.
BTC_TICK = Decimal("0.1")
BTC_STEP = Decimal("0.001")
BTC_MIN_QTY = Decimal("0.001")


def _make_config(**overrides: Any) -> LiveConfig:
    """Build a ``LiveConfig`` with test secrets and optional overrides."""
    params: dict[str, Any] = {
        "_env_file": None,
        "bybit_api_key": "test-key",
        "bybit_api_secret": "test-secret",
        "telegram_bot_token": "test-token",
        "telegram_admin_id": 1,
    }
    params.update(overrides)
    return LiveConfig(**params)


def _make_gateway() -> BybitGateway:
    """Return a gateway whose CCXT exchange is a fully mocked ``MagicMock``."""
    gateway = BybitGateway(_make_config(dry_run=True))
    gateway.exchange = MagicMock(spec=bybit_gateway.ccxt_async.bybit)
    gateway._specs = {
        SYMBOL: MarketSpecs(
            symbol=SYMBOL,
            tick_size=BTC_TICK,
            step_size=BTC_STEP,
            min_qty=BTC_MIN_QTY,
        )
    }
    return gateway


def _utc(year: int, month: int, day: int, hour: int = 12, minute: int = 0) -> datetime:
    """Return a timezone-aware UTC datetime for the given wall-clock fields."""
    return datetime(year, month, day, hour, minute, tzinfo=UTC)


# --- daily UTC kill-switch ------------------------------------------------


def test_first_observation_sets_baseline() -> None:
    manager = RiskManager(_make_config())
    manager.update_equity(10_000.0, _utc(2026, 1, 1, 0, 0))
    assert manager.day_start_equity == pytest.approx(10_000.0)
    assert manager.current_utc_day == _utc(2026, 1, 1).date()
    assert manager.killed is False


def test_update_equity_keeps_baseline_within_same_day() -> None:
    manager = RiskManager(_make_config())
    manager.update_equity(10_000.0, _utc(2026, 1, 1, 1))
    manager.update_equity(10_200.0, _utc(2026, 1, 1, 20))
    assert manager.day_start_equity == pytest.approx(10_000.0)
    assert manager.killed is False


def test_utc_day_rollover_resets_baseline_and_rearms_kill_switch() -> None:
    manager = RiskManager(_make_config(daily_stop_pct=0.0375))
    manager.update_equity(10_000.0, _utc(2026, 1, 1, 10))
    # Trip the kill-switch inside day 1 (-5% breaches the pinned -3.75% limit).
    manager.update_equity(9_500.0, _utc(2026, 1, 1, 23))
    assert manager.killed is True

    # A new UTC day resets the opening equity and re-arms the kill-switch.
    manager.update_equity(9_500.0, _utc(2026, 1, 2, 0, 0))
    assert manager.current_utc_day == _utc(2026, 1, 2).date()
    assert manager.day_start_equity == pytest.approx(9_500.0)
    assert manager.killed is False


def test_daily_drawdown_at_threshold_trips_kill_switch() -> None:
    manager = RiskManager(_make_config(daily_stop_pct=0.0525))
    manager.update_equity(10_000.0, _utc(2026, 1, 1, 8))
    # Exactly -5.25% must trip the switch (<= comparison).
    manager.update_equity(9_475.0, _utc(2026, 1, 1, 9))
    assert manager.killed is True

    allowed, reason = manager.can_open_trade(open_positions_count=0)
    assert allowed is False
    assert reason  # non-empty Russian explanation
    assert "лимит" in reason.lower()


def test_drawdown_above_threshold_keeps_trading() -> None:
    manager = RiskManager(_make_config(daily_stop_pct=0.0525))
    manager.update_equity(10_000.0, _utc(2026, 1, 1, 8))
    # -3.0% stays inside the 5.25% budget.
    manager.update_equity(9_700.0, _utc(2026, 1, 1, 9))
    assert manager.killed is False
    allowed, reason = manager.can_open_trade(open_positions_count=0)
    assert allowed is True
    assert reason == ""


# --- trade admission ------------------------------------------------------


def test_can_open_trade_blocks_at_max_open_positions() -> None:
    manager = RiskManager(_make_config())  # max_open_positions == 3
    allowed, reason = manager.can_open_trade(open_positions_count=3)
    assert allowed is False
    assert "3" in reason


def test_can_open_trade_allows_below_max_open_positions() -> None:
    manager = RiskManager(_make_config())
    allowed, reason = manager.can_open_trade(open_positions_count=1)
    assert allowed is True
    assert reason == ""


def test_can_open_trade_blocks_when_paused() -> None:
    manager = RiskManager(_make_config())
    manager.paused = True
    allowed, reason = manager.can_open_trade(open_positions_count=0)
    assert allowed is False
    assert reason


def test_can_open_trade_killed_takes_precedence_over_paused() -> None:
    manager = RiskManager(_make_config())
    manager.paused = True
    manager.killed = True
    _, reason = manager.can_open_trade(open_positions_count=0)
    assert "лимит" in reason.lower()


# --- build_trade_plan: fee-aware sizing and 3x leverage cap ---------------


def _precise_gateway() -> BybitGateway:
    """Gateway with near-lossless precision so sizing math is exact."""
    gateway = BybitGateway(_make_config(dry_run=True))
    gateway.exchange = MagicMock(spec=bybit_gateway.ccxt_async.bybit)
    gateway._specs = {
        SYMBOL: MarketSpecs(
            symbol=SYMBOL,
            tick_size=Decimal("0.000001"),
            step_size=Decimal("0.000001"),
            min_qty=Decimal("0.000001"),
        )
    }
    return gateway


def test_build_trade_plan_fee_aware_sizing_long() -> None:
    config = _make_config()
    manager = RiskManager(config)
    gateway = _precise_gateway()

    entry, atr, equity = 100.0, 0.5, 10_000.0
    plan = manager.build_trade_plan(SYMBOL, 1, entry, atr, equity, gateway)

    assert plan is not None
    assert isinstance(plan, TradePlan)
    assert plan.side == "LONG"

    # v5.0 pullback limit entry sits 0.20 * atr below the signal close.
    limit_entry = entry - 0.20 * atr
    assert plan.entry_price == pytest.approx(limit_entry, rel=1e-6)

    # stop_dist = max(0.008, 2.5*0.5/99.9); effective = stop_dist + 2*0.00055.
    stop_dist_pct = max(0.008, 2.5 * atr / limit_entry)
    effective_stop_pct = stop_dist_pct + 2.0 * config.fee_slippage_per_side
    size_usd = min(
        equity * config.risk_per_trade / effective_stop_pct,
        equity * config.max_leverage,
    )
    expected_qty = size_usd / limit_entry

    assert plan.qty == pytest.approx(expected_qty, rel=1e-4)
    assert plan.tp1_qty == pytest.approx(expected_qty * 0.5, rel=1e-4)
    assert plan.stop_loss == pytest.approx(limit_entry * (1.0 - stop_dist_pct), rel=1e-4)
    assert plan.tp1_price == pytest.approx(limit_entry + 4.5 * atr, rel=1e-4)
    assert plan.atr_1h == pytest.approx(atr)


def test_build_trade_plan_respects_max_leverage_cap() -> None:
    config = _make_config()
    manager = RiskManager(config)
    gateway = _precise_gateway()

    # Tiny stop distance tightens the risk budget, but the cap must dominate.
    entry, atr, equity = 100.0, 0.1, 10_000.0
    plan = manager.build_trade_plan(SYMBOL, 1, entry, atr, equity, gateway)

    assert plan is not None
    limit_entry = entry - 0.20 * atr
    leverage_cap_qty = equity * config.max_leverage / limit_entry
    assert plan.qty <= leverage_cap_qty + 1e-6


def test_build_trade_plan_short_directions() -> None:
    manager = RiskManager(_make_config())
    gateway = _precise_gateway()

    entry, atr = 200.0, 4.0
    plan = manager.build_trade_plan(SYMBOL, -1, entry, atr, 10_000.0, gateway)

    assert plan is not None
    assert plan.side == "SHORT"
    # SHORT pullback limit sits 0.20 * atr *above* the signal close.
    limit_entry = entry + 0.20 * atr
    assert plan.entry_price == pytest.approx(limit_entry, rel=1e-6)
    stop_dist_pct = max(0.008, 2.5 * atr / limit_entry)
    assert plan.stop_loss == pytest.approx(limit_entry * (1.0 + stop_dist_pct), rel=1e-4)
    assert plan.tp1_price == pytest.approx(limit_entry - 4.5 * atr, rel=1e-4)


def test_build_trade_plan_flat_signal_returns_none() -> None:
    manager = RiskManager(_make_config())
    gateway = _precise_gateway()
    assert manager.build_trade_plan(SYMBOL, 0, 100.0, 0.5, 10_000.0, gateway) is None


def test_build_trade_plan_min_stop_floor() -> None:
    manager = RiskManager(_make_config())
    gateway = _precise_gateway()
    # 2*atr/limit_entry = 0.0002 < 0.008 floor, so the 0.8% minimum must apply.
    entry, atr = 100.0, 0.01
    plan = manager.build_trade_plan(SYMBOL, 1, entry, atr, 10_000.0, gateway)
    assert plan is not None
    limit_entry = entry - 0.20 * atr
    assert plan.stop_loss == pytest.approx(limit_entry * (1.0 - 0.008), rel=1e-4)


# --- build_trade_plan: gateway precision integration ----------------------


def test_build_trade_plan_uses_gateway_rounding() -> None:
    manager = RiskManager(_make_config())
    gateway = _make_gateway()  # BTC tick/step

    entry, atr = 60000.0, 300.0
    plan = manager.build_trade_plan(SYMBOL, 1, entry, atr, 10_000.0, gateway)

    assert plan is not None
    # v5.0 pullback limit entry: 60000 - 0.20 * 300 = 59940.0 (exact tick).
    assert plan.entry_price == pytest.approx(59940.0)
    # v5.0 risk 1.75%: fee-aware notional = 10000*0.0175/(stop+0.0011); qty
    # floored to 0.001-step, TP1 to half of it.
    assert plan.qty == pytest.approx(0.214)
    assert plan.tp1_qty == pytest.approx(0.107)
    assert plan.stop_loss == pytest.approx(59190.0)
    assert plan.tp1_price == pytest.approx(61290.0)
    # All returned values must be exact multiples of the instrument step/tick.
    assert plan.qty == round(plan.qty, 3)
    assert plan.stop_loss == round(plan.stop_loss, 1)


def test_build_trade_plan_none_when_qty_below_min() -> None:
    manager = RiskManager(_make_config())
    gateway = _make_gateway()

    # Equity far too small to survive the step/min-qty floor.
    plan = manager.build_trade_plan(SYMBOL, 1, 60000.0, 300.0, 1.0, gateway)
    assert plan is None
