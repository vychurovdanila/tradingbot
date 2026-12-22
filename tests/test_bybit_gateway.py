"""Unit tests for :mod:`bot.app.exchange.bybit_gateway`.

The CCXT exchange is replaced with an ``AsyncMock`` so the suite never touches
the network: precision helpers are exercised against fixed :class:`MarketSpecs`
and order methods are checked for dry-run safety and live payload formatting.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from bot.app.core.live_config import LiveConfig
from bot.app.exchange import bybit_gateway
from bot.app.exchange.bybit_gateway import BybitGateway, MarketSpecs

pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestDeprecationWarning",
    "ignore::DeprecationWarning",
)

# Fixed BTC-like instrument rules shared by the precision tests.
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


def _make_gateway(dry_run: bool = True) -> BybitGateway:
    """Return a gateway whose CCXT exchange is a fully mocked ``AsyncMock``."""
    gateway = BybitGateway(_make_config(dry_run=dry_run))
    gateway.exchange = MagicMock(spec=bybit_gateway.ccxt_async.bybit)
    gateway.exchange.create_order = AsyncMock(return_value={"id": "live-order"})
    gateway.exchange.set_trading_stop = AsyncMock(return_value={"id": "live-stop"})
    gateway.exchange.fetch_order = AsyncMock(return_value={"id": "live-order", "filled": 0.0})
    gateway.exchange.cancel_order = AsyncMock(return_value={"id": "live-order"})
    gateway._specs = {
        "BTC/USDT:USDT": MarketSpecs(
            symbol="BTC/USDT:USDT",
            tick_size=BTC_TICK,
            step_size=BTC_STEP,
            min_qty=BTC_MIN_QTY,
        )
    }
    return gateway


# --- precision rounding ---------------------------------------------------


def test_round_price_to_tick() -> None:
    gateway = _make_gateway()
    assert gateway.round_price("BTC/USDT:USDT", 67890.44) == pytest.approx(67890.4)
    assert gateway.round_price("BTC/USDT:USDT", 67890.46) == pytest.approx(67890.5)


def test_round_qty_floors_to_step() -> None:
    gateway = _make_gateway()
    assert gateway.round_qty("BTC/USDT:USDT", 0.0129) == pytest.approx(0.012)


def test_round_qty_below_min_qty_returns_zero() -> None:
    gateway = _make_gateway()
    assert gateway.round_qty("BTC/USDT:USDT", 0.0009) == 0.0


def test_round_qty_keeps_value_at_min_qty() -> None:
    gateway = _make_gateway()
    assert gateway.round_qty("BTC/USDT:USDT", 0.001) == pytest.approx(0.001)


def test_round_helpers_require_loaded_specs() -> None:
    gateway = BybitGateway(_make_config())
    with pytest.raises(KeyError):
        gateway.round_price("ETH/USDT:USDT", 100.0)


# --- dry-run safety -------------------------------------------------------


@pytest.mark.asyncio
async def test_dry_run_entry_skips_exchange() -> None:
    gateway = _make_gateway(dry_run=True)
    result = await gateway.place_market_entry("BTC/USDT:USDT", "buy", 0.0129, 67000.0)
    assert result["dry_run"] is True
    assert result["amount"] == pytest.approx(0.012)
    gateway.exchange.create_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_dry_run_tp_and_close_skip_exchange() -> None:
    gateway = _make_gateway(dry_run=True)
    tp = await gateway.place_limit_tp("BTC/USDT:USDT", "sell", 0.012, 70000.0)
    close = await gateway.close_position_market("BTC/USDT:USDT", "sell", 0.012)
    assert tp["reduceOnly"] is True
    assert close["reduceOnly"] is True
    gateway.exchange.create_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_dry_run_modify_stop_skips_exchange() -> None:
    gateway = _make_gateway(dry_run=True)
    result = await gateway.modify_stop_loss("BTC/USDT:USDT", "buy", 67500.04)
    assert result["stopLoss"] == pytest.approx(67500.0)
    gateway.exchange.set_trading_stop.assert_not_awaited()


# --- live order payload formatting ---------------------------------------


@pytest.mark.asyncio
async def test_live_entry_formats_stop_loss() -> None:
    gateway = _make_gateway(dry_run=False)
    await gateway.place_market_entry("BTC/USDT:USDT", "buy", 0.0129, 67000.04)
    args, _ = gateway.exchange.create_order.call_args
    assert args[:4] == ("BTC/USDT:USDT", "market", "buy", 0.012)
    assert args[5]["stopLoss"] == {"triggerPrice": 67000.0}


@pytest.mark.asyncio
async def test_live_tp_is_reduce_only_limit() -> None:
    gateway = _make_gateway(dry_run=False)
    await gateway.place_limit_tp("BTC/USDT:USDT", "sell", 0.0129, 70000.06)
    args, _ = gateway.exchange.create_order.call_args
    assert args[:3] == ("BTC/USDT:USDT", "limit", "sell")
    assert args[3] == pytest.approx(0.012)
    assert args[4] == pytest.approx(70000.1)
    assert args[5]["reduceOnly"] is True


@pytest.mark.asyncio
async def test_live_close_is_reduce_only_market() -> None:
    gateway = _make_gateway(dry_run=False)
    await gateway.close_position_market("BTC/USDT:USDT", "sell", 0.0129)
    args, _ = gateway.exchange.create_order.call_args
    assert args[:3] == ("BTC/USDT:USDT", "market", "sell")
    assert args[3] == pytest.approx(0.012)
    assert args[5]["reduceOnly"] is True


@pytest.mark.asyncio
async def test_live_modify_stop_sends_params() -> None:
    gateway = _make_gateway(dry_run=False)
    await gateway.modify_stop_loss("BTC/USDT:USDT", "buy", 67500.04)
    args, kwargs = gateway.exchange.set_trading_stop.call_args
    assert args[0] == "BTC/USDT:USDT"
    assert kwargs["params"]["stopLoss"] == "67500.0"


# --- pullback limit entry (Strategy v5.0) ---------------------------------


@pytest.mark.asyncio
async def test_dry_run_pullback_entry_skips_exchange() -> None:
    gateway = _make_gateway(dry_run=True)
    result = await gateway.place_pullback_limit_entry(
        "BTC/USDT:USDT", "buy", 0.0129, 67000.04, 66000.0
    )
    assert result is not None
    assert result["dry_run"] is True
    assert result["amount"] == pytest.approx(0.012)
    assert result["price"] == pytest.approx(67000.0)
    assert result["filled"] == pytest.approx(0.012)
    gateway.exchange.create_order.assert_not_awaited()
    gateway.exchange.fetch_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_pullback_entry_places_gtc_limit_with_stop() -> None:
    gateway = _make_gateway(dry_run=False)
    gateway.exchange.fetch_order = AsyncMock(
        return_value={"id": "live-order", "filled": 0.012}
    )
    with patch.object(bybit_gateway.asyncio, "sleep", new=AsyncMock()):
        result = await gateway.place_pullback_limit_entry(
            "BTC/USDT:USDT", "buy", 0.0129, 67000.04, 66000.06
        )
    assert result is not None
    assert result["filled"] == pytest.approx(0.012)
    args, _ = gateway.exchange.create_order.call_args
    assert args[:3] == ("BTC/USDT:USDT", "limit", "buy")
    assert args[3] == pytest.approx(0.012)
    assert args[4] == pytest.approx(67000.0)
    assert args[5]["timeInForce"] == "GTC"
    assert args[5]["stopLoss"] == {"triggerPrice": 66000.1}
    gateway.exchange.cancel_order.assert_not_awaited()


@pytest.mark.asyncio
async def test_live_pullback_entry_timeout_cancels_and_returns_none() -> None:
    gateway = _make_gateway(dry_run=False)
    gateway.exchange.fetch_order = AsyncMock(
        return_value={"id": "live-order", "filled": 0.0}
    )
    with patch.object(bybit_gateway.asyncio, "sleep", new=AsyncMock()):
        result = await gateway.place_pullback_limit_entry(
            "BTC/USDT:USDT", "buy", 0.012, 67000.0, 66000.0, wait_seconds=5.0
        )
    assert result is None
    gateway.exchange.cancel_order.assert_awaited_once()
    cancel_args, _ = gateway.exchange.cancel_order.call_args
    assert cancel_args[0] == "live-order"
