"""Async Bybit (CCXT) exchange gateway for the live Strategy v5.0 bot.

Wraps ``ccxt.async_support.bybit`` and exposes the minimal surface the live
engine needs: instrument precision helpers, OHLCV/flow frame assembly for
:func:`bot.backtest.signals.compute_indicators`, account equity lookup and the
order lifecycle (pullback limit entry, take-profit, stop move, market close).

All order methods honour :attr:`bot.app.core.live_config.LiveConfig.dry_run`:
when ``True`` no request ever reaches the exchange and a simulated order dict is
returned instead, so the whole pipeline can be exercised safely.
"""

from __future__ import annotations

import asyncio
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal
from typing import Any, Final

import ccxt.async_support as ccxt_async
import pandas as pd
from loguru import logger
from pydantic import BaseModel, ConfigDict, Field

from bot.app.core.live_config import LiveConfig

__all__ = ["BybitGateway", "MarketSpecs"]

# OHLCV columns returned by ``ccxt.fetch_ohlcv`` (unix ms + OHLCV).
_OHLCV_COLUMNS: Final[tuple[str, ...]] = (
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
)

# Timeframe labels used by the strategy filters.
_TIMEFRAME_5M: Final[str] = "5m"
_TIMEFRAME_15M: Final[str] = "15m"

# Reduction-quantum sentinel used when flooring a quantity to ``step_size``.
_ZERO: Final[Decimal] = Decimal(0)

# Strategy v5.0 pullback limit entry: polling cadence and default fill window.
_PULLBACK_POLL_SECONDS: Final[float] = 2.5
_PULLBACK_WAIT_SECONDS: Final[float] = 25.0


class MarketSpecs(BaseModel):
    """Per-instrument trading rules needed for order sizing.

    All fields are :class:`~decimal.Decimal` so precision is preserved exactly
    when rounding prices and quantities before an order is submitted.
    """

    model_config = ConfigDict(extra="ignore")

    symbol: str = Field(min_length=1, description="CCXT unified symbol.")
    tick_size: Decimal = Field(gt=0, description="Minimum price increment.")
    step_size: Decimal = Field(gt=0, description="Minimum quantity increment.")
    min_qty: Decimal = Field(gt=0, description="Minimum tradeable quantity.")


def _to_decimal(value: Any) -> Decimal:
    """Return ``value`` as a :class:`~decimal.Decimal` via its string form.

    Going through ``str`` avoids the binary-float artefacts of
    ``Decimal(float)`` (e.g. ``0.1`` stays exactly ``0.1``).
    """
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


class BybitGateway:
    """Thin async wrapper around ``ccxt.async_support.bybit`` (USDT swaps).

    The gateway configures CCXT for linear perpetual swaps with rate limiting
    enabled and sandbox mode toggled from :attr:`LiveConfig.testnet`. Market
    metadata is fetched lazily by :meth:`load_specs` and cached per symbol.
    """

    def __init__(self, config: LiveConfig) -> None:
        self.config = config
        self._specs: dict[str, MarketSpecs] = {}
        self.exchange = ccxt_async.bybit(
            {
                "apiKey": config.bybit_api_key,
                "secret": config.bybit_api_secret,
                "defaultType": "swap",
                "enableRateLimit": True,
                "options": {
                    "defaultType": "swap",
                    # The demo-trading account does not expose the full
                    # ``/v5/asset/coin/query-info`` currency catalog, so
                    # ``load_markets`` must not try to fetch it.
                    "fetchCurrencies": False,
                },
            }
        )
        self.exchange.set_sandbox_mode(config.testnet)
        if config.demo_trading:
            # Bybit demo trading is a distinct host from the testnet. CCXT
            # models it natively, so flip the demo-trading flag instead of
            # hand-patching ``urls["api"]`` (which ignored other API hosts).
            self.exchange.enable_demo_trading(True)

    # --- lifecycle -------------------------------------------------------
    async def close(self) -> None:
        """Close the underlying CCXT session and release its HTTP client."""
        await self.exchange.close()

    # --- instrument metadata --------------------------------------------
    async def load_specs(self) -> dict[str, MarketSpecs]:
        """Load ``markets`` and cache :class:`MarketSpecs` for each config pair.

        Returns the cached mapping keyed by CCXT unified symbol. Pairs that the
        exchange does not list are skipped with a warning so a single delisted
        market cannot abort startup.
        """
        markets = await self.exchange.load_markets()
        specs: dict[str, MarketSpecs] = {}
        for symbol in self.config.pairs:
            market = markets.get(symbol)
            if market is None:
                logger.warning("bybit: market not listed, skipping {}", symbol)
                continue
            precision = market.get("precision") or {}
            limits = market.get("limits") or {}
            amount_limits = limits.get("amount") or {}
            specs[symbol] = MarketSpecs(
                symbol=symbol,
                tick_size=_to_decimal(
                    precision.get("price") or market.get("tickSize") or "0.01"
                ),
                step_size=_to_decimal(
                    precision.get("amount") or market.get("stepSize") or "0.001"
                ),
                min_qty=_to_decimal(
                    amount_limits.get("min") or market.get("minQty") or "0.001"
                ),
            )
        self._specs = specs
        return specs

    def _spec(self, symbol: str) -> MarketSpecs:
        """Return cached specs for ``symbol`` (raises if :meth:`load_specs` ran)."""
        try:
            return self._specs[symbol]
        except KeyError as exc:  # pragma: no cover - defensive guard
            raise KeyError(
                f"no market specs for {symbol!r}; call load_specs() first"
            ) from exc

    def round_price(self, symbol: str, price: float) -> float:
        """Round ``price`` to the instrument ``tick_size`` (nearest tick)."""
        tick = self._spec(symbol).tick_size
        quantized = (_to_decimal(price) / tick).quantize(
            Decimal(1), rounding=ROUND_HALF_UP
        ) * tick
        return float(quantized)

    def round_qty(self, symbol: str, qty: float) -> float:
        """Floor ``qty`` to ``step_size``; return ``0.0`` if below ``min_qty``.

        A return of ``0.0`` signals "too small to trade" so the caller can skip
        the order instead of sending a quantity the exchange would reject.
        """
        spec = self._spec(symbol)
        floored = (_to_decimal(qty) / spec.step_size).quantize(
            _ZERO, rounding=ROUND_FLOOR
        ) * spec.step_size
        if floored < spec.min_qty or floored <= _ZERO:
            return 0.0
        return float(floored)

    # --- market data -----------------------------------------------------
    async def _fetch_ohlcv_frame(
        self, symbol: str, timeframe: str, limit: int
    ) -> pd.DataFrame:
        """Fetch ``limit`` candles for ``timeframe`` as an OHLCV DataFrame."""
        rows = await self.exchange.fetch_ohlcv(
            symbol, timeframe=timeframe, limit=limit
        )
        frame = pd.DataFrame(rows, columns=list(_OHLCV_COLUMNS))
        frame["timestamp"] = frame["timestamp"].astype("int64")
        return frame

    async def fetch_market_frames(
        self,
        symbol: str,
        limit_15m: int = 250,
        limit_5m: int = 100,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return ``(df_5m, df_15m)`` frames ready for ``compute_indicators``.

        The ``15m`` frame carries OHLCV; the ``5m`` frame carries the latest
        ``open_interest`` and ``funding_rate`` observations stamped on their own
        candle timestamps. Both frames expose integer millisecond ``timestamp``
        columns so :func:`bot.backtest.signals.compute_indicators` can resample
        and as-of merge them without timestamps drifting.
        """
        df_15m = await self._fetch_ohlcv_frame(symbol, _TIMEFRAME_15M, limit_15m)
        df_5m = await self._fetch_ohlcv_frame(symbol, _TIMEFRAME_5M, limit_5m)

        oi_row = await self.exchange.fetch_open_interest(symbol)
        funding_row = await self.exchange.fetch_funding_rate(symbol)

        oi_ts = int(oi_row.get("timestamp") or df_5m["timestamp"].iloc[-1])
        funding_ts = int(funding_row.get("timestamp") or df_5m["timestamp"].iloc[-1])
        oi_value = oi_row.get("openInterestAmount")
        if oi_value is None:
            oi_value = oi_row.get("openInterestValue")

        flow = pd.DataFrame(
            {
                "timestamp": [oi_ts, funding_ts],
                "open_interest": [oi_value, None],
                "funding_rate": [None, funding_row.get("fundingRate")],
            }
        )
        df_5m = df_5m.merge(flow, on="timestamp", how="outer").sort_values("timestamp")
        df_5m = df_5m.reset_index(drop=True)
        return df_5m, df_15m

    async def get_equity_usdt(self) -> float:
        """Return the Unified Trading Account USDT equity in USDT.

        Prefers the free balance, falling back to the total balance, and returns
        ``0.0`` when the account holds no USDT.
        """
        balance = await self.exchange.fetch_balance()
        usdt = balance.get("USDT") or {}
        free = usdt.get("free")
        total = usdt.get("total")
        if free:
            return float(free)
        if total:
            return float(total)
        return 0.0

    # --- order lifecycle -------------------------------------------------
    async def place_market_entry(
        self, symbol: str, side: str, qty: float, stop_loss: float
    ) -> dict[str, Any]:
        """Open a position with a market order carrying an exchange stop-loss.

        When :attr:`LiveConfig.dry_run` is ``True`` the order is only logged and
        a synthetic acknowledgement dict is returned.
        """
        rounded_qty = self.round_qty(symbol, qty)
        rounded_stop = self.round_price(symbol, stop_loss)
        params: dict[str, Any] = {"stopLoss": {"triggerPrice": rounded_stop}}
        if self.config.dry_run:
            logger.info(
                "DRY_RUN entry {} {} qty={} stopLoss={}",
                symbol,
                side,
                rounded_qty,
                rounded_stop,
            )
            return {
                "id": "dry-run-entry",
                "symbol": symbol,
                "side": side,
                "amount": rounded_qty,
                "stopLoss": rounded_stop,
                "dry_run": True,
            }
        return await self.exchange.create_order(
            symbol, "market", side, rounded_qty, None, params
        )

    async def place_pullback_limit_entry(
        self,
        symbol: str,
        side: str,
        qty: float,
        limit_price: float,
        stop_loss: float,
        wait_seconds: float = _PULLBACK_WAIT_SECONDS,
    ) -> dict[str, Any] | None:
        """Open a position with a Strategy v5.0 pullback limit entry.

        Places a ``GTC`` limit order carrying an exchange stop-loss and waits up
        to ``wait_seconds`` for it to fill, polling :meth:`fetch_order` every
        :data:`_PULLBACK_POLL_SECONDS`. Returns the filled order dict when the
        order has any filled quantity; if it is still unfilled once the window
        elapses the order is cancelled and ``None`` is returned, so the bot never
        leaves an orphaned resting limit order behind.

        When :attr:`LiveConfig.dry_run` is ``True`` no request is sent: the
        simulated pullback fill is logged and a synthetic filled dict returned.
        """
        rounded_qty = self.round_qty(symbol, qty)
        rounded_price = self.round_price(symbol, limit_price)
        rounded_stop = self.round_price(symbol, stop_loss)
        params: dict[str, Any] = {
            "timeInForce": "GTC",
            "stopLoss": {"triggerPrice": rounded_stop},
        }
        if self.config.dry_run:
            logger.info(
                "DRY_RUN pullback limit entry {} {} qty={} limit={} stopLoss={}",
                symbol,
                side,
                rounded_qty,
                rounded_price,
                rounded_stop,
            )
            return {
                "id": "dry-run-pullback-entry",
                "symbol": symbol,
                "side": side,
                "amount": rounded_qty,
                "price": rounded_price,
                "filled": rounded_qty,
                "stopLoss": rounded_stop,
                "status": "closed",
                "dry_run": True,
            }

        order = await self.exchange.create_order(
            symbol, "limit", side, rounded_qty, rounded_price, params
        )
        order_id = order.get("id")
        if not order_id:
            return None

        elapsed = 0.0
        while elapsed < wait_seconds:
            await asyncio.sleep(_PULLBACK_POLL_SECONDS)
            elapsed += _PULLBACK_POLL_SECONDS
            current = await self.exchange.fetch_order(order_id, symbol)
            filled = float(current.get("filled") or 0.0)
            if filled > 0.0:
                return current

        logger.info(
            "pullback limit entry {} unfilled after {}s; cancelling {}",
            symbol,
            wait_seconds,
            order_id,
        )
        await self.exchange.cancel_order(order_id, symbol)
        return None

    async def place_limit_tp(
        self, symbol: str, side: str, qty: float, price: float
    ) -> dict[str, Any]:
        """Place a ``reduceOnly`` limit take-profit order.

        When :attr:`LiveConfig.dry_run` is ``True`` no request is sent.
        """
        rounded_qty = self.round_qty(symbol, qty)
        rounded_price = self.round_price(symbol, price)
        params: dict[str, Any] = {"reduceOnly": True}
        if self.config.dry_run:
            logger.info(
                "DRY_RUN limit TP {} {} qty={} price={}",
                symbol,
                side,
                rounded_qty,
                rounded_price,
            )
            return {
                "id": "dry-run-tp",
                "symbol": symbol,
                "side": side,
                "amount": rounded_qty,
                "price": rounded_price,
                "reduceOnly": True,
                "dry_run": True,
            }
        return await self.exchange.create_order(
            symbol, "limit", side, rounded_qty, rounded_price, params
        )

    async def modify_stop_loss(
        self, symbol: str, side: str, new_stop_loss: float
    ) -> dict[str, Any]:
        """Move the position's exchange stop-loss to ``new_stop_loss``.

        Sends Bybit's ``set_trading_stop`` parameters with the new trigger price.
        Honours :attr:`LiveConfig.dry_run`.
        """
        rounded_stop = self.round_price(symbol, new_stop_loss)
        params: dict[str, Any] = {
            "triggerBy": "LastPrice",
            "tpslMode": "Full",
            "stopLoss": str(rounded_stop),
        }
        if self.config.dry_run:
            logger.info(
                "DRY_RUN modify stop {} {} new_stop={}",
                symbol,
                side,
                rounded_stop,
            )
            return {
                "id": "dry-run-modify-stop",
                "symbol": symbol,
                "side": side,
                "stopLoss": rounded_stop,
                "params": params,
                "dry_run": True,
            }
        return await self.exchange.set_trading_stop(symbol, params=params)

    async def close_position_market(
        self, symbol: str, side: str, qty: float
    ) -> dict[str, Any]:
        """Close the remaining position with a ``reduceOnly`` market order.

        ``side`` is the *closing* order side (opposite of the position side).
        Honours :attr:`LiveConfig.dry_run`.
        """
        rounded_qty = self.round_qty(symbol, qty)
        params: dict[str, Any] = {"reduceOnly": True}
        if self.config.dry_run:
            logger.info(
                "DRY_RUN close {} {} qty={}",
                symbol,
                side,
                rounded_qty,
            )
            return {
                "id": "dry-run-close",
                "symbol": symbol,
                "side": side,
                "amount": rounded_qty,
                "reduceOnly": True,
                "dry_run": True,
            }
        return await self.exchange.create_order(
            symbol, "market", side, rounded_qty, None, params
        )
