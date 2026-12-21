"""Async Bybit v5 historical data loader for backtesting.

Fetches public REST market data (klines, open interest and funding rate
history) from the Bybit v5 API and persists the OHLCV series as UTF-8 CSV
files under :attr:`bot.app.core.backtest_config.BacktestConfig.data_dir`.

The loader relies only on ``aiohttp`` and the standard library, so it can run
standalone (CI, docker cron, CLI) without pulling in ``ccxt``.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final, Self

import aiohttp
import pandas as pd
from loguru import logger

from bot.app.core.backtest_config import BacktestConfig

__all__ = [
    "BASE_URL", "KLINE_INTERVALS", "BybitDataLoader", "Candle",
    "KlineRequest", "normalize_symbol", "parse_args", "run_cli",
]

BASE_URL: Final[str] = "https://api.bybit.com"

# Intervals supported by the backtest (Bybit ``kline`` interval values).
KLINE_INTERVALS: Final[dict[str, str]] = {"5m": "5", "15m": "15"}

# Bybit caps a single public kline page at 1000 candles and OI/funding at 200.
PAGE_LIMIT: Final[int] = 1000
SMALL_PAGE_LIMIT: Final[int] = 200

# Seconds to sleep between paginated requests to stay within public limits.
REQUEST_PAUSE_SECONDS: Final[float] = 0.15

# Retry policy for transient network / rate-limit failures.
MAX_ATTEMPTS: Final[int] = 5
RETRY_BACKOFF_SECONDS: Final[float] = 1.0

# Kline column order as returned by ``GET /v5/market/kline``.
CSV_HEADER: Final[tuple[str, ...]] = (
    "timestamp", "open", "high", "low", "close", "volume", "turnover",
)

# Mapping from the backtest interval label to Bybit ``intervalTime``.
OI_INTERVALS: Final[dict[str, str]] = {"5m": "5min", "15m": "15min"}


def normalize_symbol(symbol: str) -> str:
    """Convert ``BTC/USDT:USDT`` (CCXT) into Bybit's ``BTCUSDT`` notation.

    Raises:
        ValueError: If the symbol cannot be mapped to a base/quote pair.
    """
    cleaned = symbol.strip().upper()
    if "/" not in cleaned:
        if not cleaned:
            raise ValueError("symbol must not be empty")
        return cleaned

    base, _, quote_part = cleaned.partition("/")
    quote = quote_part.split(":")[0]  # strip CCXT settle suffix (``:USDT``)
    if not base or not quote:
        raise ValueError(f"cannot normalize symbol: {symbol!r}")
    return f"{base}{quote}"


def _to_millis(moment: datetime) -> int:
    """Return epoch milliseconds for a (possibly naive) datetime."""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return int(moment.timestamp() * 1000)


def _merge_asof(
    left: pd.DataFrame, right: pd.DataFrame, value_column: str
) -> pd.DataFrame:
    """Left-merge ``right``'s ``value_column`` onto ``left`` on ``timestamp``.

    Backwards ``merge_asof`` propagates the latest known ``value_column`` at or
    before each ``left`` timestamp, so every row stays populated without any
    look-ahead. A no-op when ``right`` is empty (the column is then absent, which
    the signal layer treats with a safe default).
    """
    if right.empty:
        return left

    merged = pd.merge_asof(
        left.sort_values("timestamp"),
        right.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
    )
    merged.index = left.index
    return merged


@dataclass(slots=True, frozen=True)
class KlineRequest:
    """Immutable description of a kline download job."""

    interval_label: str
    interval: str
    window_start: datetime
    window_end: datetime


@dataclass(slots=True)
class Candle:
    """A single OHLCV candle row."""

    timestamp: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float

    def as_row(self) -> list[str]:
        """Render the candle as CSV-ready string fields."""
        return [
            str(self.timestamp),
            f"{self.open}", f"{self.high}", f"{self.low}", f"{self.close}",
            f"{self.volume}", f"{self.turnover}",
        ]


class BybitDataLoader:
    """Asynchronous Bybit v5 market data downloader.

    Paginates backwards in time via each endpoint's ``end``/``startTime``
    cursor, applies light rate-limit pauses and retries transient failures.

    Args:
        config: Runtime backtest configuration providing ``data_dir``.
        base_url: Overridable API host (useful for tests / testnet).
        session: Optional pre-built ``aiohttp.ClientSession``; when omitted a
            session is created on demand inside the async context manager.
    """

    def __init__(
        self,
        config: BacktestConfig,
        *,
        base_url: str = BASE_URL,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._config = config
        self._base_url = base_url.rstrip("/")
        self._session = session
        self._owns_session = session is None

    # -- async context manager --------------------------------------------
    async def __aenter__(self) -> Self:
        if self._session is None:
            timeout = aiohttp.ClientTimeout(total=30)
            self._session = aiohttp.ClientSession(timeout=timeout)
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """Close the underlying session if the loader owns it."""
        if self._session is not None and self._owns_session:
            await self._session.close()
            self._session = None

    # -- low level HTTP ----------------------------------------------------
    async def _request(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        """GET ``endpoint`` with retries; return the parsed Bybit payload.

        Retries transient network errors and HTTP 429 with linear backoff.
        Raises ``RuntimeError`` when all attempts fail or ``retCode != 0``.
        """
        if self._session is None:
            raise RuntimeError("loader must be used within an async context manager")

        url = f"{self._base_url}{endpoint}"
        last_error: str = "unknown error"

        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                async with self._session.get(url, params=params) as response:
                    if response.status == 429:
                        last_error = "rate limited (HTTP 429)"
                        raise aiohttp.ClientError(last_error)
                    response.raise_for_status()
                    payload: dict[str, Any] = await response.json()
            except (aiohttp.ClientError, TimeoutError) as exc:
                last_error = str(exc)
                logger.warning(
                    "request to {} failed (attempt {}/{}): {}",
                    endpoint, attempt, MAX_ATTEMPTS, last_error,
                )
                if attempt < MAX_ATTEMPTS:
                    await asyncio.sleep(RETRY_BACKOFF_SECONDS * attempt)
                continue

            if payload.get("retCode") != 0:
                raise RuntimeError(
                    f"Bybit API error on {endpoint}: "
                    f"{payload.get('retCode')} {payload.get('retMsg')}"
                )
            return payload

        raise RuntimeError(f"Bybit request to {endpoint} failed: {last_error}")

    # -- public fetchers ---------------------------------------------------
    async def fetch_klines(self, symbol: str, request: KlineRequest) -> list[Candle]:
        """Fetch candles for ``request``, paginating backwards from the end.

        Returns candles sorted ascending by timestamp with duplicates removed.
        """
        cursor_ms = _to_millis(request.window_end)
        floor_ms = _to_millis(request.window_start)
        collected: dict[int, Candle] = {}

        while cursor_ms >= floor_ms:
            params: dict[str, Any] = {
                "category": "linear", "symbol": symbol, "interval": request.interval,
                "end": cursor_ms, "limit": PAGE_LIMIT,
            }
            payload = await self._request("/v5/market/kline", params)
            raw_rows: list[list[str]] = payload.get("result", {}).get("list", [])
            if not raw_rows:
                break

            page_timestamps = [int(row[0]) for row in raw_rows]
            for row in raw_rows:
                candle = Candle(
                    timestamp=int(row[0]), open=float(row[1]), high=float(row[2]),
                    low=float(row[3]), close=float(row[4]), volume=float(row[5]),
                    turnover=float(row[6]),
                )
                if candle.timestamp >= floor_ms:
                    collected[candle.timestamp] = candle

            oldest_ms = min(page_timestamps)
            if oldest_ms <= floor_ms or len(raw_rows) < PAGE_LIMIT:
                break
            cursor_ms = oldest_ms - 1
            await asyncio.sleep(REQUEST_PAUSE_SECONDS)

        return [collected[ts] for ts in sorted(collected)]

    async def fetch_open_interest(
        self, symbol: str, request: KlineRequest
    ) -> list[dict[str, Any]]:
        """Fetch open interest history; returns records sorted ascending."""
        return await self._paginate_records(
            "/v5/market/open-interest", symbol, request, key="timestamp",
            extra_params={"intervalTime": OI_INTERVALS.get(request.interval_label, "5min")},
        )

    async def fetch_funding_history(
        self, symbol: str, request: KlineRequest
    ) -> list[dict[str, Any]]:
        """Fetch funding rate history; returns records sorted ascending."""
        return await self._paginate_records(
            "/v5/market/funding/history", symbol, request,
            key="fundingRateTimestamp",
        )

    async def _paginate_records(
        self,
        endpoint: str,
        symbol: str,
        request: KlineRequest,
        *,
        key: str,
        extra_params: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Backwards-paginate an object-list endpoint and de-duplicate rows.

        ``key`` names the millisecond-timestamp field; ``extra_params`` adds
        query parameters such as ``intervalTime``. Returns rows sorted
        ascending by that timestamp field.
        """
        cursor_ms = _to_millis(request.window_end)
        floor_ms = _to_millis(request.window_start)
        collected: dict[int, dict[str, Any]] = {}

        while cursor_ms >= floor_ms:
            params: dict[str, Any] = {
                "category": "linear", "symbol": symbol, "startTime": floor_ms,
                "endTime": cursor_ms, "limit": SMALL_PAGE_LIMIT,
            }
            if extra_params:
                params.update(extra_params)
            payload = await self._request(endpoint, params)
            raw_rows: list[dict[str, Any]] = payload.get("result", {}).get("list", [])
            if not raw_rows:
                break

            for row in raw_rows:
                collected[int(row[key])] = row

            oldest_ms = min(int(row[key]) for row in raw_rows)
            if oldest_ms <= floor_ms or len(raw_rows) < SMALL_PAGE_LIMIT:
                break
            cursor_ms = oldest_ms - 1
            await asyncio.sleep(REQUEST_PAUSE_SECONDS)

        return [collected[ts] for ts in sorted(collected)]

    # -- persistence -------------------------------------------------------
    def _csv_path(self, symbol: str, interval_label: str) -> Path:
        """Return the target CSV path for a symbol/interval pair."""
        data_dir = Path(self._config.data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        return data_dir / f"{symbol}_{interval_label}.csv"

    def save_klines(
        self, symbol: str, interval_label: str, candles: list[Candle]
    ) -> Path:
        """Write candles to ``{symbol}_{interval_label}.csv`` (UTF-8, LF).

        Returns the path of the written CSV file.
        """
        frame = pd.DataFrame(
            [
                {
                    "timestamp": candle.timestamp, "open": candle.open,
                    "high": candle.high, "low": candle.low, "close": candle.close,
                    "volume": candle.volume, "turnover": candle.turnover,
                }
                for candle in candles
            ],
            columns=list(CSV_HEADER),
        )
        return self._save_frame(symbol, interval_label, frame)

    def _save_frame(
        self, symbol: str, interval_label: str, frame: pd.DataFrame
    ) -> Path:
        """Write ``frame`` to ``{symbol}_{interval_label}.csv`` (UTF-8, LF)."""
        path = self._csv_path(symbol, interval_label)
        frame.to_csv(path, index=False, encoding="utf-8", lineterminator="\n")
        logger.info("saved {} candles -> {}", len(frame), path)
        return path

    # -- orchestration -----------------------------------------------------
    async def download(
        self,
        symbol: str,
        *,
        days: int = 180,
        now: datetime | None = None,
    ) -> dict[str, Path]:
        """Download klines (5m & 15m) plus OI/funding and persist kline CSVs.

        Returns a mapping of interval label to the written CSV path. Raises
        ``ValueError`` when ``days`` is not positive.
        """
        if days <= 0:
            raise ValueError("days must be a positive integer")

        contract = normalize_symbol(symbol)
        window_end = now or datetime.now(tz=UTC)
        window_start = window_end - timedelta(days=days)

        logger.info(
            "downloading {} ({} days) from {} to {}",
            contract, days, window_start.isoformat(), window_end.isoformat(),
        )

        written: dict[str, Path] = {}
        for label, interval in KLINE_INTERVALS.items():
            request = KlineRequest(label, interval, window_start, window_end)
            candles = await self.fetch_klines(contract, request)
            frame = self._candles_to_frame(candles)

            if label == "5m":
                # Enrich the 5m frame with OI and funding rate, left-merged on
                # timestamp so every candle keeps a value (no look-ahead).
                oi_frame = await self._open_interest_frame(contract, request)
                funding_frame = await self._funding_frame(contract, request)
                frame = _merge_asof(frame, oi_frame, "open_interest")
                frame = _merge_asof(frame, funding_frame, "funding_rate")
            else:
                await self.fetch_open_interest(contract, request)
                await self.fetch_funding_history(contract, request)

            written[label] = self._save_frame(contract, label, frame)

        return written

    @staticmethod
    def _candles_to_frame(candles: list[Candle]) -> pd.DataFrame:
        """Convert ``candles`` into a ``timestamp``-first DataFrame."""
        return pd.DataFrame(
            [
                {
                    "timestamp": candle.timestamp, "open": candle.open,
                    "high": candle.high, "low": candle.low, "close": candle.close,
                    "volume": candle.volume, "turnover": candle.turnover,
                }
                for candle in candles
            ],
            columns=list(CSV_HEADER),
        )

    async def _open_interest_frame(
        self, symbol: str, request: KlineRequest
    ) -> pd.DataFrame:
        """Return an ``open_interest`` series from the OI history endpoint."""
        records = await self.fetch_open_interest(symbol, request)
        return pd.DataFrame(
            {
                "timestamp": [int(rec["timestamp"]) for rec in records],
                "open_interest": [float(rec["openInterest"]) for rec in records],
            }
        )

    async def _funding_frame(
        self, symbol: str, request: KlineRequest
    ) -> pd.DataFrame:
        """Return a ``funding_rate`` series from the funding history endpoint."""
        records = await self.fetch_funding_history(symbol, request)
        return pd.DataFrame(
            {
                "timestamp": [int(rec["fundingRateTimestamp"]) for rec in records],
                "funding_rate": [float(rec["fundingRate"]) for rec in records],
            }
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the standalone data loader."""
    parser = argparse.ArgumentParser(
        description="Download Bybit v5 historical data for backtesting."
    )
    parser.add_argument(
        "--symbol", default="BTC/USDT:USDT",
        help="Trading pair, e.g. BTC/USDT:USDT (default: %(default)s).",
    )
    parser.add_argument(
        "--days", type=int, default=180,
        help="Look-back window in days (default: %(default)s).",
    )
    parser.add_argument(
        "--data-dir", default=None,
        help="Override BACKTEST_DATA_DIR output directory.",
    )
    return parser.parse_args(argv)


async def _run(symbol: str, days: int, data_dir: str | None) -> dict[str, Path]:
    """Execute a single download run using a fresh config instance."""
    config = BacktestConfig(_env_file=None, data_dir=data_dir or "data/raw")
    async with BybitDataLoader(config) as loader:
        return await loader.download(symbol, days=days)


def run_cli(argv: list[str] | None = None) -> int:
    """Entry point for the standalone data loader CLI; returns exit code."""
    args = parse_args(argv)
    written = asyncio.run(_run(args.symbol, args.days, args.data_dir))
    for label, path in written.items():
        logger.info("{}: {}", label, path)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI wiring
    raise SystemExit(run_cli())


