"""Unit tests for :mod:`bot.backtest.data_loader` (Bybit v5 async loader)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Self

import pytest

from bot.app.core.backtest_config import BacktestConfig
from bot.backtest import data_loader
from bot.backtest.data_loader import (
    KLINE_INTERVALS,
    BybitDataLoader,
    KlineRequest,
    normalize_symbol,
)

# Fixed window end shared by the helpers below (a real epoch-ms timestamp).
WINDOW_END_MS = 1_700_000_000_000

# The project has no pytest.ini yet; silence the pytest-asyncio loop-scope
# notice so the async suite runs quietly in strict mode.
pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestDeprecationWarning",
    "ignore::DeprecationWarning",
)

# --- test doubles ---------------------------------------------------------


class FakeResponse:
    """Minimal async-context-manager stand-in for an ``aiohttp`` response."""

    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self._payload = payload
        self.status = status
        self._text = json.dumps(payload)

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise data_loader.aiohttp.ClientError(f"HTTP {self.status}")

    async def json(self) -> dict[str, Any]:
        return self._payload


class FakeSession:
    """Records ``GET`` calls and replays queued payloads per endpoint."""

    def __init__(self, responses: dict[str, list[dict[str, Any]]]) -> None:
        self._responses = {key: list(value) for key, value in responses.items()}
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def get(self, url: str, params: dict[str, Any]) -> FakeResponse:
        self.calls.append((url, dict(params)))
        endpoint = url.split("api.bybit.com", 1)[-1]
        queue = self._responses.get(endpoint)
        if not queue:
            raise AssertionError(f"unexpected request to {endpoint} with {params}")
        return FakeResponse(queue.pop(0))


def kline_row(ts: int, price: float = 100.0) -> list[str]:
    """Build a single Bybit kline array row ``[ts, o, h, l, c, v, turnover]``."""
    return [str(ts), f"{price}", f"{price + 1}", f"{price - 1}", f"{price}", "10", "1000"]


def kline_payload(rows: list[list[str]]) -> dict[str, Any]:
    """Wrap kline rows in the Bybit ``retCode``/``result`` envelope."""
    return {"retCode": 0, "retMsg": "OK", "result": {"symbol": "BTCUSDT", "list": rows}}


def oi_payload(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap open-interest rows in the Bybit envelope."""
    return {"retCode": 0, "retMsg": "OK", "result": {"list": rows}}


def funding_payload(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Wrap funding rows in the Bybit envelope."""
    return {"retCode": 0, "retMsg": "OK", "result": {"list": rows}}


def oi_row(ts: int) -> dict[str, Any]:
    """Build a single open-interest record."""
    return {"openInterest": "100.5", "singleOpenInterest": "50.25", "timestamp": str(ts)}


def funding_row(ts: int) -> dict[str, Any]:
    """Build a single funding-rate record."""
    return {"symbol": "BTCUSDT", "fundingRate": "0.0001", "fundingRateTimestamp": str(ts)}


def make_loader(
    responses: dict[str, list[dict[str, Any]]],
    tmp_path: Path,
) -> tuple[BybitDataLoader, FakeSession]:
    """Create a loader wired to a fake session and a temp data dir."""
    session = FakeSession(responses)
    config = BacktestConfig(_env_file=None, data_dir=str(tmp_path))
    loader = BybitDataLoader(config, session=session)  # type: ignore[arg-type]
    loader._session = session  # type: ignore[assignment]
    return loader, session


def make_request(days: int = 1) -> KlineRequest:
    """Build a ``KlineRequest`` covering a ``days``-long window."""
    end = datetime.fromtimestamp(WINDOW_END_MS / 1000, tz=UTC)
    return KlineRequest("5m", "5", end - timedelta(days=days), end)


# --- symbol mapping -------------------------------------------------------


def test_normalize_symbol_ccxt_style() -> None:
    assert normalize_symbol("BTC/USDT:USDT") == "BTCUSDT"


def test_normalize_symbol_passthrough_uppercase() -> None:
    assert normalize_symbol("btcusdt") == "BTCUSDT"


def test_normalize_symbol_usdc_settle() -> None:
    assert normalize_symbol("ETH/USDC:USDC") == "ETHUSDC"


def test_normalize_symbol_rejects_empty() -> None:
    with pytest.raises(ValueError):
        normalize_symbol("   ")


def test_normalize_symbol_rejects_partial() -> None:
    with pytest.raises(ValueError):
        normalize_symbol("BTC/")

# --- kline pagination, sorting & de-duplication ---------------------------


@pytest.mark.asyncio
async def test_fetch_klines_sorts_ascending_and_dedups(tmp_path: Path) -> None:
    end_ms = WINDOW_END_MS
    # Bybit returns newest-first; include a duplicate to prove de-duplication.
    rows = [
        kline_row(end_ms),
        kline_row(end_ms - 5 * 60_000),
        kline_row(end_ms - 5 * 60_000),  # duplicate timestamp
        kline_row(end_ms - 10 * 60_000),
    ]
    loader, session = make_loader({"/v5/market/kline": [kline_payload(rows)]}, tmp_path)

    candles = await loader.fetch_klines("BTCUSDT", make_request(days=1))

    timestamps = [c.timestamp for c in candles]
    assert timestamps == sorted(timestamps)
    assert len(timestamps) == len(set(timestamps)) == 3
    assert candles[0].open == 100.0
    assert candles[-1].timestamp == end_ms
    assert session.calls[0][1]["symbol"] == "BTCUSDT"
    assert session.calls[0][1]["interval"] == "5"


@pytest.mark.asyncio
async def test_fetch_klines_paginates_backwards(tmp_path: Path) -> None:
    end_ms = 1_700_000_000_000
    # First page is full (== PAGE_LIMIT) and forces a second request.
    page_one = [kline_row(end_ms - i * 60_000) for i in range(data_loader.PAGE_LIMIT)]
    oldest = end_ms - (data_loader.PAGE_LIMIT - 1) * 60_000
    page_two = [kline_row(oldest - 60_000), kline_row(oldest - 120_000)]
    loader, session = make_loader(
        {"/v5/market/kline": [kline_payload(page_one), kline_payload(page_two)]},
        tmp_path,
    )
    request = KlineRequest(
        "5m",
        "5",
        datetime.fromtimestamp((oldest - 120_000) / 1000, tz=UTC),
        datetime.fromtimestamp(end_ms / 1000, tz=UTC),
    )

    candles = await loader.fetch_klines("BTCUSDT", request)

    assert len(session.calls) == 2
    # Second request must move the ``end`` cursor strictly backwards.
    assert session.calls[1][1]["end"] < session.calls[0][1]["end"]
    assert len(candles) == data_loader.PAGE_LIMIT + 2
    assert candles[0].timestamp == oldest - 120_000


@pytest.mark.asyncio
async def test_fetch_klines_filters_before_window_start(tmp_path: Path) -> None:
    end_ms = 1_700_000_000_000
    floor_ms = end_ms - 5 * 60_000
    rows = [kline_row(end_ms), kline_row(end_ms - 5 * 60_000), kline_row(end_ms - 10 * 60_000)]
    loader, _ = make_loader({"/v5/market/kline": [kline_payload(rows)]}, tmp_path)
    request = KlineRequest(
        "5m",
        "5",
        datetime.fromtimestamp(floor_ms / 1000, tz=UTC),
        datetime.fromtimestamp(end_ms / 1000, tz=UTC),
    )

    candles = await loader.fetch_klines("BTCUSDT", request)

    assert [c.timestamp for c in candles] == [floor_ms, end_ms]


# --- CSV persistence ------------------------------------------------------


@pytest.mark.asyncio
async def test_save_klines_writes_utf8_csv(tmp_path: Path) -> None:
    end_ms = 1_700_000_000_000
    rows = [kline_row(end_ms), kline_row(end_ms - 5 * 60_000)]
    loader, _ = make_loader({"/v5/market/kline": [kline_payload(rows)]}, tmp_path)

    candles = await loader.fetch_klines("BTCUSDT", make_request(days=1))
    path = loader.save_klines("BTCUSDT", "5m", candles)

    assert path == tmp_path / "BTCUSDT_5m.csv"
    assert path.exists()
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    assert lines[0] == "timestamp,open,high,low,close,volume,turnover"
    assert len(lines) == 3  # header + 2 candles
    # Ascending order preserved in the file.
    assert lines[1].startswith(str(end_ms - 5 * 60_000))


@pytest.mark.asyncio
async def test_download_writes_both_intervals(tmp_path: Path) -> None:
    end_ms = 1_700_000_000_000
    recent = [kline_row(end_ms), kline_row(end_ms - 5 * 60_000)]
    responses = {
        "/v5/market/kline": [kline_payload(recent), kline_payload(recent)],
        "/v5/market/open-interest": [oi_payload([oi_row(end_ms)]), oi_payload([oi_row(end_ms)])],
        "/v5/market/funding/history": [
            funding_payload([funding_row(end_ms)]),
            funding_payload([funding_row(end_ms)]),
        ],
    }
    loader, _ = make_loader(responses, tmp_path)

    written = await loader.download(
        "BTC/USDT:USDT",
        days=2,
        now=datetime.fromtimestamp(end_ms / 1000, tz=UTC),
    )

    assert set(written) == set(KLINE_INTERVALS)
    assert (tmp_path / "BTCUSDT_5m.csv").exists()
    assert (tmp_path / "BTCUSDT_15m.csv").exists()

# --- OI / funding fetchers -------------------------------------------------


@pytest.mark.asyncio
async def test_fetch_open_interest_maps_interval_and_sorts(tmp_path: Path) -> None:
    end_ms = 1_700_000_000_000
    rows = [oi_row(end_ms), oi_row(end_ms - 5 * 60_000)]
    loader, session = make_loader({"/v5/market/open-interest": [oi_payload(rows)]}, tmp_path)

    records = await loader.fetch_open_interest("BTCUSDT", make_request(days=1))

    assert [int(r["timestamp"]) for r in records] == [end_ms - 5 * 60_000, end_ms]
    assert session.calls[0][1]["intervalTime"] == "5min"


@pytest.mark.asyncio
async def test_fetch_funding_history_sorts_ascending(tmp_path: Path) -> None:
    end_ms = 1_700_000_000_000
    rows = [funding_row(end_ms), funding_row(end_ms - 8 * 3_600_000)]
    loader, session = make_loader(
        {"/v5/market/funding/history": [funding_payload(rows)]}, tmp_path
    )

    records = await loader.fetch_funding_history("BTCUSDT", make_request(days=1))

    stamps = [int(r["fundingRateTimestamp"]) for r in records]
    assert stamps == sorted(stamps)
    assert session.calls[0][0].endswith("/v5/market/funding/history")


# --- error handling -------------------------------------------------------


@pytest.mark.asyncio
async def test_api_error_raises_runtime_error(tmp_path: Path) -> None:
    loader, _ = make_loader(
        {"/v5/market/kline": [{"retCode": 10001, "retMsg": "bad symbol", "result": {}}]},
        tmp_path,
    )
    with pytest.raises(RuntimeError, match="10001"):
        await loader.fetch_klines("BTCUSDT", make_request(days=1))


@pytest.mark.asyncio
async def test_download_rejects_non_positive_days(tmp_path: Path) -> None:
    loader, _ = make_loader({}, tmp_path)
    with pytest.raises(ValueError):
        await loader.download("BTCUSDT", days=0)

