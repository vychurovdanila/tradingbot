"""Unit tests for :mod:`bot.backtest.engine` (Strategy v3.0 execution engine)."""

from __future__ import annotations

import pandas as pd

from bot.app.core.backtest_config import BacktestConfig
from bot.backtest import engine
from bot.backtest.engine import (
    TIME_STOP_BARS,
    TP2_STD_MULT,
    _position_size,
    _stop_dist_pct,
    run_backtest,
)

BAR = 5 * 60_000
MIDNIGHT = 1_700_006_400_000  # 2023-11-15T00:00:00Z


def bars_5m(n: int, o: float, h: float, low: float, c: float, v: float = 1.0) -> pd.DataFrame:
    """Return ``n`` identical OHLCV bars spaced 5 minutes apart from midnight."""
    rows = [
        {"timestamp": MIDNIGHT + i * BAR, "open": o, "high": h, "low": low, "close": c, "volume": v}
        for i in range(n)
    ]
    return pd.DataFrame(rows)


def pair(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wrap a 5m frame with a single 15m context bar (ATR stays NaN)."""
    df_15m = pd.DataFrame(
        {
            "timestamp": [MIDNIGHT],
            "open": [100.0],
            "high": [101.0],
            "low": [99.0],
            "close": [100.0],
        }
    )
    return frame, df_15m


def cfg(**overrides: float) -> BacktestConfig:
    """Return a clean default ``BacktestConfig`` with optional overrides."""
    params: dict[str, float | None] = {"_env_file": None}
    params.update(overrides)
    return BacktestConfig(**params)  # type: ignore[arg-type]


# --- pure sizing helpers ---------------------------------------------------


def test_position_size_hits_three_x_leverage_cap() -> None:
    # equity * risk / stop = 1000 * 0.1 / 0.005 = 20000, capped at 3x = 3000.
    assert _position_size(1000.0, 0.005, cfg(risk_per_trade=0.1)) == 3000.0


def test_position_size_uses_risk_when_below_leverage() -> None:
    # equity * risk / stop = 1000 * 0.01 / 0.05 = 200 (< 3000 cap).
    assert _position_size(1000.0, 0.05, cfg()) == 200.0


def test_stop_distance_floor_and_min_of_components() -> None:
    # min(1.5 * atr, impulse + 0.2 * atr) / entry, floored at 0.5%.
    # min(1.5, 2 + 0.2) = 1.5 -> 0.015 (> floor).
    assert _stop_dist_pct(100.0, atr_15m=1.0, impulse_dist=2.0) == 0.015
    # min(1.5, 0.1 + 0.2) = 0.3 -> 0.003 floored to 0.005.
    assert _stop_dist_pct(100.0, atr_15m=1.0, impulse_dist=0.1) == 0.005
    # large impulse: min(15, 10 + 2) = 12 over 100 = 0.12.
    assert _stop_dist_pct(100.0, atr_15m=10.0, impulse_dist=10.0) == 0.12


# --- engine behaviour (with injected indicators/signals) -------------------


def _inject(
    monkeypatch,
    level: float,
    atr: float,
    signal_at: int,
    std: float = 0.0,
    side: int = 1,
) -> None:
    """Monkeypatch indicator/signal generation with deterministic values.

    ``vwap`` is pinned to ``level`` and ``vwap_std`` to ``std`` so the stop and
    take-profit bands are predictable, ``atr`` is constant and a single signal
    (``side``: 1 LONG / -1 SHORT) is emitted at bar index ``signal_at``.
    """
    def fake_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
        out = df_5m.copy()
        out["vwap"] = level
        out["vwap_std"] = std
        out["atr_15m"] = atr
        return out

    def fake_signals(df: pd.DataFrame) -> pd.Series:
        sig = pd.Series(0, index=df.index, dtype="int8")
        if signal_at < len(sig):
            sig.iloc[signal_at] = side
        return sig

    monkeypatch.setattr(engine, "compute_indicators", fake_indicators)
    monkeypatch.setattr(engine, "generate_signals", fake_signals)


def test_stop_loss_exit(monkeypatch) -> None:
    # Signal at bar 0 -> LONG at bar 1 open (100); the stop (99.5) is hit on
    # bar 2. vwap = 100 keeps TP1/TP2 at 100, but SL is checked first.
    frame = bars_5m(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 90.0, 95.0]
    _inject(monkeypatch, level=100.0, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.side == "LONG"
    assert trade.exit_reason == "SL"
    # impulse = 0 -> stop distance floored at 0.5% -> stop at 99.5.
    assert trade.entry_price == 100.0
    assert trade.exit_price == 99.5
    assert trade.pnl_usd < 0.0


def test_tp1_tp2_full_flow(monkeypatch) -> None:
    # vwap = 110, std = 2 -> TP1 = 110 (VWAP), TP2 = 113 (VWAP + 1.5σ); bar 2
    # spikes to 114 and closes both halves in one bar with the TP1+TP2 reason.
    frame = bars_5m(4, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 114.0, 100.0, 112.0]
    _inject(monkeypatch, level=110.0, atr=1.0, signal_at=0, std=2.0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+TP2"
    assert trade.pnl_usd > 0.0
    assert result.win_rate == 1.0


def test_breakeven_flow_after_tp1(monkeypatch) -> None:
    # vwap = 110, std = 2 -> TP1 = 110 (VWAP), TP2 = 113. Bar 2 tags TP1 (half
    # out, stop -> breakeven 100); bar 3 dips to 99 and stops the rest at 100.
    frame = bars_5m(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 110.0, 100.0, 109.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [109.0, 109.0, 99.0, 100.0]
    _inject(monkeypatch, level=110.0, atr=1.0, signal_at=0, std=2.0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "SL"
    # Stop moved to breakeven (entry 100) after TP1.
    assert trade.exit_price == 100.0


def test_short_tp1_vwap_and_tp2_minus_1p5_sigma(monkeypatch) -> None:
    # SHORT at 100 with vwap = 90, std = 4 -> TP1 = 90 (VWAP), TP2 = 84 (VWAP
    # - 1.5σ). A single bar that dips through 84 closes both halves (TP1+TP2).
    frame = bars_5m(4, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 83.0, 85.0]
    _inject(monkeypatch, level=90.0, atr=1.0, signal_at=0, std=4.0, side=-1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.side == "SHORT"
    assert trade.exit_reason == "TP1+TP2"
    assert trade.pnl_usd > 0.0


def test_execution_constants_match_spec() -> None:
    # v3.0 time-stop is 3h (36 bars) and TP2 sits 1.5σ from VWAP.
    assert TIME_STOP_BARS == 36
    assert TP2_STD_MULT == 1.5


def test_time_stop_closes_after_36_bars(monkeypatch) -> None:
    # vwap = 200 keeps both TP bands far above the flat 100 bars, so neither SL
    # nor TP ever triggers and the position is closed by the 36-bar time-stop.
    frame = bars_5m(40, o=100.0, h=100.0, low=100.0, c=100.0)
    _inject(monkeypatch, level=200.0, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TIME"
    # Entered at bar 1 open, closed at bar 37 close (36 bars in trade).
    assert trade.entry_time == MIDNIGHT + 1 * BAR
    assert trade.exit_time == MIDNIGHT + 37 * BAR
    assert trade.exit_price == 100.0



def test_fee_slippage_deducted_on_entry_and_exit(monkeypatch) -> None:
    # vwap = 110, std = 0 -> both halves exit at 110 on the bar-2 spike.
    frame = bars_5m(4, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 112.0, 100.0, 111.0]
    _inject(monkeypatch, level=110.0, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())
    trade = result.trades[0]

    # stop = min(1.5, |110-100| + 0.2) = 1.5 over 100 = 0.015.
    size = min(1000.0 * 0.01 / 0.015, 1000.0 * 3.0)  # 666.67
    qty = size / 100.0
    fee = 0.0008
    entry_fee = size * fee
    exit_fee = (qty * 110.0) * fee  # both halves exit at 110
    expected = (110.0 - 100.0) * qty - entry_fee - exit_fee

    assert trade.size_usd == size
    assert trade.pnl_usd == expected
    assert trade.pnl_usd < (110.0 - 100.0) * qty  # fees strictly reduce PnL


def test_daily_kill_switch_blocks_new_entries(monkeypatch) -> None:
    # risk 10% with a 1.5% stop sizes at the 3x cap (~3000): the ~4.5% realised
    # loss from the stop-out breaches the -3% UTC daily limit. The signal at
    # bar 2 (executed at bar 3) must then be blocked by the kill-switch.
    frame = bars_5m(6, o=98.0, h=98.0, low=98.0, c=98.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [98.0, 98.0, 90.0, 90.0]
    _inject(monkeypatch, level=100.0, atr=1.0, signal_at=0)

    orig = engine.generate_signals

    def two_signals(df: pd.DataFrame) -> pd.Series:
        sig = orig(df)
        if len(sig) > 2:
            sig.iloc[2] = 1  # would execute at bar 3, after the kill-switch
        return sig

    monkeypatch.setattr(engine, "generate_signals", two_signals)
    result = run_backtest({"BTC": pair(frame)}, cfg(risk_per_trade=0.1))

    # Exactly one trade (the stop-out); the second signal never opened.
    assert result.total_trades == 1
    assert result.trades[0].exit_reason == "SL"
    assert result.net_pnl_pct <= -0.03
    assert result.final_equity < result.initial_deposit


def test_max_open_positions_cap(monkeypatch) -> None:
    # Three symbols all signalling at bar 0; with max_open_positions = 2 the
    # third entry is skipped, so at most two positions ever open concurrently.
    frame = bars_5m(40, o=100.0, h=100.0, low=100.0, c=100.0)
    data = {"BTC": pair(frame.copy()), "ETH": pair(frame.copy()), "SOL": pair(frame.copy())}
    _inject(monkeypatch, level=200.0, atr=1.0, signal_at=0)
    result = run_backtest(data, cfg(max_open_positions=2))

    # The two opened positions time-stop independently, all entering at bar 1.
    assert len(result.trades) == 2
    assert {t.entry_time for t in result.trades} == {MIDNIGHT + 1 * BAR}
    assert {t.exit_reason for t in result.trades} == {"TIME"}

