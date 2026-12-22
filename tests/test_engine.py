"""Unit tests for :mod:`bot.backtest.engine` (Strategy v4.5 execution engine)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bot.app.core.backtest_config import BacktestConfig
from bot.backtest import engine
from bot.backtest.engine import (
    ATR_STOP_MULT,
    ATR_TP1_MULT,
    ATR_TRAIL_MULT,
    MAKER_FEE_RATE,
    MIN_STOP_DIST_PCT,
    TIME_STOP_BARS,
    _effective_stop_pct,
    _position_size,
    _stop_dist_pct,
    run_backtest,
)

BAR = 60 * 60_000  # one 1H bar in milliseconds
MIDNIGHT = 1_700_006_400_000  # 2023-11-15T00:00:00Z


def bars_1h(n: int, o: float, h: float, low: float, c: float, v: float = 1.0) -> pd.DataFrame:
    """Return ``n`` identical OHLCV bars spaced one hour apart from midnight."""
    rows = [
        {"timestamp": MIDNIGHT + i * BAR, "open": o, "high": h, "low": low, "close": c, "volume": v}
        for i in range(n)
    ]
    return pd.DataFrame(rows)


def pair(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wrap a 1H frame with a minimal 5m context frame (indicators are injected)."""
    df_5m = pd.DataFrame(
        {
            "timestamp": [MIDNIGHT],
            "open": [100.0],
            "high": [100.0],
            "low": [100.0],
            "close": [100.0],
            "volume": [1.0],
        }
    )
    return df_5m, frame


def cfg(**overrides: float) -> BacktestConfig:
    """Return a clean default ``BacktestConfig`` with optional overrides."""
    params: dict[str, float | None] = {"_env_file": None}
    params.update(overrides)
    return BacktestConfig(**params)  # type: ignore[arg-type]


# --- pure sizing helpers ---------------------------------------------------


def test_position_size_hits_three_x_leverage_cap() -> None:
    # v4.5 fee-aware: equity * risk / (stop + 2 * fee)
    # = 1000 * 0.1 / (0.008 + 0.0011) = 10989 -> capped at 3x = 3000.
    assert _position_size(1000.0, 0.008, cfg(risk_per_trade=0.1)) == 3000.0


def test_position_size_uses_risk_when_below_leverage() -> None:
    # equity * risk / (stop + 2 * fee) = 1000 * 0.0125 / (0.05 + 0.0011) = 244.6.
    size = _position_size(1000.0, 0.05, cfg())
    assert size == pytest.approx(1000.0 * 0.0125 / (0.05 + 2 * 0.00055))
    assert size < 250.0  # strictly smaller than the fee-blind sizing


def test_effective_stop_pct_adds_round_trip_fee() -> None:
    # v4.5: the round-trip fee (entry + exit) is budgeted inside the risk.
    assert _effective_stop_pct(0.02, cfg()) == pytest.approx(0.02 + 2 * 0.00055)
    assert _effective_stop_pct(0.02, cfg(fee_slippage_per_side=0.0)) == pytest.approx(0.02)
    assert _effective_stop_pct(0.02, cfg(fee_slippage_per_side=0.001)) == pytest.approx(0.022)


def test_fee_aware_sizing_caps_total_sl_loss_at_one_pct(monkeypatch) -> None:
    # v4.5: a full stop-out, fees included, may cost at most risk_per_trade.
    # atr = 3 -> stop distance 6% (above the 0.8% floor); the stop is hit the
    # bar after entry, so the realised loss is stop + round-trip fee.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 90.0, 94.0]
    _inject(monkeypatch, atr=3.0, signal_at=0)
    config = cfg()
    result = run_backtest({"BTC": pair(frame)}, config)
    risk_budget = config.initial_deposit * config.risk_per_trade

    trade = result.trades[0]
    assert trade.exit_reason == "SL"
    expected_size = config.initial_deposit * config.risk_per_trade / _effective_stop_pct(
        _stop_dist_pct(100.0, 3.0), config
    )
    assert trade.size_usd == pytest.approx(expected_size)
    assert expected_size < config.initial_deposit * config.max_leverage
    # Realised loss (stop move + entry/exit fees) stays inside the risk budget.
    assert trade.pnl_usd < 0.0
    assert abs(trade.pnl_usd) <= risk_budget
    assert trade.pnl_usd == pytest.approx(-risk_budget, rel=1e-3)
    assert abs(trade.pnl_pct) * trade.size_usd == pytest.approx(risk_budget, rel=1e-3)


def test_stop_distance_atr_with_0p8_pct_floor() -> None:
    # max(0.008, 2.0 * atr / entry).
    # 2.0 * 1.0 / 100 = 0.02 (> floor).
    assert _stop_dist_pct(100.0, atr_1h=1.0) == 0.02
    # 2.0 * 0.1 / 100 = 0.002 floored to 0.008.
    assert _stop_dist_pct(100.0, atr_1h=0.1) == 0.008
    # 2.0 * 5.0 / 100 = 0.1 (> floor).
    assert _stop_dist_pct(100.0, atr_1h=5.0) == 0.1


# --- engine behaviour (with injected indicators/signals) -------------------


def _inject(
    monkeypatch,
    atr: float,
    signal_at: int,
    side: int = 1,
) -> None:
    """Monkeypatch indicator/signal generation with deterministic values.

    The injected 1H frame mirrors the input frame (so bars keep their timestamps
    and OHLCV), pins ``atr_1h`` to ``atr`` and emits a single signal (``side``:
    1 LONG / -1 SHORT) at bar index ``signal_at`` (executed at bar ``signal_at + 1``).
    """
    def fake_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
        out = df_15m.copy()
        out["atr_1h"] = atr
        return out

    def fake_signals(df: pd.DataFrame) -> pd.Series:
        sig = pd.Series(0, index=df.index, dtype="int8")
        if signal_at < len(sig):
            sig.iloc[signal_at] = side
        return sig

    monkeypatch.setattr(engine, "compute_indicators", fake_indicators)
    monkeypatch.setattr(engine, "generate_signals", fake_signals)



def test_stop_loss_exit(monkeypatch) -> None:
    # Signal at bar 0 -> LONG at bar 1 open (100); atr = 1 -> stop at 98 is hit
    # on bar 2 (low 90). SL is always checked before TP1.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 90.0, 95.0]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.side == "LONG"
    assert trade.exit_reason == "SL"
    # stop_dist = 2.0 * atr / entry = 0.02 -> stop at 98.
    assert trade.entry_price == 100.0
    assert trade.exit_price == 98.0
    assert trade.pnl_usd < 0.0


def test_tp1_then_ratcheting_atr_trailing_stop(monkeypatch) -> None:
    # atr = 1 -> TP1 = 103.6 (v4.5 3.6*ATR), trail = 1.2 * atr. Bar 2 spikes to
    # 104 (TP1 half out at 103.6, stop to breakeven 100, trail armed at
    # 104 - 1.2 = 102.8, low held at 103.0). Bar 3 runs to 108, ratcheting the
    # trailing stop to 106.8; bar 4 collapses to 105 and stops the remainder out
    # at 106.8.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 104.0, 103.0, 103.5]
    frame.loc[3, ["open", "high", "low", "close"]] = [103.5, 108.0, 104.0, 107.0]
    frame.loc[4, ["open", "high", "low", "close"]] = [107.0, 107.0, 105.0, 105.5]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.exit_price == pytest.approx(106.8)
    assert trade.pnl_usd > 0.0
    assert result.win_rate == 1.0


def test_tp1_breakeven_then_ratchet_stop(monkeypatch) -> None:
    # atr = 2 -> TP1 = 107.2 (v4.5 3.6*ATR). Bar 2 tags 108 (half out at 107.2,
    # stop to breakeven 100, trail armed to 108 - 1.2*2 = 105.6). The same bar
    # dips to 104.0 <= 105.6 and exits the remainder at 105.6 with TP1+TRAIL.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 108.0, 104.0, 106.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [106.0, 106.0, 104.0, 104.5]
    _inject(monkeypatch, atr=2.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.exit_price == pytest.approx(105.6)


def test_short_tp1_then_trailing_stop(monkeypatch) -> None:
    # SHORT at 100, atr = 1 -> TP1 = 96.4 (v4.5 3.6*ATR), trail = 1.2 * atr.
    # Bar 2 dips to 96.0 (TP1 half out at 96.4, stop to breakeven 100, trail
    # armed at 96.0 + 1.2 = 97.2; the high 97.0 stays below it). Bar 3 runs down
    # to 92, ratcheting the trailing stop to 93.2; bar 4 rallies to 95 and stops
    # the remainder out at 93.2 (TP1+TRAIL).
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [96.0, 97.0, 96.0, 96.5]
    frame.loc[3, ["open", "high", "low", "close"]] = [96.5, 97.0, 92.0, 92.6]
    frame.loc[4, ["open", "high", "low", "close"]] = [92.6, 95.0, 93.0, 94.6]
    _inject(monkeypatch, atr=1.0, signal_at=0, side=-1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.side == "SHORT"
    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.exit_price == pytest.approx(93.2)
    assert trade.pnl_usd > 0.0


def test_breakeven_only_triggers_after_tp1(monkeypatch) -> None:
    # v4.5: there is NO premature breakeven. atr = 1 -> stop 98, TP1 = 103.6.
    # Bar 2 tags 102 without reaching TP1, so the stop stays at 98. Bar 3 falls
    # back to 100 (low 99.5 > 98) and bar 4 drops to 97, riding down to the
    # original stop at 98 for a loss.
    frame = bars_1h(6, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 102.0, 100.0, 101.5]
    frame.loc[3, ["open", "high", "low", "close"]] = [101.5, 101.5, 99.5, 99.5]
    frame.loc[4, ["open", "high", "low", "close"]] = [99.5, 99.5, 97.0, 97.5]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "SL"
    assert trade.exit_price == 98.0
    assert trade.pnl_usd < 0.0


def test_breakeven_stop_moves_to_entry_after_tp1(monkeypatch) -> None:
    # atr = 1 -> stop 98, TP1 = 103.6. Bar 2 tags 103.6 (TP1 half out, stop
    # moved to breakeven 100) then collapses to 99.5 on the same bar, exiting
    # the remainder at 100 (TP1+BE) instead of the original stop at a loss.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 103.6, 99.5, 99.8]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+BE"
    assert trade.exit_price == 100.0


def test_execution_constants_match_spec() -> None:
    # v4.5: 36-bar 1H time-stop, 2.0*ATR stop, 3.6*ATR TP1, 1.2*ATR trail,
    # post-TP1-only breakeven, 0.8% stop floor, fee-aware sizing, Maker TP1 fee.
    assert TIME_STOP_BARS == 36
    assert ATR_STOP_MULT == 2.0
    assert ATR_TP1_MULT == 3.6
    assert ATR_TRAIL_MULT == 1.2
    assert MAKER_FEE_RATE == 0.0002
    assert MIN_STOP_DIST_PCT == 0.008
    assert not hasattr(engine, "ATR_BE_MULT")


def test_time_stop_closes_after_36_bars(monkeypatch) -> None:
    # atr = 1 -> TP1 = 103.6 stays far above the flat 100 bars, so neither SL
    # nor TP1 ever triggers and the position is closed by the 36-bar time-stop.
    frame = bars_1h(40, o=100.0, h=100.0, low=100.0, c=100.0)
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TIME"
    # Entered at bar 1 open, closed at bar 37 close (36 bars in trade).
    assert trade.entry_time == MIDNIGHT + 1 * BAR
    assert trade.exit_time == MIDNIGHT + 37 * BAR
    assert trade.exit_price == 100.0



def test_fee_slippage_deducted_on_entry_and_exit(monkeypatch) -> None:
    # atr = 2 -> TP1 = 107.2 (v4.5 3.6*ATR). Bar 2 tags 108 (half out at 107.2,
    # stop to breakeven 100, trail armed to 105.6) and dips to 104.0, exiting the
    # remainder at 105.6. Fees are charged on entry (taker) and both exits (the
    # resting TP1 limit pays the lower Maker fee, the trailing stop the taker fee).
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 108.0, 104.0, 106.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [106.0, 106.0, 104.0, 104.5]
    _inject(monkeypatch, atr=2.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())
    trade = result.trades[0]

    # stop = 2.0 * 2 / 100 = 0.04 -> fee-aware size = 1000 * 0.0125 / (0.04 + 0.0011).
    size = 1000.0 * 0.0125 / (0.04 + 2 * 0.00055)
    qty = size / 100.0
    taker = 0.00055
    half = qty * 0.5
    entry_fee = size * taker
    tp1_exit_fee = half * 107.2 * MAKER_FEE_RATE
    trail_exit_fee = half * 105.6 * taker
    expected = (
        (107.2 - 100.0) * half
        + (105.6 - 100.0) * half
        - entry_fee
        - tp1_exit_fee
        - trail_exit_fee
    )

    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.size_usd == pytest.approx(size)
    assert trade.pnl_usd == pytest.approx(expected)
    # Fees strictly reduce PnL versus the frictionless gross.
    gross = (107.2 - 100.0) * half + (105.6 - 100.0) * half
    assert trade.pnl_usd < gross


def test_daily_kill_switch_blocks_new_entries(monkeypatch) -> None:
    # risk 10% with a 2% stop sizes at the 3x cap (~3000): the ~6% realised loss
    # from the stop-out breaches the -3.75% UTC daily limit. The signal at bar 2
    # (executed at bar 3) must then be blocked by the kill-switch.
    frame = bars_1h(6, o=98.0, h=98.0, low=98.0, c=98.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [98.0, 98.0, 90.0, 90.0]
    _inject(monkeypatch, atr=1.0, signal_at=0)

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
    assert result.net_pnl_pct <= -0.0375
    assert result.final_equity < result.initial_deposit


def test_max_open_positions_cap(monkeypatch) -> None:
    # Three symbols all signalling at bar 0; with max_open_positions = 2 the
    # third entry is skipped, so at most two positions ever open concurrently.
    frame = bars_1h(40, o=100.0, h=100.0, low=100.0, c=100.0)
    data = {"BTC": pair(frame.copy()), "ETH": pair(frame.copy()), "SOL": pair(frame.copy())}
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest(data, cfg(max_open_positions=2))

    # The two opened positions time-stop independently, all entering at bar 1.
    assert len(result.trades) == 2
    assert {t.entry_time for t in result.trades} == {MIDNIGHT + 1 * BAR}
    assert {t.exit_reason for t in result.trades} == {"TIME"}


def test_atr_stop_uses_prior_bar_atr(monkeypatch) -> None:
    # The stop must be derived from the *closed* signal bar's atr_1h, not the
    # entry bar's. Pin atr_1h to 0 on the signal bar (0) and to 5 on the entry
    # bar (1): the 0.8% floor must apply -> stop at 99.2, not 90.
    frame = bars_1h(4, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 99.0, 99.5]

    def fake_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
        out = df_15m.copy()
        out["atr_1h"] = np.array([0.0, 5.0, 5.0, 5.0], dtype=float)
        return out

    def fake_signals(df: pd.DataFrame) -> pd.Series:
        sig = pd.Series(0, index=df.index, dtype="int8")
        sig.iloc[0] = 1
        return sig

    monkeypatch.setattr(engine, "compute_indicators", fake_indicators)
    monkeypatch.setattr(engine, "generate_signals", fake_signals)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    trade = result.trades[0]
    assert trade.entry_price == 100.0
    assert trade.exit_reason == "SL"
    assert trade.exit_price == 99.2  # floor from the prior-bar ATR of 0.0

