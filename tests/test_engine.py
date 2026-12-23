"""Unit tests for :mod:`bot.backtest.engine` (Strategy v5.0 execution engine)."""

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
    _pullback_filled,
    _pullback_limit_price,
    _stop_dist_pct,
    run_backtest,
)
from bot.backtest.signals import PULLBACK_ATR_MULT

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
    # equity * risk / (stop + 2 * fee) = 1000 * 0.0175 / (0.05 + 0.0011) = 342.5.
    size = _position_size(1000.0, 0.05, cfg())
    assert size == pytest.approx(1000.0 * 0.0175 / (0.05 + 2 * 0.00055))
    assert size < 350.0  # strictly smaller than the fee-blind sizing


def test_effective_stop_pct_adds_round_trip_fee() -> None:
    # v4.5: the round-trip fee (entry + exit) is budgeted inside the risk.
    assert _effective_stop_pct(0.02, cfg()) == pytest.approx(0.02 + 2 * 0.00055)
    assert _effective_stop_pct(0.02, cfg(fee_slippage_per_side=0.0)) == pytest.approx(0.02)
    assert _effective_stop_pct(0.02, cfg(fee_slippage_per_side=0.001)) == pytest.approx(0.022)


def test_fee_aware_sizing_caps_total_sl_loss_at_one_pct(monkeypatch) -> None:
    # v5.0: a full stop-out, fees included, may cost at most risk_per_trade.
    # atr = 3 -> pullback limit 99.4, stop distance ~6.04% (above the 0.8%
    # floor); the stop is hit the bar after entry, so the realised loss is the
    # stop move plus the Maker entry fee and the taker exit fee.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 90.0, 94.0]
    _inject(monkeypatch, atr=3.0, signal_at=0)
    limit_px = _limit(frame, 0, 3.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    config = cfg()
    result = run_backtest({"BTC": pair(frame)}, config)
    risk_budget = config.initial_deposit * config.risk_per_trade

    trade = result.trades[0]
    assert trade.exit_reason == "SL"
    expected_size = config.initial_deposit * config.risk_per_trade / _effective_stop_pct(
        _stop_dist_pct(limit_px, 3.0), config
    )
    assert trade.size_usd == pytest.approx(expected_size)
    assert expected_size < config.initial_deposit * config.max_leverage
    # Realised loss (stop move + Maker entry + taker exit fees) stays inside the
    # risk budget. Entry at the Maker rate leaves a small unused fee buffer.
    assert trade.pnl_usd < 0.0
    assert abs(trade.pnl_usd) <= risk_budget
    assert abs(trade.pnl_pct) * trade.size_usd == pytest.approx(abs(trade.pnl_usd))


def test_stop_distance_atr_with_0p8_pct_floor() -> None:
    # max(0.008, 2.5 * atr / entry).
    # 2.5 * 1.0 / 100 = 0.025 (> floor).
    assert _stop_dist_pct(100.0, atr_1h=1.0) == 0.025
    # 2.5 * 0.1 / 100 = 0.0025 floored to 0.008.
    assert _stop_dist_pct(100.0, atr_1h=0.1) == 0.008
    # 2.5 * 5.0 / 100 = 0.125 (> floor).
    assert _stop_dist_pct(100.0, atr_1h=5.0) == 0.125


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
    ``open_interest`` is set to a rising ramp so the v5.0 ``oi_up`` confirmation
    is satisfied by :func:`generate_signals` when it is not stubbed out.
    """
    def fake_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
        out = df_15m.copy()
        out["atr_1h"] = atr
        out["open_interest"] = np.arange(1.0, len(out) + 1.0, dtype=float)
        return out

    def fake_signals(df: pd.DataFrame) -> pd.Series:
        sig = pd.Series(0, index=df.index, dtype="int8")
        if signal_at < len(sig):
            sig.iloc[signal_at] = side
        return sig

    monkeypatch.setattr(engine, "compute_indicators", fake_indicators)
    monkeypatch.setattr(engine, "generate_signals", fake_signals)


def _signal_close(frame: pd.DataFrame, signal_at: int) -> float:
    """Return the close of the signal bar (used as the pullback anchor)."""
    return float(frame.loc[signal_at, "close"])


def _limit(frame: pd.DataFrame, signal_at: int, atr: float, side: int) -> float:
    """Return the v5.0 pullback limit price for a LONG/SHORT (``side`` 1/-1)."""
    direction = "LONG" if side == 1 else "SHORT"
    return _pullback_limit_price(_signal_close(frame, signal_at), atr, direction)


def _fill_entry(frame: pd.DataFrame, entry_at: int, limit_px: float, side: int) -> None:
    """Mutate the entry bar OHLC so the resting pullback limit fills intrabar.

    A ``LONG`` limit fills when the bar's ``low`` reaches ``limit_px`` (so the
    open is pulled to the limit and the low set just below it); a ``SHORT`` limit
    symmetrically needs the bar's ``high`` to reach it.
    """
    if side == 1:
        frame.loc[entry_at, "open"] = limit_px
        frame.loc[entry_at, "low"] = min(float(frame.loc[entry_at, "low"]), limit_px)
    else:
        frame.loc[entry_at, "open"] = limit_px
        frame.loc[entry_at, "high"] = max(float(frame.loc[entry_at, "high"]), limit_px)


def test_pullback_limit_price_and_fill_helpers() -> None:
    # v5.0: the resting Maker limit sits 0.20 * ATR *behind* the signal close.
    assert PULLBACK_ATR_MULT == pytest.approx(0.20)
    assert _pullback_limit_price(100.0, 1.0, "LONG") == pytest.approx(99.8)
    assert _pullback_limit_price(100.0, 2.0, "SHORT") == pytest.approx(100.4)

    # A LONG limit fills only when the bar's low trades at or below the limit.
    assert _pullback_filled("LONG", 99.8, high=100.5, low=99.7)
    assert _pullback_filled("LONG", 99.8, high=100.5, low=99.8)
    assert not _pullback_filled("LONG", 99.8, high=100.5, low=99.9)
    # A SHORT limit fills only when the bar's high trades at or above the limit.
    assert _pullback_filled("SHORT", 100.4, high=100.5, low=99.0)
    assert not _pullback_filled("SHORT", 100.4, high=100.3, low=99.0)



def test_stop_loss_exit(monkeypatch) -> None:
    # Signal at bar 0 (close 100) -> v5.0 pullback limit 99.8 fills on bar 1;
    # atr = 1 -> stop at 97.80 is hit on bar 2 (low 90). SL is checked before TP1.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 100.0, 90.0, 95.0]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    limit_px = _limit(frame, 0, 1.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.side == "LONG"
    assert trade.exit_reason == "SL"
    # stop_dist = 2.5 * atr / limit = 0.02505 -> stop at ~97.30.
    stop_px = limit_px * (1.0 - _stop_dist_pct(limit_px, 1.0))
    assert trade.entry_price == pytest.approx(limit_px)
    assert trade.exit_price == pytest.approx(stop_px)
    assert trade.pnl_usd < 0.0


def test_pullback_limit_blocks_entry_without_retrace(monkeypatch) -> None:
    # v5.0: a signal whose entry bar never retraces to the 0.20 * ATR limit is
    # never filled, so the trade is skipped (window bar 1 stays flat at 100.0
    # while the LONG limit sits at 99.8).
    frame = bars_1h(6, o=100.0, h=100.0, low=100.0, c=100.0)
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 0
    assert result.final_equity == pytest.approx(result.initial_deposit)


def test_tp1_then_ratcheting_atr_trailing_stop(monkeypatch) -> None:
    # atr = 1 -> pullback limit 99.8, TP1 = 104.3 (v5.0 4.5*ATR), trail = 1.2 * atr.
    # Bar 2 spikes to 105 (TP1 half out at 104.3, stop to breakeven 99.8, trail
    # armed at 105 - 1.2 = 103.8, low held at 104.0). Bar 3 runs to 108,
    # ratcheting the trailing stop to 106.8 and dipping to 105.0, closing the
    # remainder out at 106.8.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 105.0, 104.0, 104.5]
    frame.loc[3, ["open", "high", "low", "close"]] = [104.5, 108.0, 105.0, 107.0]
    frame.loc[4, ["open", "high", "low", "close"]] = [107.0, 107.0, 105.0, 105.5]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    limit_px = _limit(frame, 0, 1.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.exit_price == pytest.approx(106.8)
    assert trade.pnl_usd > 0.0
    assert result.win_rate == 1.0


def test_tp1_breakeven_then_ratchet_stop(monkeypatch) -> None:
    # atr = 2 -> pullback limit 99.6, TP1 = 108.6 (v5.0 4.5*ATR). Bar 2 tags 109
    # (half out at 108.6, stop to breakeven 99.6, trail armed to
    # 109 - 1.2*2 = 106.6). The same bar dips to 104.0 <= 106.6 and exits the
    # remainder at 106.6 with TP1+TRAIL.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 109.0, 104.0, 106.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [106.0, 106.0, 104.0, 104.5]
    _inject(monkeypatch, atr=2.0, signal_at=0)
    limit_px = _limit(frame, 0, 2.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.exit_price == pytest.approx(106.6)


def test_short_tp1_then_trailing_stop(monkeypatch) -> None:
    # SHORT: signal close 100 -> pullback limit 100.4 fills on bar 1; atr = 1 ->
    # TP1 = 95.9 (v5.0 4.5*ATR), trail = 1.2 * atr. Bar 2 dips to 95.5 (TP1 half
    # out at 95.9, stop to breakeven 100.4, trail armed at 95.5 + 1.2 = 96.7; the
    # high 96.5 stays below it). Bar 3 runs down to 92, ratcheting the trailing
    # stop to 93.2; the rally to 97 stops the remainder out at 93.2.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [96.0, 96.5, 95.5, 96.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [96.0, 97.0, 92.0, 92.6]
    frame.loc[4, ["open", "high", "low", "close"]] = [92.6, 95.0, 93.0, 94.6]
    _inject(monkeypatch, atr=1.0, signal_at=0, side=-1)
    limit_px = _limit(frame, 0, 1.0, side=-1)
    _fill_entry(frame, 1, limit_px, side=-1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.side == "SHORT"
    assert trade.entry_price == pytest.approx(limit_px)
    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.exit_price == pytest.approx(93.2)
    assert trade.pnl_usd > 0.0


def test_breakeven_only_triggers_after_tp1(monkeypatch) -> None:
    # v5.0: there is NO premature breakeven. atr = 1 -> pullback limit 99.8,
    # stop 97.30, TP1 = 104.3. Bar 2 tags 102 without reaching TP1, so the stop
    # stays at 97.30. Bar 3 falls back to 100 (low 99.5 > 97.30) and bar 4 drops
    # to 97, riding down to the original stop at 97.30 for a loss.
    frame = bars_1h(6, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 102.0, 100.0, 101.5]
    frame.loc[3, ["open", "high", "low", "close"]] = [101.5, 101.5, 99.5, 99.5]
    frame.loc[4, ["open", "high", "low", "close"]] = [99.5, 99.5, 97.0, 97.5]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    limit_px = _limit(frame, 0, 1.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "SL"
    stop_px = limit_px * (1.0 - _stop_dist_pct(limit_px, 1.0))
    assert trade.exit_price == pytest.approx(stop_px)
    assert trade.pnl_usd < 0.0


def test_breakeven_stop_moves_to_entry_after_tp1(monkeypatch) -> None:
    # atr = 1 -> pullback limit 99.8, stop 97.30, TP1 = 104.3. Bar 2 tags 104.5
    # (TP1 half out, stop moved to breakeven 99.8) then collapses to 99.5 on the
    # same bar, exiting the remainder at 99.8 (TP1+BE) instead of the original
    # stop at a loss.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 104.5, 99.5, 99.8]
    _inject(monkeypatch, atr=1.0, signal_at=0)
    limit_px = _limit(frame, 0, 1.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TP1+BE"
    assert trade.exit_price == pytest.approx(limit_px)


def test_execution_constants_match_spec() -> None:
    # v5.0: 36-bar 1H time-stop, 2.5*ATR stop, 4.5*ATR TP1, 1.2*ATR trail,
    # post-TP1-only breakeven, 0.8% stop floor, fee-aware sizing, 0.20*ATR
    # pullback-limit entry, Maker fees on the limit entry and TP1.
    assert TIME_STOP_BARS == 36
    assert ATR_STOP_MULT == 2.5
    assert ATR_TP1_MULT == 4.5
    assert ATR_TRAIL_MULT == 1.2
    assert MAKER_FEE_RATE == 0.0002
    assert MIN_STOP_DIST_PCT == 0.008
    assert PULLBACK_ATR_MULT == 0.20
    assert not hasattr(engine, "ATR_BE_MULT")


def test_time_stop_closes_after_36_bars(monkeypatch) -> None:
    # atr = 1 -> pullback limit 99.8 fills on bar 1, TP1 = 104.3 stays far above
    # the flat 100 bars, so neither SL (97.30) nor TP1 ever triggers and the
    # position is closed by the 36-bar time-stop.
    frame = bars_1h(40, o=100.0, h=100.0, low=100.0, c=100.0)
    _inject(monkeypatch, atr=1.0, signal_at=0)
    limit_px = _limit(frame, 0, 1.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())

    assert result.total_trades == 1
    trade = result.trades[0]
    assert trade.exit_reason == "TIME"
    # Entered at bar 1 (first retrace to the limit), closed at bar 37 close.
    assert trade.entry_time == MIDNIGHT + 1 * BAR
    assert trade.exit_time == MIDNIGHT + 37 * BAR
    assert trade.exit_price == 100.0



def test_fee_slippage_deducted_on_entry_and_exit(monkeypatch) -> None:
    # atr = 2 -> pullback limit 99.6 fills on bar 1, TP1 = 108.6 (v5.0 4.5*ATR).
    # Bar 2 tags 108.6 (half out at 108.6, stop to breakeven 99.6, trail armed to
    # 106.2) and dips to 104.0, exiting the remainder at 106.2. The pullback-limit
    # entry and the resting TP1 limit pay the Maker fee; the trailing stop the taker fee.
    frame = bars_1h(5, o=100.0, h=100.0, low=100.0, c=100.0)
    frame.loc[2, ["open", "high", "low", "close"]] = [100.0, 108.6, 104.0, 106.0]
    frame.loc[3, ["open", "high", "low", "close"]] = [106.0, 106.0, 104.0, 104.5]
    _inject(monkeypatch, atr=2.0, signal_at=0)
    limit_px = _limit(frame, 0, 2.0, side=1)
    _fill_entry(frame, 1, limit_px, side=1)
    result = run_backtest({"BTC": pair(frame)}, cfg())
    trade = result.trades[0]

    # stop = 2.5 * 2 / 99.6 -> fee-aware size = 1000 * 0.0175 / (stop + 2 * fee).
    stop_pct = _stop_dist_pct(limit_px, 2.0)
    size = 1000.0 * 0.0175 / (stop_pct + 2 * 0.00055)
    qty = size / limit_px
    taker = 0.00055
    half = qty * 0.5
    entry_fee = size * MAKER_FEE_RATE
    tp1_px = limit_px + ATR_TP1_MULT * 2.0
    trail_px = 108.6 - ATR_TRAIL_MULT * 2.0
    tp1_exit_fee = half * tp1_px * MAKER_FEE_RATE
    trail_exit_fee = half * trail_px * taker
    expected = (
        (tp1_px - limit_px) * half
        + (trail_px - limit_px) * half
        - entry_fee
        - tp1_exit_fee
        - trail_exit_fee
    )

    assert trade.exit_reason == "TP1+TRAIL"
    assert trade.size_usd == pytest.approx(size)
    assert trade.pnl_usd == pytest.approx(expected)
    # Fees strictly reduce PnL versus the frictionless gross.
    gross = (tp1_px - limit_px) * half + (trail_px - limit_px) * half
    assert trade.pnl_usd < gross


def test_daily_kill_switch_blocks_new_entries(monkeypatch) -> None:
    # risk 10% with a 2% stop sizes at the 3x cap (~3000): the ~6% realised loss
    # from the stop-out breaches the -5.25% UTC daily limit. A second signal on
    # bar 2 (whose retrace bar 3 *would* fill the pullback limit) must then be
    # blocked by the kill-switch.
    frame = bars_1h(6, o=98.0, h=98.0, low=98.0, c=98.0)
    frame.loc[1, ["open", "high", "low", "close"]] = [98.0, 98.0, 97.8, 98.0]  # fill
    frame.loc[2, ["open", "high", "low", "close"]] = [98.0, 98.0, 90.0, 98.0]  # stop-out
    frame.loc[3, ["open", "high", "low", "close"]] = [98.0, 98.0, 97.8, 98.0]  # would fill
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
    assert result.net_pnl_pct <= -0.0525
    assert result.final_equity < result.initial_deposit


def test_max_open_positions_cap(monkeypatch) -> None:
    # Three symbols all signalling at bar 0; with max_open_positions = 2 the
    # third entry is skipped, so at most two positions ever open concurrently.
    # Every frame's bar 1 retraces to the 0.20*ATR (99.8) pullback limit.
    frames = []
    for _ in range(3):
        frame = bars_1h(40, o=100.0, h=100.0, low=100.0, c=100.0)
        frame.loc[1, "low"] = 99.8
        frames.append(frame)
    data = {"BTC": pair(frames[0]), "ETH": pair(frames[1]), "SOL": pair(frames[2])}
    _inject(monkeypatch, atr=1.0, signal_at=0)
    result = run_backtest(data, cfg(max_open_positions=2))

    # The two opened positions time-stop independently, all entering at bar 1.
    assert len(result.trades) == 2
    assert {t.entry_time for t in result.trades} == {MIDNIGHT + 1 * BAR}
    assert {t.exit_reason for t in result.trades} == {"TIME"}


def test_atr_stop_uses_prior_bar_atr(monkeypatch) -> None:
    # The stop must be derived from the *closed* signal bar's atr_1h, not the
    # entry bar's. Pin atr_1h to 0 on the signal bar (0) and to 5 on the entry
    # bar (1): the pullback limit is 100 - 0.20 * 0 = 100.0 and the 0.8% floor
    # must apply -> stop at 99.2, not 90.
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


def _v51_indicator_frame(
    n: int = 90,
    *,
    atr: float = 1.0,
    ema400: float = 97.0,
    adx_14: float = 30.0,
    breakout_body: float = 2.0,
    breakout_volume: float = 2.0,
) -> pd.DataFrame:
    """Build a 1H frame carrying every v5.1 indicator column for the real signals.

    The frame mirrors the ``test_signals`` ``signal_frame`` fixture: a squeeze
    releases on bar ``40`` with a volume-backed breakout above the upper band in
    a rising macro trend, and the v5.1 ``F_ULTIMATE`` impulse / asymmetric LONG
    macro filters are parameterised so a test can weaken exactly one leg.
    """
    frame = bars_1h(n, o=100.0, h=100.0, low=100.0, c=100.0)
    frame["bb_upper"] = 101.0
    frame["bb_lower"] = 99.0
    frame["ema20"] = 101.5
    frame["ema50"] = 100.0
    frame["ema200"] = np.linspace(96.0, 98.0, n)
    frame["ema400"] = ema400
    frame["adx_14"] = adx_14
    frame["atr_1h"] = atr
    frame["squeeze_on"] = False
    frame["vol_breakout"] = False
    frame["oi_buildup"] = True
    frame["open_interest"] = 100.0
    frame["funding_rate"] = 0.0
    # Breakout bar at index 40 (signal fires on bar 41, executed at bar 42).
    frame.loc[40, "close"] = 102.0
    frame.loc[40, "open"] = 102.0 - breakout_body
    frame.loc[40, "volume"] = breakout_volume
    frame.loc[40, "vol_breakout"] = True
    frame.loc[40, "squeeze_on"] = True
    frame.loc[40, "open_interest"] = 110.0
    # The entry bar (42) retraces to the 0.20 * ATR pullback limit (99.8) so a
    # valid signal actually fills; weak-breakout frames emit no signal at all.
    frame.loc[42, "low"] = 99.8
    return frame


def _run_with_real_signals(monkeypatch, frame: pd.DataFrame):
    """Run the engine with the *real* v5.1 signal logic (only indicators stubbed)."""
    monkeypatch.setattr(engine, "compute_indicators", lambda df_5m, df_15m: frame.copy())
    return run_backtest({"BTC": pair(frame)}, cfg())


def test_real_signals_execute_valid_impulse_breakout(monkeypatch) -> None:
    # A valid v5.1 breakout (decisive body + volume surge + trending LONG regime)
    # flows through the real ``generate_signals`` and opens exactly one trade.
    frame = _v51_indicator_frame()
    result = _run_with_real_signals(monkeypatch, frame)
    assert result.total_trades == 1
    assert result.trades[0].side == "LONG"


def test_real_signals_reject_weak_body_breakout(monkeypatch) -> None:
    # A doji-like breakout bar (no body) fails the v5.1 impulse filter, so the
    # real signal engine emits nothing and the engine opens no trades.
    frame = _v51_indicator_frame(breakout_body=0.0)
    result = _run_with_real_signals(monkeypatch, frame)
    assert result.total_trades == 0
    assert result.final_equity == pytest.approx(result.initial_deposit)


def test_real_signals_reject_low_volume_breakout(monkeypatch) -> None:
    # A low-volume breakout bar (volume <= 1.35 * SMA(20)) fails the impulse
    # filter and is rejected by the real signal engine.
    frame = _v51_indicator_frame(breakout_volume=1.0)
    result = _run_with_real_signals(monkeypatch, frame)
    assert result.total_trades == 0


def test_real_signals_reject_bear_regime_long(monkeypatch) -> None:
    # A LONG whose close sits below the slow EMA(400) (or whose ADX(14) regime is
    # non-trending) fails the v5.1 asymmetric macro confirmation and is rejected.
    below_ema400 = _v51_indicator_frame(ema400=103.0)
    assert _run_with_real_signals(monkeypatch, below_ema400).total_trades == 0

    weak_trend = _v51_indicator_frame(adx_14=5.0)
    assert _run_with_real_signals(monkeypatch, weak_trend).total_trades == 0

