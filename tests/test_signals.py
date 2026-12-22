"""Unit tests for :mod:`bot.backtest.signals` (indicators & Strategy v4.3)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from bot.backtest.signals import (
    ADX_MIN,
    ADX_PERIOD,
    BB_PERIOD,
    BB_STD_MULT,
    EMA_FAST,
    EMA_MACRO,
    EMA_SLOPE_LOOKBACK,
    EMA_SLOW,
    FUNDING_LONG_MAX,
    FUNDING_SHORT_MIN,
    SQUEEZE_MIN_PERIODS,
    VOL_BREAKOUT_MULT,
    VOL_SMA_WINDOW,
    compute_indicators,
    generate_signals,
)

BAR = 5 * 60_000
MIDNIGHT = 1_700_006_400_000  # 2023-11-15T00:00:00Z


def hour15(n: int) -> pd.DataFrame:
    """Return ``n`` consecutive 15m bars covering ``n / 4`` whole hours."""
    stamps = [MIDNIGHT + i * 15 * 60_000 for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": [100.0] * n,
            "high": [101.0] * n,
            "low": [99.0] * n,
            "close": [100.0] * n,
            "volume": [10.0] * n,
        }
    )


def flat_5m(n: int, **extra: float) -> pd.DataFrame:
    rows = [
        {
            "timestamp": MIDNIGHT + i * BAR,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "volume": 1.0,
            **extra,
        }
        for i in range(n)
    ]
    return pd.DataFrame(rows)


def ramp_hours(n: int, step: float, volume: float = 10.0) -> pd.DataFrame:
    """Return ``n`` hourly bars drifting by ``step`` per hour (15m aggregated)."""
    stamps, opens, highs, lows, closes, vols = [], [], [], [], [], []
    for i in range(n):
        base = 100.0 + step * i
        for j in range(4):
            stamps.append(MIDNIGHT + (i * 4 + j) * 15 * 60_000)
            opens.append(base + step * j / 4.0)
            highs.append(base + step * j / 4.0 + 0.6)
            lows.append(base + step * j / 4.0 - 0.6)
            closes.append(base + step * j / 4.0)
            vols.append(volume if j == 3 else volume / 4.0)
    return pd.DataFrame(
        {
            "timestamp": stamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": vols,
        }
    )



def test_resample_15m_to_1h_ohlcv() -> None:
    # Four 15m bars in one hour aggregate into a single left-labelled 1H bar.
    bars15 = pd.DataFrame(
        {
            "timestamp": [MIDNIGHT + i * 15 * 60_000 for i in range(4)],
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [10.0, 20.0, 12.0, 13.0],
            "low": [10.0, 5.0, 12.0, 13.0],
            "close": [10.0, 11.0, 12.0, 14.0],
            "volume": [1.0, 2.0, 3.0, 4.0],
        }
    )
    out = compute_indicators(flat_5m(1), bars15)
    assert len(out) == 1
    assert out["timestamp"].iloc[0] == MIDNIGHT
    assert out["open"].iloc[0] == pytest.approx(10.0)
    assert out["high"].iloc[0] == pytest.approx(20.0)
    assert out["low"].iloc[0] == pytest.approx(5.0)
    assert out["close"].iloc[0] == pytest.approx(14.0)
    assert out["volume"].iloc[0] == pytest.approx(10.0)
    assert out["timestamp"].dtype == np.int64


def test_resample_drops_empty_hours() -> None:
    # An hour with no 15m data must not appear as a NaN bar on the 1H frame.
    bars15 = pd.DataFrame(
        {
            "timestamp": [MIDNIGHT, MIDNIGHT + 2 * 60 * 60_000],
            "open": [100.0, 200.0],
            "high": [101.0, 201.0],
            "low": [99.0, 199.0],
            "close": [100.0, 200.0],
            "volume": [10.0, 20.0],
        }
    )
    out = compute_indicators(flat_5m(1), bars15)
    assert len(out) == 2
    assert out["timestamp"].tolist() == [MIDNIGHT, MIDNIGHT + 2 * 60 * 60_000]
    assert out["volume"].tolist() == [10.0, 20.0]


def test_bollinger_band_and_width() -> None:
    # Bands are mid +/- 2 std; the width is the band range relative to the mid.
    bars15 = hour15(4 * (BB_PERIOD + 1))
    out = compute_indicators(flat_5m(1), bars15)
    close = out["close"]
    mid = close.rolling(BB_PERIOD).mean()
    last = out.iloc[-1]
    assert last["bb_mid"] == pytest.approx(mid.iloc[-1])
    assert last["bb_upper"] == pytest.approx(last["bb_mid"] + BB_STD_MULT * last["bb_std"])
    assert last["bb_lower"] == pytest.approx(last["bb_mid"] - BB_STD_MULT * last["bb_std"])
    assert last["bb_width"] == pytest.approx((last["bb_upper"] - last["bb_lower"]) / last["bb_mid"])
    # Equal EMA spans are distinct constants; EMA20 leads a rising series.
    assert EMA_FAST < EMA_SLOW < EMA_MACRO
    rising = compute_indicators(flat_5m(1), ramp_hours(BB_PERIOD + 2, step=2.0))
    assert rising["ema20"].iloc[-1] > rising["ema50"].iloc[-1]


def test_squeeze_on_detects_compression_on_prior_bar() -> None:
    # Calm one-hour bars keep the band width flat; the final two hours widen.
    # ``squeeze_on`` at bar i reflects the *prior* bar's compression (shift(1)).
    n = 4 * 50
    calm = compute_indicators(flat_5m(1), hour15(n))
    assert not bool(calm["squeeze_on"].iloc[0])  # no prior bar -> never squeezed
    assert bool(calm["squeeze_on"].iloc[-1])  # flat width sits in the low quantile
    # The flag can only arm once the band and the width quantile are both warm.
    assert int(calm["squeeze_on"].to_numpy().argmax()) == BB_PERIOD - 1 + SQUEEZE_MIN_PERIODS

    widened = hour15(n)
    widened.loc[widened.index[-8:], ["open", "high", "low", "close"]] = [
        100.0,
        210.0,
        190.0,
        200.0,
    ]
    out = compute_indicators(flat_5m(1), widened)
    # The bar before the widening still reports compression; once a wide bar sits
    # in the prior position the squeeze flag switches off.
    assert bool(out["squeeze_on"].iloc[-2])
    assert not bool(out["squeeze_on"].iloc[-1])


def test_oi_buildup_and_funding_fallbacks() -> None:
    # With open_interest present: buildup is True while OI runs above its mean.
    hours = 30
    bars15 = hour15(4 * hours)
    oi_frame = pd.DataFrame(
        {
            "timestamp": [MIDNIGHT + h * 60 * 60_000 for h in range(hours)],
            "open_interest": [100.0 + 10.0 * h for h in range(hours)],
            "funding_rate": 0.0001,
        }
    )
    out = compute_indicators(oi_frame, bars15)
    assert out["open_interest"].iloc[-1] == pytest.approx(100.0 + 10.0 * (hours - 1))
    assert bool(out["oi_buildup"].iloc[-1])

    # Missing open_interest -> NaN feature and a permissive ``oi_buildup``.
    plain = compute_indicators(flat_5m(30), bars15)
    assert plain["open_interest"].isna().all()
    assert plain["oi_buildup"].all()
    # Missing funding_rate -> neutral 0.0 fallback, never disqualifying.
    assert (plain["funding_rate"] == 0.0).all()
    assert plain["oi_buildup"].dtype == bool


def test_volume_breakout_flag() -> None:
    # A volume spike above 1.8x its 20-bar mean flags only on that bar.
    bars15 = ramp_hours(VOL_SMA_WINDOW + 2, step=0.0, volume=10.0)
    out = compute_indicators(flat_5m(1), bars15)
    assert not bool(out["vol_breakout"].iloc[VOL_SMA_WINDOW])

    spiked = ramp_hours(VOL_SMA_WINDOW + 2, step=0.0, volume=10.0)
    spiked.loc[spiked.index[-4:], "volume"] = 100.0
    out_sp = compute_indicators(flat_5m(1), spiked)
    assert bool(out_sp["vol_breakout"].iloc[-1])
    assert VOL_BREAKOUT_MULT == pytest.approx(1.8)




def _repeat_last(values: list[float], n: int) -> pd.Series:
    """Return a length-``n`` series filled with the last of ``values``.

    Injected ADX readings are held constant so the signal depends only on the
    one-bar ``shift(1)`` gate rather than on a local indicator ramp.
    """
    return pd.Series([values[-1]] * n, dtype=float)


def test_adx14_rises_with_trend_and_stays_flat_without_one() -> None:
    # v4.3: Wilder ADX(14) on the 1H frame. A clean one-directional ramp is a
    # textbook strong trend (smoothed ADX converges just under 100) while a
    # flat market has no direction at all (ADX == 0).
    strong = compute_indicators(flat_5m(1), ramp_hours(4 * ADX_PERIOD, step=1.0))
    # ``hour15`` needs four 15m bars per hour: two warm-up windows + a tail.
    flat = compute_indicators(flat_5m(1), hour15(4 * (2 * ADX_PERIOD + 4)))
    assert strong["adx_14"].iloc[-1] > 95.0
    assert flat["adx_14"].iloc[-1] == pytest.approx(0.0)
    # Once warm the ADX stays above the threshold and is monotone for a ramp.
    warm = strong["adx_14"].iloc[2 * ADX_PERIOD :]
    assert (warm > ADX_MIN).all()
    assert warm.is_monotonic_increasing
    assert flat["adx_14"].fillna(0.0).iloc[2 * ADX_PERIOD :].max() < ADX_MIN
    # The warm-up window (2 * period closed bars) stays undefined.
    assert strong["adx_14"].iloc[: 2 * ADX_PERIOD].isna().all()
    assert ADX_PERIOD == 14
    assert ADX_MIN == pytest.approx(20.0)


def signal_frame() -> pd.DataFrame:
    # Strategy v4.3 layout: all bar conditions live on shift(1) and the signal
    # fires on the following bar (executed at that bar's open).
    n = 60
    frame = flat_5m(n)
    frame["close"] = 100.0
    frame["bb_upper"] = 101.0
    frame["bb_lower"] = 99.0
    frame["ema20"] = 101.5  # > ema50 -> uptrend
    frame["ema50"] = 100.0
    # Macro uptrend (v4.2): EMA(200) below the close *and* rising over 12 bars.
    frame["ema200"] = np.linspace(96.0, 98.0, n)
    frame["squeeze_on"] = False
    frame["vol_breakout"] = False
    frame["oi_buildup"] = True
    frame["funding_rate"] = 0.0
    # v4.3: a strong ADX(14) reading (trending market) lets both directions
    # through; the filter itself is exercised by the dedicated ADX tests.
    frame["adx_14"] = _repeat_last([10.0, 25.0, 32.0], n)
    # Breakout bar at index 40: close above the upper band + volume expansion,
    # the prior bar (index 39) was compressed.
    frame.loc[40, ["close", "bb_upper", "bb_lower", "vol_breakout"]] = [
        102.0,
        101.0,
        99.0,
        True,
    ]
    frame.loc[40, "squeeze_on"] = True
    return frame


def short_frame() -> pd.DataFrame:
    frame = signal_frame()
    frame["ema20"] = 98.5  # < ema50 -> downtrend
    # Macro downtrend (v4.2): EMA(200) above the close *and* falling over 12 bars.
    frame["ema200"] = np.linspace(102.0, 100.0, len(frame))
    # Breakout bar at index 40: close below the lower band.
    frame.loc[40, ["close", "bb_upper", "bb_lower"]] = [97.0, 101.0, 99.0]
    return frame


def test_long_and_short_triggers() -> None:
    # The signal fires one bar after the breakout bar (executed at its open).
    assert generate_signals(signal_frame()).iloc[41] == 1
    assert generate_signals(short_frame()).iloc[41] == -1


def test_no_lookahead_signal_uses_prior_bar_only() -> None:
    # Replacing the breakout bar (index 40) with the *uncondition* version must
    # leave the signal at index 40 unchanged: it is evaluated on index 39.
    baseline = generate_signals(signal_frame())
    mutated = signal_frame()
    mutated.loc[40, ["close", "vol_breakout"]] = [100.0, False]
    assert generate_signals(mutated).iloc[40] == baseline.iloc[40] == 0
    # The signal at index 41 shifts with the modified bar 40 (prior-bar logic).
    assert generate_signals(mutated).iloc[41] == 0


@pytest.mark.parametrize(
    ("factory", "index", "column", "value"),
    [
        (signal_frame, 40, "squeeze_on", False),  # prior bar must be compressed
        (signal_frame, 40, "close", 100.5),  # needs a close above the upper band
        (signal_frame, 40, "vol_breakout", False),  # needs the volume breakout
        (signal_frame, 40, "oi_buildup", False),  # needs OI build-up
        (signal_frame, 40, "funding_rate", FUNDING_LONG_MAX + 0.0001),  # + funding
        (signal_frame, 40, "ema20", 99.0),  # needs the uptrend filter
        (signal_frame, 40, "ema200", 103.0),  # needs the macro uptrend filter
        # v4.2: a flat/negative EMA(200) 12-bar slope suppresses the LONG.
        (signal_frame, 40, "ema200", 96.5),
        # v4.3: a weak ADX(14) on the closed bar suppresses the LONG.
        (signal_frame, 40, "adx_14", ADX_MIN - 1.0),
        (short_frame, 40, "squeeze_on", False),  # prior bar must be compressed
        (short_frame, 40, "close", 99.5),  # needs a close below the lower band
        (short_frame, 40, "vol_breakout", False),  # needs the volume breakout
        (short_frame, 40, "oi_buildup", False),  # needs OI build-up
        (short_frame, 40, "funding_rate", FUNDING_SHORT_MIN - 0.0001),  # - funding
        (short_frame, 40, "ema20", 101.0),  # needs the downtrend filter
        (short_frame, 40, "ema200", 96.0),  # needs the macro downtrend filter
        # v4.2: a flat/positive EMA(200) 12-bar slope suppresses the SHORT.
        (short_frame, 40, "ema200", 101.5),
        # v4.3: a weak ADX(14) on the closed bar suppresses the SHORT.
        (short_frame, 40, "adx_14", ADX_MIN - 1.0),
    ],
)
def test_filters_suppress_signal(
    factory: Callable[[], pd.DataFrame], index: int, column: str, value: float
) -> None:
    frame = factory()
    frame.loc[index, column] = value
    assert generate_signals(frame).iloc[41] == 0


def test_ema200_slope_filter_blocks_counter_trend_breakouts() -> None:
    # v4.2: the 12-bar EMA(200) slope must confirm the macro direction on the
    # *closed* signal bar. The slope window is measured on shift(1) values.
    assert EMA_SLOPE_LOOKBACK == 12
    assert generate_signals(signal_frame()).iloc[41] == 1  # rising macro trend
    assert generate_signals(short_frame()).iloc[41] == -1  # falling macro trend

    # A rising close above the upper band in a *flat* macro trend must not fire.
    flat_up = signal_frame()
    flat_up["ema200"] = 98.0  # constant -> zero slope, still below the close
    assert generate_signals(flat_up).iloc[41] == 0

    # The slope is measured 12 bars back: forcing the close bar's EMA(200) below
    # its 12-bar-ago value kills the LONG even though it stays under the close.
    reversed_up = signal_frame()
    reversed_up.loc[40, "ema200"] = float(signal_frame()["ema200"].iloc[28]) - 1.0
    assert generate_signals(reversed_up).iloc[41] == 0

    # Symmetrically, a flat macro trend must suppress the SHORT.
    flat_down = short_frame()
    flat_down["ema200"] = 101.0  # constant -> zero slope, still above the close
    assert generate_signals(flat_down).iloc[41] == 0


def test_adx_filter_gates_both_directions_on_closed_bar() -> None:
    # v4.3: ADX(14) must exceed ADX_MIN on the *closed* signal bar for BOTH
    # LONG and SHORT. The gate is measured on shift(1) values.
    assert generate_signals(signal_frame()).iloc[41] == 1  # strong trend
    assert generate_signals(short_frame()).iloc[41] == -1

    weak_up = signal_frame()
    weak_up.loc[40, "adx_14"] = ADX_MIN - 5.0  # directionless range
    assert generate_signals(weak_up).iloc[41] == 0

    weak_down = short_frame()
    weak_down.loc[40, "adx_14"] = ADX_MIN - 5.0
    assert generate_signals(weak_down).iloc[41] == 0

    # Exactly at the threshold is not enough: the rule is strictly `>`.
    at_threshold = signal_frame()
    at_threshold.loc[40, "adx_14"] = ADX_MIN
    assert generate_signals(at_threshold).iloc[41] == 0

    # The gate reads the signal bar (index 40) only, never the execution bar,
    # so a weak reading on bar 41 cannot retract an emitted signal.
    strong_after = signal_frame()
    strong_after.loc[41, "adx_14"] = 0.0
    assert generate_signals(strong_after).iloc[41] == 1

    # Undefined (warm-up / NaN) ADX readings never let a signal through.
    nan_adx = signal_frame()
    nan_adx.loc[40, "adx_14"] = np.nan
    assert generate_signals(nan_adx).iloc[41] == 0


def test_signals_flat_without_breakout_dtype_and_index() -> None:
    frame = signal_frame()
    frame.loc[40, "close"] = 100.5  # no breakout -> stays flat everywhere
    signals = generate_signals(frame)
    assert (signals == 0).all()
    assert signals.dtype == np.int8
    assert signals.index.equals(frame.index)


def test_compute_indicators_end_to_end_runs_on_1h_frame() -> None:
    # A full 15m -> 1H run produces every indicator column on the 1H timeline
    # and feeds generate_signals without raising.
    out = compute_indicators(flat_5m(60), ramp_hours(BB_PERIOD + 10, step=1.0))
    assert out["timestamp"].dtype == np.int64
    for column in (
        "ema20",
        "ema50",
        "bb_upper",
        "bb_width",
        "squeeze_on",
        "vol_breakout",
        "atr_1h",
        "adx_14",
    ):
        assert column in out.columns
    signals = generate_signals(out)
    assert signals.dtype == np.int8
    assert len(signals) == len(out)
    assert not out["atr_1h"].isna().all()



