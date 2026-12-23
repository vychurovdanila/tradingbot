"""Unit tests for :mod:`bot.backtest.signals` (indicators & Strategy v5.0)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from bot.backtest.signals import (
    BB_PERIOD,
    BB_STD_MULT,
    EMA_FAST,
    EMA_MACRO,
    EMA_SLOPE_LOOKBACK,
    EMA_SLOW,
    FUNDING_LONG_MAX,
    FUNDING_SHORT_MIN,
    IMPULSE_BODY_ATR_MULT,
    IMPULSE_VOL_MULT,
    LONG_ADX_MIN,
    MACRO_EMA_PERIOD,
    PULLBACK_ATR_MULT,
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


def signal_frame() -> pd.DataFrame:
    # Strategy v5.1 layout: all bar conditions live on shift(1) and the signal
    # fires on the following bar (executed at that bar's open). Open interest
    # rises on the breakout bar so the v5.0 ``oi_up`` confirmation passes, and
    # the breakout bar carries a decisive body + volume spike plus a trending
    # macro regime so the v5.1 ``F_ULTIMATE`` impulse and asymmetric LONG macro
    # filters pass.
    n = 60
    frame = flat_5m(n)
    frame["close"] = 100.0
    frame["bb_upper"] = 101.0
    frame["bb_lower"] = 99.0
    frame["ema20"] = 101.5  # > ema50 -> uptrend
    frame["ema50"] = 100.0
    # Macro uptrend (v4.5): EMA(200) below the close *and* rising over 24 bars.
    frame["ema200"] = np.linspace(96.0, 98.0, n)
    # v5.1 asymmetric LONG macro filter: EMA(400) below the close and ADX(14)
    # above the trend-strength floor.
    frame["ema400"] = 97.0
    frame["adx_14"] = 30.0
    # v5.1 impulse filter: a flat ATR(14) of 1.0 makes the body threshold 0.55.
    frame["atr_1h"] = 1.0
    frame["squeeze_on"] = False
    frame["vol_breakout"] = False
    frame["oi_buildup"] = True
    # v5.0 OI confirmation: flat OI everywhere except a rising step on bar 40
    # (strictly above bar 39), so ``(oi > oi.shift(1)).shift(1)`` is True at the
    # signal bar (index 41).
    frame["open_interest"] = 100.0
    frame["funding_rate"] = 0.0
    # Breakout bar at index 40: close above the upper band + volume expansion,
    # the prior bar (index 39) was compressed, and OI ticks up. The bar body
    # (|close - open| = 2.0) clears 0.55 * ATR and its volume (2.0) clears
    # 1.35 * SMA(20) so the v5.1 impulse filter passes.
    frame.loc[40, ["close", "bb_upper", "bb_lower", "vol_breakout"]] = [
        102.0,
        101.0,
        99.0,
        True,
    ]
    frame.loc[40, "open"] = 100.0
    frame.loc[40, "volume"] = 2.0
    frame.loc[40, "squeeze_on"] = True
    frame.loc[40, "open_interest"] = 110.0
    return frame


def short_frame() -> pd.DataFrame:
    frame = signal_frame()
    frame["ema20"] = 98.5  # < ema50 -> downtrend
    # Macro downtrend (v4.5): EMA(200) above the close *and* falling over 24 bars.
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
        # v4.5: a flat/negative EMA(200) 24-bar slope suppresses the LONG.
        (signal_frame, 40, "ema200", 96.5),
        # v5.0: flat open interest on the signal bar suppresses the LONG.
        (signal_frame, 40, "open_interest", 100.0),
        # v5.1 impulse: a doji-like breakout bar (no body) is rejected.
        (signal_frame, 40, "open", 102.0),
        # v5.1 impulse: a low-volume breakout bar is rejected.
        (signal_frame, 40, "volume", 1.0),
        # v5.1 asymmetric LONG macro: a close below EMA(400) is rejected.
        (signal_frame, 40, "ema400", 103.0),
        # v5.1 asymmetric LONG macro: a non-trending ADX regime is rejected.
        (signal_frame, 40, "adx_14", LONG_ADX_MIN - 1.0),
        (short_frame, 40, "squeeze_on", False),  # prior bar must be compressed
        (short_frame, 40, "close", 99.5),  # needs a close below the lower band
        (short_frame, 40, "vol_breakout", False),  # needs the volume breakout
        (short_frame, 40, "oi_buildup", False),  # needs OI build-up
        (short_frame, 40, "funding_rate", FUNDING_SHORT_MIN - 0.0001),  # - funding
        (short_frame, 40, "ema20", 101.0),  # needs the downtrend filter
        (short_frame, 40, "ema200", 96.0),  # needs the macro downtrend filter
        # v4.5: a flat/positive EMA(200) 24-bar slope suppresses the SHORT.
        (short_frame, 40, "ema200", 101.5),
        # v5.0: flat open interest on the signal bar suppresses the SHORT.
        (short_frame, 40, "open_interest", 100.0),
        # v5.1 impulse: a doji-like breakout bar (no body) is rejected.
        (short_frame, 40, "open", 97.0),
        # v5.1 impulse: a low-volume breakout bar is rejected.
        (short_frame, 40, "volume", 1.0),
    ],
)
def test_filters_suppress_signal(
    factory: Callable[[], pd.DataFrame], index: int, column: str, value: float
) -> None:
    frame = factory()
    frame.loc[index, column] = value
    assert generate_signals(frame).iloc[41] == 0


def test_ema200_slope_filter_blocks_counter_trend_breakouts() -> None:
    # v4.5: the 24-bar EMA(200) slope must confirm the macro direction on the
    # *closed* signal bar. The slope window is measured on shift(1) values.
    assert EMA_SLOPE_LOOKBACK == 24
    assert generate_signals(signal_frame()).iloc[41] == 1  # rising macro trend
    assert generate_signals(short_frame()).iloc[41] == -1  # falling macro trend

    # A rising close above the upper band in a *flat* macro trend must not fire.
    flat_up = signal_frame()
    flat_up["ema200"] = 98.0  # constant -> zero slope, still below the close
    assert generate_signals(flat_up).iloc[41] == 0

    # The slope is measured 24 bars back: forcing the close bar's EMA(200) below
    # its 24-bar-ago value kills the LONG even though it stays under the close.
    # shift(1 + 24) on bar 40 reads index 40 - 1 - 24 = 15.
    reversed_up = signal_frame()
    reversed_up.loc[40, "ema200"] = float(signal_frame()["ema200"].iloc[15]) - 1.0
    assert generate_signals(reversed_up).iloc[41] == 0

    # Symmetrically, a flat macro trend must suppress the SHORT.
    flat_down = short_frame()
    flat_down["ema200"] = 101.0  # constant -> zero slope, still above the close
    assert generate_signals(flat_down).iloc[41] == 0


def test_oi_up_filter_confirms_rising_open_interest() -> None:
    # v5.0: rising open interest on the *closed* signal bar is required. The
    # breakout bar (index 40) steps OI up above index 39, so the LONG/SHORT fire.
    assert PULLBACK_ATR_MULT == pytest.approx(0.20)
    assert generate_signals(signal_frame()).iloc[41] == 1
    assert generate_signals(short_frame()).iloc[41] == -1

    # Holding OI flat on the breakout bar (no rise vs index 39) suppresses both.
    flat_oi_up = signal_frame()
    flat_oi_up.loc[40, "open_interest"] = 100.0
    assert generate_signals(flat_oi_up).iloc[41] == 0

    flat_oi_down = short_frame()
    flat_oi_down.loc[40, "open_interest"] = 100.0
    assert generate_signals(flat_oi_down).iloc[41] == 0

    # A falling OI on the signal bar (index 40) likewise suppresses the signal.
    falling = signal_frame()
    falling.loc[40, "open_interest"] = 90.0
    assert generate_signals(falling).iloc[41] == 0

    # The OI filter is evaluated on shift(1): OI on the *signal* bar (41) is
    # irrelevant; only the comparison on the closed bar 40 vs 39 matters.
    shifted = signal_frame()
    shifted.loc[41, "open_interest"] = 1.0  # bump on the entry bar, ignored
    assert generate_signals(shifted).iloc[41] == 1


def test_impulse_filter_rejects_weak_body_and_low_volume() -> None:
    # v5.1 ``F_ULTIMATE``: the closed breakout bar must show both a volume surge
    # (> 1.35 * SMA(20)) and a decisive body (|close - open| > 0.55 * ATR).
    assert IMPULSE_VOL_MULT == pytest.approx(1.35)
    assert IMPULSE_BODY_ATR_MULT == pytest.approx(0.55)
    assert generate_signals(signal_frame()).iloc[41] == 1
    assert generate_signals(short_frame()).iloc[41] == -1

    # A doji-like breakout bar (open == close -> zero body) is rejected.
    weak_body = signal_frame()
    weak_body.loc[40, "open"] = 102.0
    assert generate_signals(weak_body).iloc[41] == 0

    # A body exactly at the threshold (0.55 * ATR = 0.55) is not enough (strict >).
    at_threshold = signal_frame()
    at_threshold.loc[40, "open"] = 102.0 - IMPULSE_BODY_ATR_MULT * 1.0
    assert generate_signals(at_threshold).iloc[41] == 0

    # A low-volume breakout bar (volume <= 1.35 * SMA(20)) is rejected.
    low_volume = signal_frame()
    low_volume.loc[40, "volume"] = IMPULSE_VOL_MULT * 1.0  # == threshold, strict >
    assert generate_signals(low_volume).iloc[41] == 0

    # The SHORT side is gated by the same impulse filter.
    weak_short = short_frame()
    weak_short.loc[40, "open"] = 97.0
    assert generate_signals(weak_short).iloc[41] == 0


def test_long_macro_filter_is_asymmetric() -> None:
    # v5.1: only LONG entries require Close > EMA(400) and ADX(14) >= 22.0.
    assert MACRO_EMA_PERIOD == 400
    assert LONG_ADX_MIN == pytest.approx(22.0)
    assert generate_signals(signal_frame()).iloc[41] == 1

    # A close below EMA(400) suppresses the LONG.
    below_ema400 = signal_frame()
    below_ema400.loc[40, "ema400"] = 103.0
    assert generate_signals(below_ema400).iloc[41] == 0

    # A non-trending ADX regime (below the floor) suppresses the LONG.
    weak_trend = signal_frame()
    weak_trend.loc[40, "adx_14"] = LONG_ADX_MIN - 1.0
    assert generate_signals(weak_trend).iloc[41] == 0

    # ADX exactly at the floor passes (>= comparison).
    at_floor = signal_frame()
    at_floor.loc[40, "adx_14"] = LONG_ADX_MIN
    assert generate_signals(at_floor).iloc[41] == 1

    # The gate is asymmetric: a SHORT fires even when the close sits above the
    # EMA(400) and the ADX regime is weak, since neither leg applies to SHORT.
    bear_regime = short_frame()
    bear_regime.loc[40, "ema400"] = 90.0  # close (97) still above EMA(400)
    bear_regime.loc[40, "adx_14"] = 5.0  # non-trending
    assert generate_signals(bear_regime).iloc[41] == -1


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
        "ema200",
        "ema400",
        "adx_14",
        "bb_upper",
        "bb_width",
        "squeeze_on",
        "vol_breakout",
        "atr_1h",
    ):
        assert column in out.columns
    signals = generate_signals(out)
    assert signals.dtype == np.int8
    assert len(signals) == len(out)
    assert not out["atr_1h"].isna().all()
    assert not out["adx_14"].isna().all()



