"""Unit tests for :mod:`bot.backtest.signals` (indicators & Strategy v3.0)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from bot.backtest.signals import (
    ATR_PERIOD,
    EMA_FAST,
    EMA_SLOW,
    OI_DELTA_THRESHOLD,
    VWAP_STD_WINDOW,
    compute_indicators,
    generate_signals,
)

BAR = 5 * 60_000
MIDNIGHT = 1_700_006_400_000  # 2023-11-15T00:00:00Z


def row(ts: int, o: float, h: float, low: float, c: float, v: float, **extra: float) -> dict:
    base: dict[str, float | int] = {
        "timestamp": ts, "open": o, "high": h, "low": low, "close": c, "volume": v,
    }
    base.update(extra)
    return base


def flat_5m(n: int, **extra: float) -> pd.DataFrame:
    rows = [row(MIDNIGHT + i * BAR, 100.0, 100.0, 100.0, 100.0, 1.0, **extra) for i in range(n)]
    return pd.DataFrame(rows)


def flat_15m(n: int, last: float = 100.0) -> pd.DataFrame:
    prices = [100.0] * (n - 1) + [last]
    return pd.DataFrame(
        {
            "timestamp": [MIDNIGHT + i * 15 * 60_000 for i in range(n)],
            "open": prices, "high": [p + 1 for p in prices],
            "low": [p - 1 for p in prices], "close": prices,
        }
    )


def test_vwap_resets_at_utc_midnight_and_uses_typical_price() -> None:
    # Two bars before midnight and two after: the second session must reset.
    df = pd.DataFrame(
        [
            row(MIDNIGHT - 2 * BAR, 100, 101, 99, 100, 1),
            row(MIDNIGHT - BAR, 200, 201, 199, 200, 1),
            row(MIDNIGHT, 50, 51, 49, 50, 1),
            row(MIDNIGHT + BAR, 60, 61, 59, 60, 1),
        ]
    )
    out = compute_indicators(df, flat_15m(1))
    assert out["vwap"].iloc[1] == pytest.approx(150.0)  # day-1 cumulative
    assert out["vwap"].iloc[2] == pytest.approx(50.0)  # day-2 resets
    assert out["vwap"].iloc[3] == pytest.approx(55.0)
    # Typical price: tp = (120 + 60 + 90) / 3 = 90.
    single = compute_indicators(pd.DataFrame([row(MIDNIGHT, 90, 120, 60, 90, 2)]), flat_15m(1))
    assert single["vwap"].iloc[0] == pytest.approx(90.0)


def test_volume_spike_and_vwap_std() -> None:
    rows = [row(MIDNIGHT + i * BAR, 100, 100, 100, 100, 1.0) for i in range(20)]
    rows.append(row(MIDNIGHT + 20 * BAR, 100, 100, 100, 100, 100.0))
    out = compute_indicators(pd.DataFrame(rows), flat_15m(1))
    assert out["vol_sma20"].iloc[19] == pytest.approx(1.0)
    assert not bool(out["vol_spike"].iloc[19])
    assert bool(out["vol_spike"].iloc[20])
    # Flat prices -> zero deviation once the std window is filled.
    flat = compute_indicators(flat_5m(VWAP_STD_WINDOW), flat_15m(1))
    assert flat["vwap_std"].iloc[-1] == pytest.approx(0.0)


def test_oi_delta_lookback_and_default() -> None:
    df = pd.DataFrame(
        [
            row(MIDNIGHT + i * BAR, 100, 100, 100, 100, 1, open_interest=oi)
            for i, oi in enumerate([100.0, 100.0, 100.0, 90.0])
        ]
    )
    out = compute_indicators(df, flat_15m(1))
    assert out["oi_delta"].iloc[3] == pytest.approx(-0.10)  # (90 - 100) / 100
    # Missing open_interest -> constant fallback of -0.02.
    plain = compute_indicators(flat_5m(4), flat_15m(1))
    assert (plain["oi_delta"] == -0.02).all()


def test_funding_rate_fallback_when_column_absent() -> None:
    # No ``funding_rate`` column: ``compute_indicators`` must inject a neutral
    # 0.0 so the downstream signal layer never fails on a missing column.
    out = compute_indicators(flat_5m(60), flat_15m(1))
    assert "funding_rate" in out.columns
    assert (out["funding_rate"] == 0.0).all()

    # ``generate_signals`` then runs on the enriched frame without raising and
    # returns an aligned ``int8`` series (a neutral funding is never blocking).
    signals = generate_signals(out)
    assert signals.dtype == np.int8
    assert signals.index.equals(out.index)
    assert len(signals) == len(out)


def test_atr_15m_no_lookahead_and_shifted_close() -> None:
    # ATR(14) needs 14 closed 15m candles; early 5m bars stay NaN.
    out = compute_indicators(flat_5m(48), flat_15m(ATR_PERIOD + 1))
    assert out["atr_15m"].iloc[0:3].isna().all()
    # 14th candle closes at 03:30 (5m index 42): ATR is now warm (~2 wide).
    assert out["atr_15m"].iloc[42] == pytest.approx(2.0, abs=0.5)
    # A huge *last* candle (closes 03:45 == index 45) must not leak backwards:
    # the 03:30 bar still sees only the calm candles, the 03:45 bar jumps.
    leak = compute_indicators(flat_5m(48), flat_15m(ATR_PERIOD + 1, last=500.0))
    assert leak["atr_15m"].iloc[42] == pytest.approx(2.0, abs=0.5)
    assert leak["atr_15m"].iloc[45] > 20.0


def trend_15m(n: int, rising: bool) -> pd.DataFrame:
    """Return ``n`` 15m bars monotonically rising or falling (EMA50 vs EMA200)."""
    step = 1.0 if rising else -1.0
    closes = [100.0 + step * i for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": [MIDNIGHT + i * 15 * 60_000 for i in range(n)],
            "open": closes, "high": [c + 1 for c in closes],
            "low": [c - 1 for c in closes], "close": closes,
        }
    )


def test_trend_dir_from_ema50_ema200_on_15m() -> None:
    # A rising 15m series puts EMA50 above EMA200 -> trend_dir == 1; a falling
    # series flips it to -1. The merge is by close time, so the 5m bar at
    # 15m-close k only ever sees 15m bars 0..k-1.
    assert EMA_FAST < EMA_SLOW
    warm = EMA_SLOW + 5
    up = compute_indicators(flat_5m(warm * 3), trend_15m(warm, rising=True))
    assert up["trend_dir"].iloc[-1] == 1
    down = compute_indicators(flat_5m(warm * 3), trend_15m(warm, rising=False))
    assert down["trend_dir"].iloc[-1] == -1
    # The first 5m bar has no closed 15m context yet -> flat (0), never NaN.
    assert "trend_dir" in up.columns
    assert up["trend_dir"].iloc[0] == 0


def test_trend_dir_no_lookahead_when_last_15m_bar_flips() -> None:
    # The last 15m bar (index n-1) closes at n*15m; 5m bars *before* that close
    # time must not see it. Compare a calm series against one whose final 15m
    # bar is crashed: every 5m bar at/before index (n-1)*3 keeps trend_dir == 1.
    n = EMA_SLOW + 5
    calm = trend_15m(n, rising=True)
    crashed = calm.copy()
    crashed.loc[n - 1, ["open", "high", "low", "close"]] = [1.0, 1.0, 1.0, 1.0]
    out_calm = compute_indicators(flat_5m(n * 3), calm)
    out_crash = compute_indicators(flat_5m(n * 3), crashed)
    # The final 15m bar closes at n*15m == index (n*3 - 3) on the 5m grid + 15m;
    # 5m bars strictly before that remain identical (no retroactive leak).
    boundary = (n - 1) * 3  # first 5m bar at/after the last 15m bar's open
    assert (out_calm["trend_dir"].iloc[:boundary] == out_crash["trend_dir"].iloc[:boundary]).all()
    assert out_calm["trend_dir"].iloc[-1] == 1



def signal_frame() -> pd.DataFrame:
    # Strategy v3.0 single-bar layout: the shakeout bar is the most recently
    # closed bar (shift(1)) and the signal fires on the following bar.
    frame = flat_5m(60)
    frame["vwap"] = 100.0
    frame["vwap_std"] = 1.0
    frame["vol_spike"] = False
    frame["oi_delta"] = -0.02
    frame["funding_rate"] = 0.0
    frame["trend_dir"] = 1  # uptrend: LONG pullback shakeout is allowed
    # Shakeout bar at index 40: low pierces vwap - 1.5*std, close back above
    # vwap - 1.2*std, with a volume spike.
    frame.loc[40, ["low", "high", "close"]] = [98.0, 101.0, 99.0]
    frame.loc[40, "vol_spike"] = True
    return frame


def short_frame() -> pd.DataFrame:
    frame = signal_frame()
    frame["trend_dir"] = -1  # downtrend: SHORT rally shakeout is allowed
    # Shakeout bar at index 40: high pierces vwap + 1.5*std, close back below
    # vwap + 1.2*std.
    frame.loc[40, ["high", "low", "close"]] = [102.0, 99.0, 101.0]
    return frame


def test_long_and_short_triggers() -> None:
    # Signal fires one bar after the shakeout bar (executed at its open).
    assert generate_signals(signal_frame()).iloc[41] == 1
    assert generate_signals(short_frame()).iloc[41] == -1


@pytest.mark.parametrize(
    ("factory", "index", "column", "value"),
    [
        (signal_frame, 40, "vol_spike", False),  # shakeout requires a spike
        (signal_frame, 40, "oi_delta", -0.001),  # OI must contract below -0.003
        (signal_frame, 40, "funding_rate", 0.0005),  # LONG blocked by + funding
        (signal_frame, 40, "trend_dir", -1),  # LONG needs an uptrend filter
        (short_frame, 40, "vol_spike", False),  # shakeout requires a spike
        (short_frame, 40, "oi_delta", -0.001),  # OI must contract below -0.003
        (short_frame, 40, "funding_rate", -0.0005),  # SHORT blocked by - funding
        (short_frame, 40, "trend_dir", 1),  # SHORT needs a downtrend filter
    ],
)
def test_filters_suppress_signal(
    factory: Callable[[], pd.DataFrame], index: int, column: str, value: float
) -> None:
    frame = factory()
    frame.loc[index, column] = value
    assert generate_signals(frame).iloc[41] == 0


def test_shakeout_requires_wick_and_reclaim_on_same_bar() -> None:
    # A wick that pierces the band but closes back outside the reclaim band is
    # not a valid shakeout: the single bar must both spike out and reclaim.
    frame = signal_frame()
    frame.loc[40, ["low", "close"]] = [98.0, 98.0]  # close stays below -1.2σ
    assert generate_signals(frame).iloc[41] == 0


def test_shakeout_requires_wick_beyond_band() -> None:
    # No pierce of the -1.5σ band -> no LONG even with the reclaim and filters.
    frame = signal_frame()
    frame.loc[40, "low"] = 99.0  # above vwap - 1.5*std (98.5)
    assert generate_signals(frame).iloc[41] == 0


def test_oi_threshold_constant_matches_spec() -> None:
    # The OI contraction threshold is the v3.0 -0.3% level.
    assert OI_DELTA_THRESHOLD == pytest.approx(-0.003)


def test_signals_flat_without_shakeout_dtype_and_index() -> None:
    frame = signal_frame()
    frame.loc[40, "low"] = 99.5  # wick fails to pierce the 1.5*std band
    signals = generate_signals(frame)
    assert (signals == 0).all()
    assert signals.dtype == np.int8
    assert signals.index.equals(frame.index)


