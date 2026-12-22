"""Indicator computation and Strategy v5.0 signal generation for backtesting.

Implements the ``1H`` Volatility Squeeze Breakout logic. The strategy trades a
Bollinger-band volatility *squeeze* that releases with a volume-backed breakout
in the direction of the ``EMA(20)/EMA(50)`` trend, gated by a slow ``EMA(200)``
macro-trend filter plus a ``24``-bar ``EMA(200)`` slope confirmation (v4.5)
that suppresses counter-trend false breakouts, while open interest builds up
*and is rising* (v5.0 ``OI``-confirmed filter) and funding stays non-adverse.
Everything is derived strictly from *closed* bars to guarantee zero look-ahead
bias:

* ``df_15m`` is resampled onto the ``1h`` timeline (``label="left"``,
  ``closed="left"``) to build the OHLCV bars the indicators are computed on.
* ``df_5m`` supplies the ``open_interest`` / ``funding_rate`` flow features,
  merged backward as-of onto the ``1H`` bars.
* Every bar condition in :func:`generate_signals` is shifted by ``shift(1)``, so
  a signal emitted at bar ``i`` uses data strictly up to the close of the
  already-closed ``1H`` bar ``i-1`` and is executed at bar ``i``'s open.

Strategy v5.0 entries are limit orders placed ``PULLBACK_ATR_MULT`` ``ATR``
*behind* the signal bar's close (a pullback retracement), filled by the engine
at a Maker fee; the ``OI``-confirmed filter requires open interest on the closed
signal bar to exceed its value one bar earlier.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "ATR_PERIOD",
    "BB_PERIOD",
    "BB_STD_MULT",
    "EMA_FAST",
    "EMA_MACRO",
    "EMA_SLOPE_LOOKBACK",
    "EMA_SLOW",
    "FUNDING_LONG_MAX",
    "FUNDING_SHORT_MIN",
    "INDICATOR_COLUMNS",
    "OI_LOOKBACK",
    "PULLBACK_ATR_MULT",
    "RESAMPLE_RULE",
    "SQUEEZE_LOOKBACK",
    "SQUEEZE_QUANTILE",
    "VOL_BREAKOUT_MULT",
    "VOL_SMA_WINDOW",
    "compute_indicators",
    "generate_signals",
]

# --- indicator parameters (Strategy v5.0) ---------------------------------
RESAMPLE_RULE: str = "1h"  # resample the 15m frame onto the 1H timeline
EMA_FAST: int = 20  # fast EMA lookback on the 1H frame (trend filter)
EMA_SLOW: int = 50  # slow EMA lookback on the 1H frame (trend filter)
EMA_MACRO: int = 200  # macro-trend EMA lookback on the 1H frame (v4.5 filter)
EMA_SLOPE_LOOKBACK: int = 24  # 24-bar (24h) slope window for the EMA(200) filter (v4.5)
BB_PERIOD: int = 20  # Bollinger-band lookback on the 1H frame
BB_STD_MULT: float = 2.0  # Bollinger bands sit at mid +/- this many stds
SQUEEZE_LOOKBACK: int = 100  # rolling window for the band-width quantile
SQUEEZE_MIN_PERIODS: int = 20  # minimum bars before the squeeze is defined
SQUEEZE_QUANTILE: float = 0.30  # band width must sit in the bottom 30% quantile
OI_LOOKBACK: int = 24  # rolling window for the open-interest average
OI_MIN_PERIODS: int = 5  # minimum bars before the OI average is defined
VOL_SMA_WINDOW: int = 20  # rolling window for the volume average
VOL_BREAKOUT_MULT: float = 1.8  # volume must exceed this multiple of its SMA
ATR_PERIOD: int = 14  # Wilder ATR lookback on the 1H frame

# --- entry parameters (Strategy v5.0) ------------------------------------
# Limit-entry pullback: the resting limit order sits this many ATRs *behind*
# the signal bar's close (below it for LONG, above it for SHORT) and is filled
# by the engine at a Maker fee when the next bar retraces to it.
PULLBACK_ATR_MULT: float = 0.20

# --- signal thresholds (Strategy v5.0) -----------------------------------
FUNDING_LONG_MAX: float = 0.0003  # LONG allowed while funding <= this level
FUNDING_SHORT_MIN: float = -0.0003  # SHORT allowed while funding >= this level


# Indicator columns written onto the 1H frame.
INDICATOR_COLUMNS: tuple[str, ...] = (
    "ema20",
    "ema50",
    "ema200",
    "bb_mid",
    "bb_std",
    "bb_upper",
    "bb_lower",
    "bb_width",
    "squeeze_on",
    "oi_buildup",
    "vol_breakout",
    "atr_1h",
)



def _require_columns(df: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Raise ``ValueError`` if any of ``required`` is missing from ``df``."""
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")


def _resample_1h(df_15m: pd.DataFrame) -> pd.DataFrame:
    """Resample the ``15m`` frame onto the ``1h`` timeline without look-ahead.

    ``df_15m["timestamp"]`` (ms UTC) is converted to a UTC datetime index and
    resampled to ``1h`` with ``label="left"`` / ``closed="left"`` so a bar is
    stamped at the *open* of the hour and only aggregates bars that closed at or
    before its right edge. Empty bars are dropped and the integer ``timestamp``
    (ms UTC, hour open) is restored so the frame stays merge-compatible with the
    ``5m`` flow features.
    """
    bars = df_15m.copy()
    bars.index = pd.to_datetime(bars["timestamp"], unit="ms", utc=True)

    agg = bars.resample(RESAMPLE_RULE, label="left", closed="left").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    agg = agg.dropna(subset=["open", "high", "low", "close"])

    # ``volume`` may be absent on a context-only frame: keep it optional.
    if "volume" not in df_15m.columns:
        agg = agg.drop(columns=["volume"])

    agg["timestamp"] = (
        agg.index.tz_convert("UTC")
        .tz_localize(None)
        .astype("datetime64[ms]")
        .astype("int64")
    )
    return agg.reset_index(drop=True)


def _merge_flow_features(df: pd.DataFrame, df_5m: pd.DataFrame) -> pd.DataFrame:
    """Merge ``open_interest`` / ``funding_rate`` from the 5m frame as-of.

    Each feature is merged backward on the integer ``timestamp`` (ms UTC) so a
    ``1H`` bar only ever sees a ``5m`` observation stamped at or before its open.
    When a column is missing the frame defaults to ``open_interest = NaN`` and
    ``funding_rate = 0.0``.
    """
    bars = df.sort_values("timestamp").reset_index(drop=True)

    stamped_5m = df_5m.copy()
    stamped_5m["timestamp"] = stamped_5m["timestamp"].astype("int64")
    stamped_5m = stamped_5m.sort_values("timestamp")

    features = []
    for name in ("open_interest", "funding_rate"):
        if name in stamped_5m.columns:
            right = stamped_5m[["timestamp", name]].dropna(subset=[name])
            merged = pd.merge_asof(
                bars[["timestamp"]],
                right,
                on="timestamp",
                direction="backward",
            )
            features.append(merged[name])
        else:
            default = np.nan if name == "open_interest" else 0.0
            features.append(pd.Series(default, index=bars.index, name=name))

    ma = pd.concat(features, axis=1)
    ma.index = bars.index
    bars["open_interest"] = ma["open_interest"]
    bars["funding_rate"] = ma["funding_rate"]
    return bars


def _atr_1h(
    high: pd.Series, low: pd.Series, close: pd.Series, period: int = ATR_PERIOD
) -> pd.Series:
    """Return Wilder's Average True Range over ``period`` ``1H`` bars."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False).mean()


def compute_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
    """Return the ``1H`` frame enriched with Strategy v5.0 indicator columns.

    The ``15m`` frame is resampled onto the ``1h`` timeline and the ``5m`` flow
    features (``open_interest`` / ``funding_rate``) are merged backward on
    ``timestamp``. Adds ``ema20``, ``ema50``, ``ema200``, ``bb_mid``, ``bb_std``,
    ``bb_upper``, ``bb_lower``, ``bb_width``, ``squeeze_on``, ``oi_buildup``,
    ``vol_breakout`` and ``atr_1h``. The input frames are not mutated.
    """
    _require_columns(df_5m, ("timestamp",))
    _require_columns(df_15m, ("timestamp", "open", "high", "low", "close"))

    bars = _resample_1h(df_15m)
    bars = _merge_flow_features(bars, df_5m)

    close = bars["close"]
    volume = bars.get("volume", pd.Series(np.nan, index=bars.index))

    # --- Trend filter ----------------------------------------------------
    bars["ema20"] = close.ewm(span=EMA_FAST, adjust=False).mean()
    bars["ema50"] = close.ewm(span=EMA_SLOW, adjust=False).mean()
    # Macro-trend filter: a slow EMA(200) that gates the direction of trade.
    bars["ema200"] = close.ewm(span=EMA_MACRO, adjust=False).mean()

    # --- Bollinger bands & squeeze ---------------------------------------
    bars["bb_mid"] = close.rolling(BB_PERIOD).mean()
    bars["bb_std"] = close.rolling(BB_PERIOD).std()
    bars["bb_upper"] = bars["bb_mid"] + BB_STD_MULT * bars["bb_std"]
    bars["bb_lower"] = bars["bb_mid"] - BB_STD_MULT * bars["bb_std"]
    bars["bb_width"] = (bars["bb_upper"] - bars["bb_lower"]) / bars["bb_mid"]

    # Compression is evaluated on the bar *immediately prior* to the breakout.
    squeezed = bars["bb_width"] <= bars["bb_width"].rolling(
        SQUEEZE_LOOKBACK, min_periods=SQUEEZE_MIN_PERIODS
    ).quantile(SQUEEZE_QUANTILE)
    bars["squeeze_on"] = squeezed.shift(1).astype("boolean").fillna(False).astype(bool)

    # --- Open-interest build-up ------------------------------------------
    oi = bars["open_interest"]
    if oi.notna().any():
        oi_avg = oi.rolling(OI_LOOKBACK, min_periods=OI_MIN_PERIODS).mean()
        bars["oi_buildup"] = (oi > oi_avg).fillna(True).astype(bool)
    else:
        bars["oi_buildup"] = True

    # --- Volume breakout -------------------------------------------------
    vol_avg = volume.rolling(VOL_SMA_WINDOW).mean()
    bars["vol_breakout"] = (volume > VOL_BREAKOUT_MULT * vol_avg).astype(bool)

    # --- Volatility context ----------------------------------------------
    bars["atr_1h"] = _atr_1h(bars["high"], bars["low"], close)

    return bars


def generate_signals(df: pd.DataFrame) -> pd.Series:
    """Return a ``pd.Series`` of signals (``1`` LONG, ``-1`` SHORT, ``0`` flat).

    ``df`` must carry the ``1H`` indicator columns produced by
    :func:`compute_indicators` plus ``open_interest`` and ``funding_rate``. Every
    bar condition is evaluated on ``shift(1)`` values so a signal emitted at bar
    ``i`` uses data strictly up to the close of the already-closed ``1H`` bar
    ``i-1`` and is executed at bar ``i``'s open (zero look-ahead). The v4.5
    macro-trend filter additionally requires the ``EMA(200)`` slope over the last
    :data:`EMA_SLOPE_LOOKBACK` bars to confirm the trade direction (rising for
    ``LONG``, falling for ``SHORT``), eliminating counter-trend false breakouts.
    The v5.0 ``OI``-confirmed filter requires open interest on the closed signal
    bar to exceed its value one bar earlier (``oi_up``, ``shift(1)``); when the
    open-interest series is missing the filter renders permissive. The returned
    series is ``int8``-typed and index-aligned with ``df``.
    """
    _require_columns(
        df,
        (
            "close",
            "bb_upper",
            "bb_lower",
            "ema20",
            "ema50",
            "ema200",
            "squeeze_on",
            "vol_breakout",
            "oi_buildup",
            "open_interest",
            "funding_rate",
        ),
    )

    # --- Prior-bar conditions (the most recently closed 1H bar) ----------
    squeeze_on = df["squeeze_on"].shift(1, fill_value=False)
    vol_breakout = df["vol_breakout"].shift(1, fill_value=False)
    oi_buildup = df["oi_buildup"].shift(1, fill_value=True)
    # v5.0 OI confirmation: OI on the closed signal bar must be *rising*
    # (strictly above its previous bar value). Evaluated on shift(1) and a
    # permissive default so a missing OI series never blocks the signal.
    oi_up = (df["open_interest"] > df["open_interest"].shift(1)).shift(1).fillna(True)
    close = df["close"].shift(1)
    bb_upper = df["bb_upper"].shift(1)
    bb_lower = df["bb_lower"].shift(1)
    ema20 = df["ema20"].shift(1)
    ema50 = df["ema50"].shift(1)
    ema200 = df["ema200"].shift(1)
    # v4.5 macro-trend slope: EMA(200) measured 24 closed 1H bars ago.
    ema200_slope = df["ema200"].shift(1 + EMA_SLOPE_LOOKBACK)
    funding = df["funding_rate"].shift(1)

    # LONG: squeezed range breaks above the upper band in a *rising* macro trend.
    long_cond = (
        squeeze_on
        & (close > bb_upper)
        & (ema20 > ema50)
        & (close > ema200)
        & (ema200 > ema200_slope)
        & vol_breakout
        & oi_buildup
        & oi_up
        & (funding <= FUNDING_LONG_MAX)
    )

    # SHORT: squeezed range breaks below the lower band in a *falling* macro trend.
    short_cond = (
        squeeze_on
        & (close < bb_lower)
        & (ema20 < ema50)
        & (close < ema200)
        & (ema200 < ema200_slope)
        & vol_breakout
        & oi_buildup
        & oi_up
        & (funding >= FUNDING_SHORT_MIN)
    )

    signals = pd.Series(0, index=df.index, dtype="int8")
    signals[long_cond.fillna(False)] = 1
    signals[short_cond.fillna(False)] = -1
    return signals

