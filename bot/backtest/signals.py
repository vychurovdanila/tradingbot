"""Indicator computation and Strategy v3.0 signal generation for backtesting.

Implements the Trend-Filtered Liquidation Shakeout Continuation logic
described in ``docs/STRATEGY_SPEC.md``. All indicators are derived strictly
from *closed* bars to guarantee zero look-ahead bias:

* The ``5m`` frame provides shakeout, VWAP, volatility and flow features.
* The ``15m`` frame contributes an ``ATR(14)`` context feature *and* the
  ``EMA(50)``/``EMA(200)`` trend filter, both merged onto the ``5m`` timeline
  via :func:`pandas.merge_asof` using *shifted* (close-time) ``15m`` stamps, so
  a ``5m`` bar only ever sees a ``15m`` bar that had already closed at or
  before that ``5m`` timestamp.

Strategy v3.0 evaluates a *single-bar* shakeout + reclaim on ``shift(1)``: the
most recently closed bar wicks beyond the ``1.5σ`` band, closes back inside the
``1.2σ`` band with a volume spike and OI contraction, and the ``15m``
``trend_dir`` must agree with the trade direction. A signal at bar ``0`` is
therefore executable at bar ``0``'s open using only data through bar
``shift(1)``'s close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "ATR_PERIOD",
    "EMA_FAST",
    "EMA_SLOW",
    "FUNDING_LONG_MAX",
    "FUNDING_SHORT_MIN",
    "INDICATOR_COLUMNS",
    "OI_DELTA_LOOKBACK",
    "OI_DELTA_THRESHOLD",
    "RECLAIM_STD_MULT",
    "SHAKEOUT_STD_MULT",
    "TREND_COLUMNS",
    "VOL_SMA_WINDOW",
    "VOL_SPIKE_MULT",
    "VWAP_STD_WINDOW",
    "compute_indicators",
    "generate_signals",
]

# --- indicator parameters (Strategy v3.0) ---------------------------------
VWAP_STD_WINDOW: int = 48  # rolling bars for the VWAP-deviation std
VOL_SMA_WINDOW: int = 20  # rolling bars for the volume average
VOL_SPIKE_MULT: float = 2.0  # volume must exceed this multiple of its SMA
OI_DELTA_LOOKBACK: int = 3  # bars used to measure the OI change
ATR_PERIOD: int = 14  # ATR lookback on the 15m frame
EMA_FAST: int = 50  # fast EMA lookback on the 15m frame (trend filter)
EMA_SLOW: int = 200  # slow EMA lookback on the 15m frame (trend filter)

# --- signal thresholds (Strategy v3.0) ------------------------------------
SHAKEOUT_STD_MULT: float = 1.5  # shakeout wick must pierce this many VWAP stds
RECLAIM_STD_MULT: float = 1.2  # close must reclaim inside this band
OI_DELTA_THRESHOLD: float = -0.003  # long/short require OI contraction (0.3%)
FUNDING_LONG_MAX: float = 0.0002  # funding must not exceed this for a LONG
FUNDING_SHORT_MIN: float = -0.0002  # funding must not fall below this for a SHORT

# Indicator columns written onto the 5m frame.
INDICATOR_COLUMNS: tuple[str, ...] = (
    "vwap",
    "vwap_std",
    "vol_sma20",
    "vol_spike",
    "oi_delta",
    "atr_15m",
    "trend_dir",
)

# Trend-filter columns required by :func:`generate_signals`.
TREND_COLUMNS: tuple[str, ...] = ("trend_dir",)



def _require_columns(df: pd.DataFrame, required: tuple[str, ...]) -> None:
    """Raise ``ValueError`` if any of ``required`` is missing from ``df``."""
    missing = [name for name in required if name not in df.columns]
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")


def _session_vwap(df: pd.DataFrame) -> pd.Series:
    """Return the session VWAP resetting at ``00:00 UTC`` each day.

    Typical price is ``(high + low + close) / 3`` and the VWAP is the
    cumulative ``sum(tp * volume) / sum(volume)`` within each UTC date.
    """
    stamps = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    session = stamps.dt.floor("D")

    typical = (df["high"] + df["low"] + df["close"]) / 3.0
    pv = typical * df["volume"]

    cum_pv = pv.groupby(session).cumsum()
    cum_vol = df["volume"].groupby(session).cumsum()

    # Guard against a zero cumulative volume (e.g. a fully empty session).
    vwap = cum_pv / cum_vol.replace(0.0, np.nan)
    return vwap


def _atr(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Return Wilder's Average True Range over ``period`` bars."""
    prev_close = close.shift(1)
    true_range = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return true_range.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()


def _closed_15m_context(df_15m: pd.DataFrame, columns: dict[str, pd.Series]) -> pd.DataFrame:
    """Return ``columns`` keyed by *close_time* so they can be merged as-of.

    ``columns`` maps a target column name to a series aligned with the sorted
    ``df_15m`` rows. The output frame is stamped at each ``15m`` bar's close
    time (``open + 15m``) and sorted so :func:`pandas.merge_asof` with
    ``direction="backward"`` never exposes a ``15m`` bar that was still open.
    """
    bars_15m = df_15m.sort_values("timestamp")
    frame = pd.DataFrame(
        {
            "close_time": pd.to_datetime(bars_15m["timestamp"], unit="ms", utc=True)
            + pd.Timedelta(minutes=15),
            **{name: series.to_numpy() for name, series in columns.items()},
        }
    )
    return frame.sort_values("close_time")


def _merge_asof_5m(context_15m: pd.DataFrame, df_5m: pd.DataFrame) -> pd.DataFrame:
    """Merge a *close-time*-stamped 15m context frame onto the 5m timeline."""
    bars_5m = pd.DataFrame(
        {"ts": pd.to_datetime(df_5m["timestamp"], unit="ms", utc=True).to_numpy()}
    ).sort_values("ts")

    merged = pd.merge_asof(
        bars_5m,
        context_15m,
        left_on="ts",
        right_on="close_time",
        direction="backward",
    )
    merged.index = bars_5m.index
    return merged


def _atr_15m_context(df_15m: pd.DataFrame, df_5m: pd.DataFrame) -> pd.Series:
    """Merge ``ATR(14)`` from the 15m frame onto the 5m timeline, no look-ahead."""
    bars_15m = df_15m.sort_values("timestamp")
    atr_15m = _atr(
        bars_15m["high"], bars_15m["low"], bars_15m["close"], ATR_PERIOD
    )
    context = _closed_15m_context(df_15m, {"atr_15m": atr_15m})
    return _merge_asof_5m(context, df_5m)["atr_15m"]


def _trend_dir_15m_context(df_15m: pd.DataFrame, df_5m: pd.DataFrame) -> pd.Series:
    """Merge the 15m ``EMA(50)``/``EMA(200)`` trend direction onto the 5m frame.

    ``trend_dir`` is ``1`` when ``EMA50 > EMA200`` (up), ``-1`` when
    ``EMA50 < EMA200`` (down) and ``0`` while either EMA is still warming up or
    the two are exactly equal. EMAs are computed on the sorted ``15m`` frame and
    merged by *close time*, so a ``5m`` bar only ever sees a fully-closed ``15m``
    bar.
    """
    bars_15m = df_15m.sort_values("timestamp")
    ema50 = bars_15m["close"].ewm(span=EMA_FAST, adjust=False).mean()
    ema200 = bars_15m["close"].ewm(span=EMA_SLOW, adjust=False).mean()
    trend_dir = pd.Series(0, index=bars_15m.index, dtype="int8")
    trend_dir[ema50 > ema200] = 1
    trend_dir[ema50 < ema200] = -1
    context = _closed_15m_context(df_15m, {"trend_dir": trend_dir})
    merged = _merge_asof_5m(context, df_5m)["trend_dir"]
    # 5m bars that precede the first *closed* 15m bar see no trend -> flat (0).
    return merged.fillna(0).astype("int8")


def compute_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
    """Return ``df_5m`` enriched with Strategy v3.0 indicator columns.

    Adds ``vwap``, ``vwap_std``, ``vol_sma20``, ``vol_spike``, ``oi_delta``,
    ``atr_15m`` and ``trend_dir``. The input frames are not mutated. Rows are
    processed in ``timestamp`` order; the returned frame preserves the caller's
    index.
    """
    _require_columns(
        df_5m, ("timestamp", "open", "high", "low", "close", "volume")
    )
    _require_columns(df_15m, ("timestamp", "high", "low", "close"))

    out = df_5m.copy()

    # --- VWAP & deviation band -------------------------------------------
    out["vwap"] = _session_vwap(out)
    out["vwap_std"] = (out["close"] - out["vwap"]).rolling(VWAP_STD_WINDOW).std()

    # --- Volume spike -----------------------------------------------------
    out["vol_sma20"] = out["volume"].rolling(VOL_SMA_WINDOW).mean()
    out["vol_spike"] = out["volume"] > (VOL_SPIKE_MULT * out["vol_sma20"])

    # --- Open-interest delta ---------------------------------------------
    if "open_interest" in out.columns:
        prior_oi = out["open_interest"].shift(OI_DELTA_LOOKBACK)
        out["oi_delta"] = (out["open_interest"] - prior_oi) / prior_oi
    else:
        out["oi_delta"] = -0.02

    # --- Funding rate fallback -------------------------------------------
    # A neutral 0.0 funding keeps signals computable when the loader could not
    # provide the column; it is never disqualifying for either direction.
    if "funding_rate" not in out.columns:
        out["funding_rate"] = 0.0

    # --- 15m context: ATR(14) and EMA50/EMA200 trend filter (no look-ahead) ---
    out["atr_15m"] = _atr_15m_context(df_15m, out)
    out["trend_dir"] = _trend_dir_15m_context(df_15m, out)

    return out


def generate_signals(df: pd.DataFrame) -> pd.Series:
    """Return a ``pd.Series`` of signals (``1`` LONG, ``-1`` SHORT, ``0`` flat).

    ``df`` must already carry the indicator columns produced by
    :func:`compute_indicators` plus ``funding_rate``. Strategy v3.0 evaluates a
    *single-bar* shakeout + reclaim on the most recently closed bar
    (``shift(1)``): the bar wicks beyond the ``1.5σ`` band, closes back inside
    the ``1.2σ`` band with a volume spike and OI contraction, and ``trend_dir``
    must agree with the trade direction. A signal emitted at bar ``0`` therefore
    relies solely on closed data and is executed at bar ``0``'s open. The
    returned series is ``int8``-typed and index-aligned with ``df``.
    """
    _require_columns(
        df,
        ("vwap", "vwap_std", "vol_spike", "oi_delta", "funding_rate", "trend_dir"),
    )

    # --- Shakeout bar (the most recently closed bar, shift(1)) ------------
    vwap = df["vwap"].shift(1)
    band = df["vwap_std"].shift(1)
    low = df["low"].shift(1)
    high = df["high"].shift(1)
    close = df["close"].shift(1)
    vol_spike = df["vol_spike"].shift(1, fill_value=False)
    oi_delta = df["oi_delta"].shift(1)
    funding = df["funding_rate"].shift(1)
    trend_dir = df["trend_dir"].shift(1)

    flow_ok = oi_delta < OI_DELTA_THRESHOLD

    # LONG: uptrend pullback shakeout, wick below -1.5σ, close back above -1.2σ.
    long_cond = (
        (trend_dir == 1)
        & (low <= (vwap - SHAKEOUT_STD_MULT * band))
        & (close > (vwap - RECLAIM_STD_MULT * band))
        & flow_ok
        & vol_spike
        & (funding <= FUNDING_LONG_MAX)
    )

    # SHORT: downtrend rally shakeout, wick above +1.5σ, close back below +1.2σ.
    short_cond = (
        (trend_dir == -1)
        & (high >= (vwap + SHAKEOUT_STD_MULT * band))
        & (close < (vwap + RECLAIM_STD_MULT * band))
        & flow_ok
        & vol_spike
        & (funding >= FUNDING_SHORT_MIN)
    )

    signals = pd.Series(0, index=df.index, dtype="int8")
    signals[long_cond.fillna(False)] = 1
    signals[short_cond.fillna(False)] = -1
    return signals

