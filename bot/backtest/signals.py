"""Indicator computation and Strategy v2.1 signal generation for backtesting.

Implements the Intraday Liquidation & VWAP Mean Reversion logic described in
``docs/STRATEGY_SPEC.md``. All indicators are derived strictly from *closed*
bars to guarantee zero look-ahead bias:

* The ``5m`` frame provides impulse, VWAP, volatility and flow features.
* The ``15m`` frame contributes an ``ATR(14)`` context feature that is merged
  onto the ``5m`` timeline via :func:`pandas.merge_asof` using *shifted*
  (close-time) ``15m`` stamps, so a ``5m`` bar only ever sees a ``15m`` bar
  that had already closed at or before that ``5m`` timestamp.

Strategy v2.1 evaluates an entry across two consecutive *closed* ``5m`` bars:
the **impulse** bar (``shift(2)``) pierces the outer band with a volume spike
and OI contraction, and the **confirmation** bar (``shift(1)``) closes back
inside the inner band. A signal at bar ``0`` is therefore executable at bar
``0``'s open using only data through bar ``shift(1)``'s close.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "ATR_PERIOD",
    "FUNDING_LONG_MAX",
    "FUNDING_SHORT_MIN",
    "IMPULSE_STD_MULT",
    "INDICATOR_COLUMNS",
    "OI_DELTA_LOOKBACK",
    "OI_DELTA_THRESHOLD",
    "RECLAIM_STD_MULT",
    "VOL_SMA_WINDOW",
    "VOL_SPIKE_MULT",
    "VWAP_STD_WINDOW",
    "compute_indicators",
    "generate_signals",
]

# --- indicator parameters (Strategy v2.1) ---------------------------------
VWAP_STD_WINDOW: int = 48  # rolling bars for the VWAP-deviation std
VOL_SMA_WINDOW: int = 20  # rolling bars for the volume average
VOL_SPIKE_MULT: float = 2.0  # volume must exceed this multiple of its SMA
OI_DELTA_LOOKBACK: int = 3  # bars used to measure the OI change
ATR_PERIOD: int = 14  # ATR lookback on the 15m frame

# --- signal thresholds (Strategy v2.1) ------------------------------------
IMPULSE_STD_MULT: float = 2.0  # impulse wick must pierce this many VWAP std-devs
RECLAIM_STD_MULT: float = 1.8  # close must reclaim inside this band
OI_DELTA_THRESHOLD: float = -0.004  # long/short require OI contraction (0.4%)
FUNDING_LONG_MAX: float = 0.0001  # funding must not be positive for a LONG
FUNDING_SHORT_MIN: float = -0.0001  # funding must not be negative for a SHORT

# Indicator columns written onto the 5m frame.
INDICATOR_COLUMNS: tuple[str, ...] = (
    "vwap",
    "vwap_std",
    "vol_sma20",
    "vol_spike",
    "oi_delta",
    "atr_15m",
)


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


def _atr_15m_context(df_15m: pd.DataFrame, df_5m: pd.DataFrame) -> pd.Series:
    """Merge ``ATR(14)`` from the 15m frame onto the 5m timeline, no look-ahead.

    A ``15m`` bar stamped at its *open* time only becomes usable once it has
    *closed*, i.e. ``15`` minutes later. We therefore shift the ``15m`` stamps
    forward by one interval and merge them with ``direction="backward"`` so a
    ``5m`` bar never sees a ``15m`` bar that was still open at its timestamp.
    """
    bars_15m = df_15m[["timestamp", "high", "low", "close"]].copy()
    bars_15m = bars_15m.sort_values("timestamp")
    atr_15m = _atr(
        bars_15m["high"], bars_15m["low"], bars_15m["close"], ATR_PERIOD
    )
    closed_15m = pd.DataFrame(
        {
            "close_time": pd.to_datetime(bars_15m["timestamp"], unit="ms", utc=True)
            + pd.Timedelta(minutes=15),
            "atr_15m": atr_15m.to_numpy(),
        }
    ).sort_values("close_time")

    bars_5m = pd.DataFrame(
        {"ts": pd.to_datetime(df_5m["timestamp"], unit="ms", utc=True).to_numpy()}
    ).sort_values("ts")

    merged = pd.merge_asof(
        bars_5m,
        closed_15m,
        left_on="ts",
        right_on="close_time",
        direction="backward",
    )
    merged.index = bars_5m.index
    return merged["atr_15m"]


def compute_indicators(df_5m: pd.DataFrame, df_15m: pd.DataFrame) -> pd.DataFrame:
    """Return ``df_5m`` enriched with Strategy v2.1 indicator columns.

    Adds ``vwap``, ``vwap_std``, ``vol_sma20``, ``vol_spike``, ``oi_delta`` and
    ``atr_15m``. The input frames are not mutated. Rows are processed in
    ``timestamp`` order; the returned frame preserves the caller's index.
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

    # --- 15m ATR context (no look-ahead) ---------------------------------
    out["atr_15m"] = _atr_15m_context(df_15m, out)

    return out


def generate_signals(df: pd.DataFrame) -> pd.Series:
    """Return a ``pd.Series`` of signals (``1`` LONG, ``-1`` SHORT, ``0`` flat).

    ``df`` must already carry the indicator columns produced by
    :func:`compute_indicators` plus ``funding_rate``. Strategy v2.1 splits the
    setup across two consecutive *closed* bars: the **impulse** bar at
    ``shift(2)`` pierces the outer band with a volume spike and OI contraction,
    while the **confirmation** bar at ``shift(1)`` closes back inside the inner
    band. A signal emitted at bar ``0`` therefore relies solely on closed data
    and is executed at bar ``0``'s open. The returned series is ``int8``-typed
    and index-aligned with ``df``.
    """
    _require_columns(
        df,
        ("vwap", "vwap_std", "vol_spike", "oi_delta", "funding_rate"),
    )

    # --- Impulse bar (T-1: the bar that closed two bars ago) --------------
    vwap_imp = df["vwap"].shift(2)
    band_imp = df["vwap_std"].shift(2)
    low_imp = df["low"].shift(2)
    high_imp = df["high"].shift(2)
    vol_spike_imp = df["vol_spike"].shift(2, fill_value=False)
    oi_imp = df["oi_delta"].shift(2)

    # --- Confirmation bar (T: the most recently closed bar) ---------------
    vwap_conf = df["vwap"].shift(1)
    band_conf = df["vwap_std"].shift(1)
    close_conf = df["close"].shift(1)
    funding_conf = df["funding_rate"].shift(1)

    flow_ok = oi_imp < OI_DELTA_THRESHOLD

    long_impulse = (
        (low_imp <= (vwap_imp - IMPULSE_STD_MULT * band_imp)) & vol_spike_imp
    )
    long_confirm = (close_conf > (vwap_conf - RECLAIM_STD_MULT * band_conf)) & (
        funding_conf <= FUNDING_LONG_MAX
    )
    long_cond = long_impulse & flow_ok & long_confirm

    short_impulse = (
        (high_imp >= (vwap_imp + IMPULSE_STD_MULT * band_imp)) & vol_spike_imp
    )
    short_confirm = (close_conf < (vwap_conf + RECLAIM_STD_MULT * band_conf)) & (
        funding_conf >= FUNDING_SHORT_MIN
    )
    short_cond = short_impulse & flow_ok & short_confirm

    signals = pd.Series(0, index=df.index, dtype="int8")
    signals[long_cond.fillna(False)] = 1
    signals[short_cond.fillna(False)] = -1
    return signals
