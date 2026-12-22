# Strategy v4.0 — 1H Volatility Squeeze Breakout with ATR Trailing Stop

Formal specification for the Strategy v4.0 engine on **Bybit USDT Linear Perpetuals**.

- Status: Specification (draft for implementation)
- Version: `4.0`
- Market type: USDT-margined linear perpetual futures (Bybit)
- Trading mode: Multi-hour trend-continuation after a volatility-squeeze breakout, managed by an ATR trailing stop
- Timezone reference: **UTC** for every timestamp, reset, and daily boundary

---

## 1. Universe

The strategy trades a fixed whitelist of five high-liquidity USDT linear perpetuals:

| # | Symbol (ccxt) | Notes |
|---|---------------|-------|
| 1 | `BTC/USDT:USDT` | Reference asset, lowest volatility |
| 2 | `ETH/USDT:USDT` | Major alt |
| 3 | `SOL/USDT:USDT` | High-beta alt |
| 4 | `XRP/USDT:USDT` | High-beta alt |
| 5 | `SUI/USDT:USDT` | High-beta alt |

- Symbols are rendered in ccxt unified format (`BASE/QUOTE:SETTLE`).
- No other instruments are eligible; the universe is static for v4.0.
- All symbols share one identical parameter set (no per-symbol tuning in v4.0).

---

## 2. Timeframes

| Timeframe | Role |
|-----------|------|
| `15m` | Source bars, resampled to the `1H` signal timeline (OHLCV, `EMA`, Bollinger bands, volume, `ATR`) |
| `5m`  | Flow features only: `open_interest` and `funding_rate`, merged as-of onto the `1H` bars |
| `1H`  | Signal evaluation, entry, exit and trailing management |

- The `15m` frame is resampled onto the `1H` timeline with `label="left"` / `closed="left"`,
  so a `1H` bar is stamped at the **open** of the hour and aggregates only `15m` bars that
  closed at or before its right edge. Empty hours are dropped.
- The `5m` flow features are merged backward with `pandas.merge_asof(direction="backward")`,
  so a `1H` bar only ever sees a `5m` observation stamped at or before its open.
- Signal evaluation consumes **closed bars only** (the `1H` bar at index `i-1` relative to
  the decision moment); the currently forming bar is never used. Zero look-ahead.

---

## 3. Indicators

All indicators are computed on closed `1H` bars.

### 3.1 Trend filter — `EMA(20)`/`EMA(50)` on `1H`

- Directional regime filter derived from the `1H` EMA cross.

```
EMA20 = EMA(Close, span=20)       # on 1H closes
EMA50 = EMA(Close, span=50)       # on 1H closes
trend_dir =  1   if EMA20 > EMA50   (uptrend)
trend_dir = -1   if EMA20 < EMA50   (downtrend)
trend_dir =  0   otherwise           (warming up / flat)
```

- `EMA` is the standard exponential moving average (`adjust=False`).
- `LONG` setups require `EMA20 > EMA50`; `SHORT` setups require `EMA20 < EMA50`.

### 3.2 Bollinger bands & squeeze on `1H`

- Bollinger bands and their normalised width define the volatility compression.

```
bb_mid   = SMA(Close, 20)
bb_std   = StdDev(Close, 20)
bb_upper = bb_mid + 2.0 * bb_std
bb_lower = bb_mid - 2.0 * bb_std
bb_width = (bb_upper - bb_lower) / bb_mid
```

- Squeeze flag: the band width on the bar **immediately prior** to the breakout must sit in
  the bottom quantile of its trailing window.

```
squeeze_on = (bb_width <= quantile(bb_width, 0.30, window=100, min_periods=20)).shift(1)
```

- The rolling window is `100` `1H` bars with a `20`-bar warm-up; the flag is shifted by one
  bar so it refers to the already-closed bar.

### 3.3 Volume breakout on `1H`

- Flags abnormal participation on the breakout bar.

```
vol_breakout = (Volume > 1.8 * SMA(Volume, 20))
```

- `SMA(Volume, 20)` is the simple moving average of the 20 preceding closed `1H` bars.

### 3.4 Open-interest build-up

- Confirms that open interest is building rather than unwinding.

```
oi_buildup = (OI > SMA(OI, window=24, min_periods=5))
```

- When `open_interest` is unavailable the flag defaults to `True` (neutral).

### 3.5 Funding rate

- Latest funding rate at decision time, as a signed fraction
  (e.g. `0.0001` = `0.01%`).

### 3.6 ATR(14) on `1H`

- Wilder's ATR with period `14` on `1H` candles; drives both the stop and the target.

```
TR_i = max(High_i - Low_i, |High_i - Close_{i-1}|, |Low_i - Close_{i-1}|)
atr_1h = Wilder_EMA(TR, period=14)
```

- Consumed only on completed `1H` bars (see §2).

---

## 4. Entry Rules

A signal is evaluated on a **single closed `1H` bar** (`T`, the most recently closed bar). That
bar must **release a volatility squeeze** — a close beyond the Bollinger band with a volume
breakout, in the direction of the `EMA(20)/EMA(50)` trend — while open interest builds up and
funding stays non-adverse. The signal is emitted at bar `T` and executed at bar `T + 1`'s open.

### 4.1 LONG (uptrend squeeze breakout)

| # | Condition |
|---|-----------|
| 1 | Squeeze (`T-1`): `squeeze_on == True` (prior bar's band width in the bottom 30% quantile) |
| 2 | Breakout (`T`): `Close > bb_upper` |
| 3 | Trend (`T`): `EMA20 > EMA50` |
| 4 | Volume (`T`): `vol_breakout == True` |
| 5 | Flow (`T`): `oi_buildup == True` |
| 6 | Funding (`T`): `Funding Rate <= 0.0003` (`+0.03%`) |

### 4.2 SHORT (downtrend squeeze breakout)

| # | Condition |
|---|-----------|
| 1 | Squeeze (`T-1`): `squeeze_on == True` |
| 2 | Breakout (`T`): `Close < bb_lower` |
| 3 | Trend (`T`): `EMA20 < EMA50` |
| 4 | Volume (`T`): `vol_breakout == True` |
| 5 | Flow (`T`): `oi_buildup == True` |
| 6 | Funding (`T`): `Funding Rate >= -0.0003` (`-0.03%`) |

- Rationale: a compressed range (low band width) that releases with a volume-backed break in
  the direction of the prevailing trend, confirmed by rising open interest and non-adverse
  funding, marks a continuation entry.

### 4.3 Entry execution

- Entry price: market fill on the `1H` bar **immediately after** the signal bar (`T + 1`)'s `open`.
- Sizing is derived in §5.2; leverage is capped at `3.0x`.

---

## 5. Risk & Execution

### 5.1 Risk parameters

| Parameter | Value |
|-----------|-------|
| Risk per trade | `1.0%` of current equity (`$10` on `$1,000`) |
| Max leverage | `3.0x` |
| Max concurrent positions | `2` |
| Daily UTC kill-switch | `-3.0%` of session-start equity |

- **Kill-switch**: if realized + unrealized intraday P&L reaches `-3.0%` of the equity at
  `00:00 UTC`, all positions are closed at market and no new entries are taken until the
  next `00:00 UTC` reset.

### 5.2 Position sizing

```
stop_dist_pct = max(0.008, (2.0 * atr_1h) / entry_price)   # see §5.3
size_usd      = min(equity * risk_per_trade / stop_dist_pct, equity * max_leverage)
qty           = size_usd / entry_price
```

- Only **`2`** positions may be open concurrently; a third signal is skipped.

### 5.3 Stop-Loss

Distance from entry, floored at `0.8%` of price, scaled by the closed signal bar's `atr_1h`:

```
stop_dist_pct = max(0.008, (2.0 * atr_1h) / entry_price)
```

- Stop is placed at `entry * (1 - stop_dist_pct)` for LONG and `entry * (1 + stop_dist_pct)` for SHORT.
- `atr_1h` is taken from bar `T` (the closed signal bar), never the entry bar.

### 5.4 Take-Profit & Trailing Stop

| Target | Size | Price | Post-action |
|--------|------|-------|-------------|
| `TP1` | `50%` | `entry ± 2.5 * atr_1h` (toward entry direction) | Move stop to breakeven, arm the trailing stop |
| Trailing | `50%` (remainder) | ratcheting `2.0 * atr_1h` from the running extreme | Close on the trailing stop |

- LONG: `TP1 = entry + 2.5 * atr_1h`; SHORT: `TP1 = entry - 2.5 * atr_1h`.
- On `TP1` fill, the stop is moved to the entry price (breakeven, fees excluded) and the
  trailing peak is initialised (`trail_extreme = high` for LONG, `low` for SHORT).
- After `TP1`, on each closed `1H` bar the peak is advanced
  (`trail_extreme = max(trail_extreme, high)` for LONG; `min(trail_extreme, low)` for SHORT)
  and the stop is ratcheted **forward only**:

```
LONG:  sl = max(sl, trail_extreme - 2.0 * atr_1h)
SHORT: sl = min(sl, trail_extreme + 2.0 * atr_1h)
```

- A trailing-stop fill after `TP1` is booked with the `TP1+TRAIL` exit reason.

### 5.5 Intrabar exit order (conservative)

On each `1H` bar the exits are evaluated in a fixed, worst-case order:

1. `SL` — the protective stop is checked first (a bar that touches both the stop and `TP1`
   is treated as a stop-out; `TP1+TRAIL` is used when `TP1` was already hit).
2. `TP1` — if not yet filled and the bar touches `entry ± 2.5 * atr_1h`, close half, move the
   stop to breakeven and arm the trailing stop.
3. Trailing stop — ratchet the ATR trailing stop on the remainder and close if it is touched.
4. Time-stop — see §5.6.

### 5.6 Time-Stop

- If the position survives **36** `1H` bars (**36h**) in trade, close the remaining size at the
  bar's `close`. The reason is `TP1+TIME` when `TP1` was hit, otherwise `TIME`.

### 5.7 Backtest friction

- `0.08%` per side, `0.16%` round-trip, applied to notional on entry and exit
  (includes fees + slippage assumption). No friction is modelled separately.

---

## 6. Data & Outputs

| Item | Path (default) |
|------|----------------|
| Raw OHLCV / OI / funding | `data/raw` |
| Backtest reports | `data/reports` |

- Backtest configuration is defined by `bot/app/core/backtest_config.py`
  (`BacktestConfig`) and loaded from environment / `.env` (UTF-8).
- Defaults: `initial_deposit=1000.0`, `risk_per_trade=0.01`, `max_leverage=3.0`,
  `daily_stop_pct=0.03`, `max_open_positions=2`, `fee_slippage_per_side=0.0008`.
- The HTML report is written to `data/reports/backtest_v4.html` by default.

---

## 7. Non-Goals (v4.0)

- No shorting of assets outside the §1 universe.
- No multi-timeframe parameter sweeps / per-symbol tuning.
- No overnight-flat requirement; a position may be held across the UTC boundary subject to the
  §5.6 time-stop or the §5.1 kill-switch.

