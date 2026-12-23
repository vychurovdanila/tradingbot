# Strategy v5.2 — 1H Volatility Squeeze Breakout with Impulse (`F_ULTIMATE`) & Asymmetric Macro Filters

Formal specification for the Strategy v5.2 engine on **Bybit USDT Linear Perpetuals**.

- Status: Final (production parameters validated)
- Version: `5.2`
- Market type: USDT-margined linear perpetual futures (Bybit)
- Trading mode: Multi-hour trend-continuation after a volatility-squeeze breakout, entered on a `0.20 * ATR` pullback limit order and managed by an ATR trailing stop
- Timezone reference: **UTC** for every timestamp, reset, and daily boundary

---

## 1. Universe

The strategy trades a fixed whitelist of the seven most liquid USDT linear perpetuals:

| # | Symbol (ccxt) | Notes |
|---|---------------|-------|
| 1 | `ETH/USDT:USDT` | Major alt, portfolio anchor |
| 2 | `SOL/USDT:USDT` | High-beta alt |
| 3 | `DOGE/USDT:USDT` | High-beta alt |
| 4 | `XRP/USDT:USDT` | High-beta alt |
| 5 | `ARB/USDT:USDT` | L2 / high-beta alt |
| 6 | `OP/USDT:USDT` | L2 / high-beta alt |
| 7 | `ADA/USDT:USDT` | High-beta alt |

- The universe is the **Alpha-7 portfolio** selected by the validation-stage portfolio
  optimization: the seven symbols below deliver the best risk-adjusted return as a basket,
  so `BTC/USDT:USDT` was dropped in favour of the higher-beta `DOGE/USDT:USDT` and the
  L2 names `ARB` / `OP` were added alongside `ADA`.
- Symbols are rendered in ccxt unified format (`BASE/QUOTE:SETTLE`).
- No other instruments are eligible; the universe is static for v5.2.
- All symbols share one identical parameter set (no per-symbol tuning in v5.2).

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

### 3.2 Macro trend filter — `EMA(200)` and its `24`-bar slope

- A slow `EMA(200)` regime filter that must agree with the trade direction, plus a
  `24`-bar slope confirmation that suppresses counter-trend breakouts.

```
EMA200       = EMA(Close, span=200)   # on 1H closes
EMA200_slope = EMA200.shift(24)       # EMA(200) measured 24 closed 1H bars earlier
```

- `LONG` requires `Close > EMA200` **and** `EMA200 > EMA200_slope` (rising macro trend).
- `SHORT` requires `Close < EMA200` **and** `EMA200 < EMA200_slope` (falling macro trend).
- The slope window `EMA_SLOPE_LOOKBACK = 24` bars (`24h`) is read on the already-closed
  signal bar (`shift(1)` relative to the decision moment).

### 3.3 Bollinger bands & squeeze on `1H`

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

### 3.4 Volume breakout on `1H`

- Flags abnormal participation on the breakout bar.

```
vol_breakout = (Volume > 1.8 * SMA(Volume, 20))
```

- `SMA(Volume, 20)` is the simple moving average of the 20 preceding closed `1H` bars.

### 3.5 Impulse filter — `F_ULTIMATE` (v5.1)

- Tightens breakout quality: the closed signal bar must show **both** a volume surge and a
  decisive candle body, so only high-conviction breakouts are traded.

```
impulse_ok = (Volume > 1.35 * SMA(Volume, 20))
           & (|Close - Open| > 0.55 * atr_1h)
```

- `IMPULSE_VOL_MULT = 1.35` — the volume surge must exceed `1.35x` its `20`-bar simple moving
  average (a stricter, independent gate on top of `vol_breakout`).
- `IMPULSE_BODY_ATR_MULT = 0.55` — the candle body (`|Close - Open|`) must be wider than
  `0.55 * atr_1h`, rejecting doji-like / indecisive breakout bars.
- Both legs are evaluated on the already-closed signal bar (`shift(1)`); the filter applies to
  **every** entry (LONG and SHORT).

### 3.6 Asymmetric macro confirmation (v5.1, LONG only)

- An extra regime gate that applies **only** to `LONG` entries, requiring the close to sit above
  a slow `EMA(400)` while `ADX(14)` confirms a trending regime.

```
ema400      = EMA(Close, span=400)   # on 1H closes
adx_14      = Wilder_ADX(period=14)  # on 1H candles
long_macro_ok = (Close > ema400) & (adx_14 >= 22.0)
```

- `MACRO_EMA_PERIOD = 400` — the slow macro EMA that the `LONG` close must exceed.
- `LONG_ADX_MIN = 22.0` — the Wilder `ADX(14)` trend-strength floor; below it the market is
  considered non-trending and `LONG` entries are suppressed.
- The gate is **asymmetric**: `SHORT` entries are unaffected and keep the v4.5 `EMA(200)` macro
  slope filter only.
- Both legs are evaluated on the already-closed signal bar (`shift(1)`).

### 3.7 Open-interest confirmation (v5.0)

- Confirms that open interest is building rather than unwinding on the closed signal bar.

```
oi_buildup = (OI > SMA(OI, window=24, min_periods=5))
```

- The `OI`-confirmed filter requires open interest on the closed signal bar to exceed its
  `24`-bar simple moving average (`min_periods=5`).
- When `open_interest` is unavailable the flag defaults to `True` (neutral).

### 3.8 Funding rate

- Latest funding rate at decision time, as a signed fraction
  (e.g. `0.0001` = `0.01%`).

### 3.9 ATR(14) on `1H`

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
funding stays non-adverse. In v5.1 the breakout must additionally pass the `F_ULTIMATE` impulse
filter (volume surge **and** decisive candle body), and `LONG` entries must satisfy the
asymmetric macro confirmation (`Close > EMA(400)` and `ADX(14) >= 22.0`). The signal is emitted
at bar `T` and the entry is a resting limit order placed a `0.20 * ATR` pullback behind bar `T`'s
close (see §4.3).

### 4.1 LONG (uptrend squeeze breakout)

| # | Condition |
|---|-----------|
| 1 | Squeeze (`T-1`): `squeeze_on == True` (prior bar's band width in the bottom 30% quantile) |
| 2 | Breakout (`T`): `Close > bb_upper` |
| 3 | Trend (`T`): `EMA20 > EMA50` |
| 4 | Macro (`T`): `Close > EMA200` and `EMA200 > EMA200_slope` (rising `24`-bar slope) |
| 5 | Volume (`T`): `vol_breakout == True` |
| 6 | Impulse (`T`): `impulse_ok == True` (`Volume > 1.35 * SMA(20)` **and** `|Close - Open| > 0.55 * atr_1h`) |
| 7 | Macro (`T`, v5.1): `Close > EMA(400)` and `ADX(14) >= 22.0` |
| 8 | Flow (`T`): `oi_buildup == True` (`OI`-confirmed) |
| 9 | Funding (`T`): `Funding Rate <= 0.0003` (`+0.03%`) |

### 4.2 SHORT (downtrend squeeze breakout)

| # | Condition |
|---|-----------|
| 1 | Squeeze (`T-1`): `squeeze_on == True` |
| 2 | Breakout (`T`): `Close < bb_lower` |
| 3 | Trend (`T`): `EMA20 < EMA50` |
| 4 | Macro (`T`): `Close < EMA200` and `EMA200 < EMA200_slope` (falling `24`-bar slope) |
| 5 | Volume (`T`): `vol_breakout == True` |
| 6 | Impulse (`T`): `impulse_ok == True` (`Volume > 1.35 * SMA(20)` **and** `|Close - Open| > 0.55 * atr_1h`) |
| 7 | Flow (`T`): `oi_buildup == True` (`OI`-confirmed) |
| 8 | Funding (`T`): `Funding Rate >= -0.0003` (`-0.03%`) |

- Rationale: a compressed range (low band width) that releases with a volume-backed break in
  the direction of the prevailing trend and the rising/falling `EMA(200)` macro slope,
  confirmed by rising open interest and non-adverse funding, marks a continuation entry. The
  v5.1 `F_ULTIMATE` impulse filter rejects weak-body / low-volume breakouts, and the asymmetric
  macro gate keeps `LONG` entries out of non-trending regimes (`ADX(14) < 22.0`) and below the
  slow `EMA(400)`.

### 4.3 Entry execution — `0.20 * ATR` pullback limit (v5.1)

- The entry is a resting **limit** order placed a pullback *behind* the signal bar `T`'s close,
  so the fill is provided at a Maker fee instead of paying the taker fee on a market entry:

```
side_sign = +1 for LONG, -1 for SHORT
limit_entry = round_price(close_T - side_sign * 0.20 * atr_1h)
```

- For LONG the limit sits `0.20 * atr_1h` **below** `close_T`; for SHORT it sits the same
  distance **above** `close_T`.
- The stop-loss (§5.3) and `TP1` (§5.4) are measured from `limit_entry`, and sizing (§5.2) is
  derived from `limit_entry`, so the planned risk holds *after* costs.
- The limit order is submitted as `GTC` with the exchange stop-loss attached and waits up to
  `25s` for a fill (polling every `2.5s`). If it is still unfilled after the window it is
  cancelled and no position is opened — the bot never leaves an orphaned resting limit order.
- Sizing is derived in §5.2; leverage is capped at `3.0x`.

---

## 5. Risk & Execution

### 5.1 Risk parameters

| Parameter | Value |
|-----------|-------|
| Risk per trade | `1.75%` of current equity (`$17.50` on `$1,000`) |
| Max leverage | `3.0x` |
| Max concurrent positions | `3` |
| Daily UTC kill-switch | `-3.50%` of session-start equity |

- **Kill-switch**: if realized + unrealized intraday P&L reaches `-3.50%` of the equity at
  `00:00 UTC`, all positions are closed at market and no new entries are taken until the
  next `00:00 UTC` reset.

### 5.2 Position sizing

Sizing is fee-aware: the round-trip taker fee (`2 * fee_slippage_per_side`) is added to the
stop distance so a full stop-out, fees included, costs at most `risk_per_trade` of equity.
Sizing is derived from the pullback `limit_entry` (§4.3), not the signal close.

```
stop_dist_pct      = max(0.008, (2.5 * atr_1h) / limit_entry)   # see §5.3
effective_stop_pct = stop_dist_pct + 2 * fee_slippage_per_side
size_usd           = min(equity * risk_per_trade / effective_stop_pct, equity * max_leverage)
qty                = size_usd / limit_entry
```

- Only **`3`** positions may be open concurrently; a fourth signal is skipped.

### 5.3 Stop-Loss

Distance from the pullback `limit_entry`, floored at `0.8%` of price, scaled by the closed
signal bar's `atr_1h`:

```
stop_dist_pct = max(0.008, (2.5 * atr_1h) / limit_entry)
```

- Stop is placed at `limit_entry * (1 - stop_dist_pct)` for LONG and `limit_entry * (1 + stop_dist_pct)` for SHORT.
- `atr_1h` is taken from bar `T` (the closed signal bar), never the entry bar.

### 5.4 Take-Profit & Trailing Stop

| Target | Size | Price | Post-action |
|--------|------|-------|-------------|
| `TP1` | `50%` | `limit_entry ± 4.5 * atr_1h` (toward entry direction) | Move stop to breakeven, arm the trailing stop |
| Trailing | `50%` (remainder) | ratcheting `1.2 * atr_1h` from the running extreme | Close on the trailing stop |

- LONG: `TP1 = limit_entry + 4.5 * atr_1h`; SHORT: `TP1 = limit_entry - 4.5 * atr_1h`.
- On `TP1` fill, the stop is moved to the entry price (breakeven, fees excluded) and the
  trailing peak is initialised (`trail_extreme = high` for LONG, `low` for SHORT).
- After `TP1`, on each closed `1H` bar the peak is advanced
  (`trail_extreme = max(trail_extreme, high)` for LONG; `min(trail_extreme, low)` for SHORT)
  and the stop is ratcheted **forward only**:

```
LONG:  sl = max(sl, trail_extreme - 1.2 * atr_1h)
SHORT: sl = min(sl, trail_extreme + 1.2 * atr_1h)
```

- A trailing-stop fill after `TP1` is booked with the `TP1+TRAIL` exit reason.

### 5.5 Intrabar exit order (conservative)

On each `1H` bar the exits are evaluated in a fixed, worst-case order:

1. `SL` — the protective stop is checked first (a bar that touches both the stop and `TP1`
   is treated as a stop-out; `TP1+TRAIL` is used when `TP1` was already hit).
2. `TP1` — if not yet filled and the bar touches `limit_entry ± 4.5 * atr_1h`, close half as a
   resting **Maker** limit order, move the stop to breakeven and arm the trailing stop.
3. Trailing stop — ratchet the `1.2 * atr_1h` ATR trailing stop on the remainder and close if
   it is touched.
4. Time-stop — see §5.6.

### 5.6 Time-Stop

- If the position survives **36** `1H` bars (**36h**) in trade, close the remaining size at the
  bar's `close`. The reason is `TP1+TIME` when `TP1` was hit, otherwise `TIME`.

### 5.7 Backtest friction

- The pullback limit entry (§4.3) and the `TP1` tranche are resting **Maker** limit orders and
  are booked with the Bybit VIP0 **maker** fee of `0.02%` (`0.0002`), reflecting the lower cost
  of providing liquidity.
- Stop-loss, trailing-stop and time-stop exits pay the Bybit VIP0 **taker** fee of `0.055%` per
  side (`fee_slippage_per_side = 0.00055`), applied to notional on exit (includes the slippage
  assumption).
- No friction is modelled separately beyond these fees.

---

## 6. Data & Outputs

| Item | Path (default) |
|------|----------------|
| Raw OHLCV / OI / funding | `data/raw` |
| Backtest reports | `data/reports` |

- Backtest configuration is defined by `bot/app/core/backtest_config.py`
  (`BacktestConfig`) and loaded from environment / `.env` (UTF-8).
- Defaults: `pairs = [ETH/USDT:USDT, SOL/USDT:USDT, DOGE/USDT:USDT, XRP/USDT:USDT, ARB/USDT:USDT, OP/USDT:USDT, ADA/USDT:USDT]` (Alpha-7 portfolio),
  `initial_deposit=1000.0`, `risk_per_trade=0.0175`, `max_leverage=3.0`,
  `daily_stop_pct=0.035`, `max_open_positions=3`, `fee_slippage_per_side=0.00055`.
- The HTML report is written to `data/reports/backtest_v5_2.html` by default.

### 6.1 Verified performance

**In-sample window (180d)** — Alpha-7 basket, production parameters (stop `2.5 * ATR`,
`TP1` `4.5 * ATR`):

| Metric | Value |
|--------|-------|
| Net return (180d) | `+30.86%` |
| Profit factor | `1.83` |
| Max drawdown | `12.3%` |
| Closed trades | `56` |

**Out-of-sample window (60d)** — Alpha-7 basket, production parameters:

| Metric | Value |
|--------|-------|
| Net return (60d) | `+37.46%` |
| Profit factor | `5.10` |
| Max drawdown | `1.8%` |
| Closed trades | `22` |

---

## 7. Non-Goals (v5.1)

- No shorting of assets outside the §1 universe.
- No multi-timeframe parameter sweeps / per-symbol tuning.
- No overnight-flat requirement; a position may be held across the UTC boundary subject to the
  §5.6 time-stop or the §5.1 kill-switch.

