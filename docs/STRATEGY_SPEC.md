# Strategy v3.0 — Trend-Filtered Liquidation Shakeout Continuation

Formal specification for the Strategy v3.0 engine on **Bybit USDT Linear Perpetuals**.

- Status: Specification (draft for implementation)
- Version: `3.0`
- Market type: USDT-margined linear perpetual futures (Bybit)
- Trading mode: Intraday trend-continuation after a liquidation shakeout, flat by end of session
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
- No other instruments are eligible; the universe is static for v3.0.
- All symbols share one identical parameter set (no per-symbol tuning in v3.0).

---

## 2. Timeframes

| Timeframe | Role |
|-----------|------|
| `5m`  | Signals, session VWAP, rolling σ, volume spike, open-interest (OI) delta |
| `15m` | `ATR(14)` and the `EMA(50)`/`EMA(200)` trend filter |

- Signal evaluation consumes **closed bars only** (the bar at index `t-1` relative to
  the decision moment); the currently forming bar is never used. Zero look-ahead.
- Both the `15m` ATR and the `15m` EMA50/EMA200 trend filter are aligned to the `5m`
  timeline by using the most recent **completed** `15m` bar (stamped at its close time),
  then merged onto each `5m` decision bar with `pandas.merge_asof(direction="backward")`.

---

## 3. Indicators

All indicators are computed on closed bars, `TP = (High + Low + Close) / 3`.

### 3.1 Session VWAP (reset at `00:00 UTC`)

- Accumulates from the first `5m` bar whose timestamp `>= 00:00 UTC` of the current day.
- Resets to zero at each `00:00 UTC` boundary (daily session anchor).

```
typical_price = (High + Low + Close) / 3
cum_tpv       = Σ (typical_price_i * volume_i)      # from session start
cum_volume    = Σ (volume_i)                        # from session start
VWAP          = cum_tpv / cum_volume
```

### 3.2 Rolling VWAP Deviation StdDev (σ)

- Measures dispersion of price around the session VWAP.
- Window: **48** `5m` bars = **4h**.
- Series input: `deviation_i = Close_i - VWAP_i`.

```
σ = StdDev(Close - VWAP, window=48)      # 48 closed 5m bars
```

- `StdDev` is the population standard deviation over the trailing 48 bars.
- `σ` is invalid (entry blocked) until 48 bars are available in the current session
  window.

### 3.3 ATR(14) on `15m`

- Wilder's ATR with period `14` on `15m` candles.

```
TR_i = max(High_i - Low_i, |High_i - Close_{i-1}|, |Low_i - Close_{i-1}|)
ATR  = Wilder_EMA(TR, period=14)
```

- Consumed only on completed `15m` bars (see §2).

### 3.4 OI Delta (Open Interest change)

- Percentage change of open interest over the last **3** `5m` bars (= `15m` of OI history).

```
OI_Delta = (OI_t - OI_{t-3}) / OI_{t-3}
```

- Expressed as a signed fraction (e.g. `-0.015` = `-1.5%`).
- `OI_t` is the open interest of the last closed `5m` bar.

### 3.5 Volume Spike

- Flags abnormal participation on the signal bar.

```
Volume_Spike = (Volume_t > 2.0 * SMA(Volume, 20))
```

- `SMA(Volume, 20)` is the simple moving average of the 20 preceding closed `5m` bars.

### 3.6 Funding Rate

- Latest funding rate at decision time, as a signed fraction
  (e.g. `0.0001` = `0.01%`).

### 3.7 Trend Filter — `EMA(50)`/`EMA(200)` on `15m`

- Directional regime filter derived from the `15m` EMA cross, consumed on **closed**
  `15m` bars only (§2).

```
EMA50  = EMA(Close, span=50)       # on 15m closes
EMA200 = EMA(Close, span=200)      # on 15m closes
trend_dir =  1   if EMA50 > EMA200   (uptrend)
trend_dir = -1   if EMA50 < EMA200   (downtrend)
trend_dir =  0   otherwise           (warming up / flat)
```

- `EMA` is the standard exponential moving average (`adjust=False`).
- `trend_dir` is merged onto the `5m` timeline by the most recent completed `15m` bar;
  a `5m` bar that precedes the first closed `15m` bar reads `trend_dir = 0`.
- `LONG` setups require `trend_dir == 1`; `SHORT` setups require `trend_dir == -1`.

---

## 4. Entry Rules

A signal is evaluated on a **single closed bar** (`T`, the most recently closed bar). That
bar must **shake out** — wick beyond the `±1.5σ` outer band with a volume spike and OI
contraction — and **reclaim** back inside the `±1.2σ` inner band, all while the `15m`
trend filter agrees with the trade direction. The signal is emitted at bar `T` and executed
at bar `T + 1`'s open. All conditions are evaluated on **closed** `5m` bars only.

### 4.1 LONG (uptrend pullback shakeout)

| # | Condition |
|---|-----------|
| 1 | Trend: `trend_dir == 1` (`15m EMA50 > EMA200`) |
| 2 | Shakeout (`T`): `5m Low <= VWAP - 1.5 * σ` |
| 3 | Reclaim (`T`): `5m Close > VWAP - 1.2 * σ` (close back above inner band) |
| 4 | Flow (`T`): `OI_Delta < -0.003` (`-0.3%`) |
| 5 | Shakeout (`T`): `Volume_Spike == True` |
| 6 | Shakeout (`T`): `Funding Rate <= 0.0002` (`+0.02%`) |

- Rationale: in an established uptrend, forced downside liquidation + de-leveraging
  (OI falling) briefly shakes price below the VWAP band; the same bar's reclaim of the
  inner band marks the continuation entry.

### 4.2 SHORT (downtrend rally shakeout)

| # | Condition |
|---|-----------|
| 1 | Trend: `trend_dir == -1` (`15m EMA50 < EMA200`) |
| 2 | Shakeout (`T`): `5m High >= VWAP + 1.5 * σ` |
| 3 | Reclaim (`T`): `5m Close < VWAP + 1.2 * σ` (close back below inner band) |
| 4 | Flow (`T`): `OI_Delta < -0.003` (`-0.3%`) |
| 5 | Shakeout (`T`): `Volume_Spike == True` |
| 6 | Shakeout (`T`): `Funding Rate >= -0.0002` (`-0.02%`) |

- Rationale: symmetric to LONG — in a downtrend, upside liquidation/de-leveraging into a
  stretched price, with the same bar's reclaim of the inner band as the continuation trigger.

### 4.3 Entry execution

- Entry price: market fill on the bar **immediately after** the signal bar (`T + 1`).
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
risk_amount = equity * risk_per_trade        # $10 on $1,000
stop_dist   = stop_distance                  # absolute price distance, see §5.3
qty         = risk_amount / stop_dist        # base-asset quantity
notional    = qty * entry_price
notional    = min(notional, equity * max_leverage)   # enforce 3.0x cap
qty         = notional / entry_price
```

- Only **`2`** positions may be open concurrently; a third signal is skipped.


### 5.3 Stop-Loss

Distance from entry, floored at `0.5%` of price:

```
stop_raw  = min(1.5 * ATR(14, 15m), impulse_extreme_dist + 0.2 * ATR(14, 15m))
stop_dist = max(stop_raw, 0.005 * entry_price)
```

- `impulse_extreme_dist` = distance from entry price to the impulse-extreme price
  (impulse Low for LONG, impulse High for SHORT).
- Stop is placed at `entry - stop_dist` for LONG and `entry + stop_dist` for SHORT.

### 5.4 Take-Profit

| Target | Size | Price | Post-action |
|--------|------|-------|-------------|
| `TP1` | `50%` | `VWAP` (session mean) | Move stop to breakeven |
| `TP2` | `50%` (remainder) | `1.5 * σ` from VWAP (toward entry direction) | Close the rest |

- LONG: `TP1 = VWAP`, `TP2 = VWAP + 1.5 * σ`.
- SHORT: `TP1 = VWAP`, `TP2 = VWAP - 1.5 * σ`.
- On `TP1` fill, the stop is moved to the entry price (breakeven, fees excluded).
- Targets are trend-continuation levels: the first scale-out de-risks at the session mean
  while the runner targets the extended `1.5σ` band.

### 5.5 Time-Stop

- If `TP2` is not reached within **36** `5m` bars (**3h**) of entry, close the remaining
  size at market on the next bar open. The extended window gives trend-continuation moves
  room to reach `TP2`.

### 5.6 Backtest friction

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

---

## 7. Non-Goals (v3.0)

- No shorting of assets outside the §1 universe.
- No multi-timeframe parameter sweeps / per-symbol tuning.
- No overnight holding; every position is subject to the §5.5 time-stop or the §5.1
  kill-switch.

