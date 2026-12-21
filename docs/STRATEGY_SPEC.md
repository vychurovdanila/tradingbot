# Strategy v2.1 — Intraday Liquidation & VWAP Mean Reversion

Formal specification for the Strategy v2.1 engine on **Bybit USDT Linear Perpetuals**.

- Status: Specification (draft for implementation)
- Version: `2.1`
- Market type: USDT-margined linear perpetual futures (Bybit)
- Trading mode: Intraday mean reversion, flat by end of session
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
- No other instruments are eligible; the universe is static for v2.0.
- All symbols share one identical parameter set (no per-symbol tuning in v2.0).

---

## 2. Timeframes

| Timeframe | Role |
|-----------|------|
| `5m`  | Signals, session VWAP, rolling σ, volume spike, open-interest (OI) delta |
| `15m` | `ATR(14)` only |

- Signal evaluation consumes **closed bars only** (the bar at index `t-1` relative to
  the decision moment); the currently forming bar is never used. Zero look-ahead.
- The `15m` ATR is aligned to the `5m` timeline by using the most recent **completed**
  `15m` bar (`floor(5m_ts / 15m) - 1`), then forward-filled onto each `5m` decision bar.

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

---

## 4. Entry Rules

A signal requires an **impulse** bar (`T-1`, the bar that closed two bars before execution)
that pierces the outer band with a volume spike and OI contraction, immediately followed by
a **confirmation** bar (`T`, the most recently closed bar) that closes back inside the inner
band. The signal is emitted at bar `T` and executed at bar `T + 1`'s open. All conditions
are evaluated on **closed** `5m` bars only.

### 4.1 LONG

| # | Condition |
|---|-----------|
| 1 | Impulse (`T-1`): `5m Low <= VWAP - 2.0 * σ` |
| 2 | Impulse (`T-1`): `Volume_Spike == True` |
| 3 | Impulse (`T-1`): `OI_Delta < -0.004` (`-0.4%`) |
| 4 | Confirmation (`T`): `5m Close > VWAP - 1.8 * σ` (close back above inner band) |
| 5 | Confirmation (`T`): `Funding Rate <= 0.0001` (`+0.01%`) |

- Rationale: forced downside liquidation + de-leveraging (OI falling) into a stretched
  price, with a reclaim of the inner band on the next bar as the reversal trigger.

### 4.2 SHORT

| # | Condition |
|---|-----------|
| 1 | Impulse (`T-1`): `5m High >= VWAP + 2.0 * σ` |
| 2 | Impulse (`T-1`): `Volume_Spike == True` |
| 3 | Impulse (`T-1`): `OI_Delta < -0.004` (`-0.4%`) |
| 4 | Confirmation (`T`): `5m Close < VWAP + 1.8 * σ` (close back below inner band) |
| 5 | Confirmation (`T`): `Funding Rate >= -0.0001` (`-0.01%`) |

- Rationale: symmetric to LONG — upside liquidation/de-leveraging into a stretched
  price, with a reclaim of the inner band on the next bar as the reversal trigger.

### 4.3 Entry execution

- Entry price: market fill on the bar **immediately after** the confirmation bar (`T + 1`).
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
| `TP1` | `50%` | `1.0 * σ` from VWAP (toward entry direction) | Move stop to breakeven |
| `TP2` | `50%` (remainder) | `VWAP` | Close the rest |

- LONG: `TP1 = VWAP + 1.0 * σ`, `TP2 = VWAP`.
- SHORT: `TP1 = VWAP - 1.0 * σ`, `TP2 = VWAP`.
- On `TP1` fill, the stop is moved to the entry price (breakeven, fees excluded).

### 5.5 Time-Stop

- If `TP2` is not reached within **24** `5m` bars (**2h**) of entry, close the remaining
  size at market on the next bar open.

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

## 7. Non-Goals (v2.0)

- No shorting of assets outside the §1 universe.
- No multi-timeframe parameter sweeps / per-symbol tuning.
- No overnight holding; every position is subject to the §5.5 time-stop or the §5.1
  kill-switch.

