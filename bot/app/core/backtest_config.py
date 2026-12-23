"""Strategy v5.0 backtest configuration.

Validated settings for the 1H Volatility Squeeze Breakout backtest described
in ``docs/STRATEGY_SPEC.md``. Values are loaded from the environment / ``.env``
file (UTF-8) and overridable per instance.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class BacktestConfig(BaseSettings):
    """Runtime configuration for the Strategy v5.0 backtester.

    All monetary values are expressed in USDT and all percentages as
    signed/unsigned fractions (``0.01`` == ``1%``).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="BACKTEST_",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Account & sizing -------------------------------------------------
    pairs: list[str] = Field(
        default=[
            "ETH/USDT:USDT",
            "SOL/USDT:USDT",
            "DOGE/USDT:USDT",
            "XRP/USDT:USDT",
            "ARB/USDT:USDT",
            "OP/USDT:USDT",
            "ADA/USDT:USDT",
        ],
        min_length=1,
        description="Alpha-7 validated USDT linear perpetual portfolio traded in v5.2.",
    )
    initial_deposit: float = Field(
        default=1000.0,
        gt=0.0,
        description="Starting account equity in USDT.",
    )
    risk_per_trade: float = Field(
        default=0.0175,
        gt=0.0,
        le=0.1,
        description="Fraction of current equity risked per trade (0.0175 == 1.75%).",
    )
    max_leverage: float = Field(
        default=3.0,
        gt=0.0,
        le=10.0,
        description="Maximum allowed leverage (hard cap 10.0x).",
    )

    # --- Portfolio & risk limits -----------------------------------------
    daily_stop_pct: float = Field(
        default=0.035,
        gt=0.0,
        le=1.0,
        description="Daily UTC kill-switch drawdown threshold (0.035 == 3.50%).",
    )
    max_open_positions: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Maximum number of concurrently open positions.",
    )

    # --- Costs ------------------------------------------------------------
    fee_slippage_per_side: float = Field(
        default=0.00055,
        ge=0.0,
        le=0.01,
        description=(
            "Bybit VIP0 standard taker fee per side as a fraction "
            "(0.00055 == 0.055%)."
        ),
    )

    # --- Data & reports ---------------------------------------------------
    data_dir: str = Field(
        default="data/raw",
        min_length=1,
        description="Directory holding raw OHLCV / OI / funding data.",
    )
    reports_dir: str = Field(
        default="data/reports",
        min_length=1,
        description="Directory where backtest reports are written.",
    )
