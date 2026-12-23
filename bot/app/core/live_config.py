"""Strategy v5.0 production (live) configuration.

Validated settings for the live trading bot described in
``docs/STRATEGY_SPEC.md``. Required secrets (Bybit API pair and Telegram bot
token) are read from the environment / ``.env`` file (UTF-8) and validated at
startup, so the process fails fast when anything is missing. Trading and
safety parameters mirror the v5.0 defaults used by the backtester.
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LiveConfig(BaseSettings):
    """Runtime configuration for the live Strategy v5.0 trading bot.

    All monetary values are expressed in USDT and all percentages as
    signed/unsigned fractions (``0.01`` == ``1%``). ``dry_run`` and ``testnet``
    default to ``True`` and must be opted out of explicitly.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Secrets (required, no defaults) ---------------------------------
    bybit_api_key: str = Field(
        min_length=1,
        description="Bybit API key; required, the process fails fast without it.",
    )
    bybit_api_secret: str = Field(
        min_length=1,
        description="Bybit API secret; required, the process fails fast without it.",
    )
    telegram_bot_token: str = Field(
        min_length=1,
        description="Telegram bot token; required, the process fails fast without it.",
    )
    telegram_admin_id: int = Field(
        description="Telegram numeric user id allowed to control the bot.",
    )

    # --- Safety switches (mandatory defaults) ----------------------------
    dry_run: bool = Field(
        default=True,
        description="When True the bot never sends live orders (mandatory safety default).",
    )
    testnet: bool = Field(
        default=True,
        description="When True the bot talks to the Bybit testnet (mandatory safety default).",
    )
    demo_trading: bool = Field(
        default=False,
        description=(
            "When True the bot points Bybit at the demo-trading API "
            "(api-demo.bybit.com) instead of the testnet."
        ),
    )

    # --- Trading parameters (Strategy v5.0) ------------------------------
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
    fee_slippage_per_side: float = Field(
        default=0.00055,
        ge=0.0,
        le=0.01,
        description=(
            "Bybit VIP0 standard taker fee per side as a fraction "
            "(0.00055 == 0.055%)."
        ),
    )

    # --- Storage ---------------------------------------------------------
    db_path: str = Field(
        default="data/live/tradingbot.sqlite3",
        min_length=1,
        description="SQLite database path for live trading state.",
    )
    log_dir: str = Field(
        default="logs",
        min_length=1,
        description="Directory where rotated log files are written.",
    )

    # --- Telegram transport (optional overrides) -------------------------
    telegram_proxy: str | None = Field(
        default=None,
        description="Optional HTTP proxy URL for Telegram Bot API",
    )
    telegram_base_url: str = Field(
        default="https://api.telegram.org",
        description="Optional Telegram API base URL or reverse-proxy relay",
    )
