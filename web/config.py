"""Validated configuration for the ``botbybit.ru`` web portal.

Settings are read from the environment / ``.env`` file (UTF-8) via
:class:`pydantic_settings.BaseSettings`, mirroring the live bot's
:class:`~bot.app.core.live_config.LiveConfig`. Secrets never carry a working
default: ``session_secret`` and ``telegram_bot_token`` must be overridden in
production (``AGENTS.md``).
"""

from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = ["WebConfig"]


class WebConfig(BaseSettings):
    """Runtime configuration for the public web portal.

    ``bot_db_path`` points at the live trading bot's SQLite state (read-only),
    while ``web_db_path`` holds portal-owned user records (read/write). The
    Telegram fields drive the Login Widget; ``session_secret`` signs the
    session cookie.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # --- Storage ---------------------------------------------------------
    bot_db_path: str = Field(
        default="/app/data/live/tradingbot.sqlite3",
        min_length=1,
        description=(
            "Path to the live bot SQLite state (opened read-only). "
            "Tradingbot: LiveRunner and NewsRiskGuard write seen_news/open_positions "
            "into tradingbot.sqlite3."
        ),
    )
    web_db_path: str = Field(
        default="/app/data/web/users.db",
        min_length=1,
        description="Path to the portal-owned SQLite user database (read/write).",
    )

    # --- Telegram Login Widget -------------------------------------------
    telegram_bot_token: str = Field(
        default="",
        description="Telegram bot token used to verify Login Widget payloads.",
    )
    telegram_bot_username: str = Field(
        default="makefab_trading_bot",
        min_length=1,
        description="Telegram bot username without the leading '@'.",
    )
    telegram_admin_id: int = Field(
        default=708435728,
        description="Telegram numeric user id granted admin access.",
    )

    # --- Session / site --------------------------------------------------
    session_secret: str = Field(
        default="change-me-in-prod",
        min_length=1,
        description="HMAC secret used to sign session cookies (override in prod).",
    )
    site_domain: str = Field(
        default="botbybit.ru",
        min_length=1,
        description="Public site domain (used for cookie scope and links).",
    )
