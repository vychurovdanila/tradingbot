"""Tests for ``bot.app.core.live_config.LiveConfig``."""

from __future__ import annotations

import os

import pytest
from pydantic import ValidationError

from bot.app.core.live_config import LiveConfig

_REQUIRED_ENV: dict[str, str] = {
    "BYBIT_API_KEY": "test-bybit-key",
    "BYBIT_API_SECRET": "test-bybit-secret",
    "TELEGRAM_BOT_TOKEN": "test-telegram-token",
    "TELEGRAM_ADMIN_ID": "123456789",
}


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop any live config variables so tests control the environment."""
    for key in list(os.environ):
        if key.upper() in _REQUIRED_ENV or key.upper() in {
            "DRY_RUN",
            "TESTNET",
            "PAIRS",
            "RISK_PER_TRADE",
            "MAX_LEVERAGE",
            "DAILY_STOP_PCT",
            "MAX_OPEN_POSITIONS",
            "FEE_SLIPPAGE_PER_SIDE",
            "DB_PATH",
            "LOG_DIR",
        }:
            monkeypatch.delenv(key, raising=False)


def _set_required(monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the minimum required secrets/ids in the environment."""
    for key, value in _REQUIRED_ENV.items():
        monkeypatch.setenv(key, value)


@pytest.fixture()
def live_defaults(monkeypatch: pytest.MonkeyPatch) -> LiveConfig:
    _clean_env(monkeypatch)
    _set_required(monkeypatch)
    return LiveConfig(_env_file=None)


def test_default_safety_switches(live_defaults: LiveConfig) -> None:
    assert live_defaults.dry_run is True
    assert live_defaults.testnet is True


def test_default_trading_parameters(live_defaults: LiveConfig) -> None:
    assert live_defaults.pairs == [
        "ETH/USDT:USDT",
        "SOL/USDT:USDT",
        "DOGE/USDT:USDT",
        "XRP/USDT:USDT",
        "ARB/USDT:USDT",
        "OP/USDT:USDT",
        "ADA/USDT:USDT",
    ]
    assert live_defaults.risk_per_trade == 0.0175
    assert live_defaults.max_leverage == 3.0
    assert live_defaults.daily_stop_pct == 0.035
    assert live_defaults.max_open_positions == 3
    assert live_defaults.fee_slippage_per_side == 0.00055
    assert live_defaults.db_path == "data/live/tradingbot.sqlite3"
    assert live_defaults.log_dir == "logs"


def test_required_secrets_loaded(live_defaults: LiveConfig) -> None:
    assert live_defaults.bybit_api_key == "test-bybit-key"
    assert live_defaults.bybit_api_secret == "test-bybit-secret"
    assert live_defaults.telegram_bot_token == "test-telegram-token"
    assert live_defaults.telegram_admin_id == 123456789


@pytest.mark.parametrize(
    "missing_key",
    [
        "BYBIT_API_KEY",
        "BYBIT_API_SECRET",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_ADMIN_ID",
    ],
)
def test_missing_required_key_fails_fast(
    monkeypatch: pytest.MonkeyPatch, missing_key: str
) -> None:
    _clean_env(monkeypatch)
    _set_required(monkeypatch)
    monkeypatch.delenv(missing_key, raising=False)
    with pytest.raises(ValidationError):
        LiveConfig(_env_file=None)


@pytest.mark.parametrize(
    "empty_key",
    ["BYBIT_API_KEY", "BYBIT_API_SECRET", "TELEGRAM_BOT_TOKEN"],
)
def test_empty_string_secret_rejected(
    monkeypatch: pytest.MonkeyPatch, empty_key: str
) -> None:
    _clean_env(monkeypatch)
    _set_required(monkeypatch)
    monkeypatch.setenv(empty_key, "")
    with pytest.raises(ValidationError):
        LiveConfig(_env_file=None)


def test_invalid_telegram_admin_id_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    _set_required(monkeypatch)
    monkeypatch.setenv("TELEGRAM_ADMIN_ID", "not-an-int")
    with pytest.raises(ValidationError):
        LiveConfig(_env_file=None)


def test_empty_pairs_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    _set_required(monkeypatch)
    with pytest.raises(ValidationError):
        LiveConfig(_env_file=None, pairs=[])


def test_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    _set_required(monkeypatch)
    monkeypatch.setenv("DRY_RUN", "false")
    monkeypatch.setenv("TESTNET", "false")
    monkeypatch.setenv("MAX_LEVERAGE", "5.0")
    monkeypatch.setenv("RISK_PER_TRADE", "0.02")
    monkeypatch.setenv("MAX_OPEN_POSITIONS", "4")
    monkeypatch.setenv("TELEGRAM_ADMIN_ID", "987654321")
    cfg = LiveConfig(_env_file=None)
    assert cfg.dry_run is False
    assert cfg.testnet is False
    assert cfg.max_leverage == 5.0
    assert cfg.risk_per_trade == 0.02
    assert cfg.max_open_positions == 4
    assert cfg.telegram_admin_id == 987654321


def test_custom_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    cfg = LiveConfig(
        _env_file=None,
        bybit_api_key="k",
        bybit_api_secret="s",
        telegram_bot_token="t",
        telegram_admin_id=1,
        pairs=["DOGE/USDT:USDT", "ADA/USDT:USDT"],
        risk_per_trade=0.005,
        db_path="data/custom/live.sqlite3",
        log_dir="custom_logs",
    )
    assert cfg.pairs == ["DOGE/USDT:USDT", "ADA/USDT:USDT"]
    assert cfg.risk_per_trade == 0.005
    assert cfg.db_path == "data/custom/live.sqlite3"
    assert cfg.log_dir == "custom_logs"
