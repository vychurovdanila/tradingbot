"""Tests for ``bot.app.core.backtest_config.BacktestConfig``."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from bot.app.core.backtest_config import BacktestConfig


def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Drop any ``BACKTEST_*`` variables so tests use pure defaults."""
    for key in list(__import__("os").environ):
        if key.upper().startswith("BACKTEST_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture()
def defaults(monkeypatch: pytest.MonkeyPatch) -> BacktestConfig:
    _clean_env(monkeypatch)
    return BacktestConfig(_env_file=None)


def test_default_values(defaults: BacktestConfig) -> None:
    assert defaults.pairs == [
        "ETH/USDT:USDT",
        "SOL/USDT:USDT",
        "DOGE/USDT:USDT",
        "XRP/USDT:USDT",
        "ARB/USDT:USDT",
        "OP/USDT:USDT",
        "ADA/USDT:USDT",
    ]
    assert defaults.initial_deposit == 1000.0
    assert defaults.risk_per_trade == 0.0175
    assert defaults.max_leverage == 3.0
    assert defaults.daily_stop_pct == 0.035
    assert defaults.max_open_positions == 3
    assert defaults.fee_slippage_per_side == 0.00055
    assert defaults.data_dir == "data/raw"
    assert defaults.reports_dir == "data/reports"


def test_risk_amount_on_default_deposit(defaults: BacktestConfig) -> None:
    risk_amount = defaults.initial_deposit * defaults.risk_per_trade
    assert risk_amount == pytest.approx(17.5)


@pytest.mark.parametrize("bad_risk", [0.0, -0.01, -1.0])
def test_invalid_risk_per_trade_rejected(monkeypatch: pytest.MonkeyPatch, bad_risk: float) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValidationError):
        BacktestConfig(_env_file=None, risk_per_trade=bad_risk)


def test_risk_per_trade_above_cap_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValidationError):
        BacktestConfig(_env_file=None, risk_per_trade=0.5)


@pytest.mark.parametrize("bad_leverage", [0.0, -3.0, 10.5, 25.0])
def test_invalid_leverage_rejected(monkeypatch: pytest.MonkeyPatch, bad_leverage: float) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValidationError):
        BacktestConfig(_env_file=None, max_leverage=bad_leverage)


def test_leverage_at_cap_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    cfg = BacktestConfig(_env_file=None, max_leverage=10.0)
    assert cfg.max_leverage == 10.0


def test_invalid_initial_deposit_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValidationError):
        BacktestConfig(_env_file=None, initial_deposit=0.0)


def test_invalid_max_open_positions_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValidationError):
        BacktestConfig(_env_file=None, max_open_positions=0)


def test_custom_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    cfg = BacktestConfig(
        _env_file=None,
        pairs=["DOGE/USDT:USDT", "ADA/USDT:USDT"],
        initial_deposit=5000.0,
        risk_per_trade=0.02,
        max_leverage=5.0,
        daily_stop_pct=0.05,
        max_open_positions=4,
        fee_slippage_per_side=0.001,
        data_dir="data/custom",
        reports_dir="data/custom_reports",
    )
    assert cfg.pairs == ["DOGE/USDT:USDT", "ADA/USDT:USDT"]
    assert cfg.initial_deposit == 5000.0
    assert cfg.risk_per_trade == 0.02
    assert cfg.max_leverage == 5.0
    assert cfg.daily_stop_pct == 0.05
    assert cfg.max_open_positions == 4
    assert cfg.fee_slippage_per_side == 0.001
    assert cfg.data_dir == "data/custom"
    assert cfg.reports_dir == "data/custom_reports"


def test_empty_pairs_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    with pytest.raises(ValidationError):
        BacktestConfig(_env_file=None, pairs=[])


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    _clean_env(monkeypatch)
    monkeypatch.setenv("BACKTEST_INITIAL_DEPOSIT", "2500")
    monkeypatch.setenv("BACKTEST_RISK_PER_TRADE", "0.015")
    cfg = BacktestConfig(_env_file=None)
    assert cfg.initial_deposit == 2500.0
    assert cfg.risk_per_trade == 0.015
