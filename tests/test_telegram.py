"""Unit tests for :mod:`bot.app.notifications.telegram`.

The Telegram Bot API is never touched: :meth:`TelegramNotifier._call` is
replaced by a fake that records the requested method and payload, mirroring the
style of ``tests/test_news_guard.py``. The ``send_news_alert`` inline keyboard
payload and the ``callback_query`` handling (pause 2h / close all / ignore) are
verified in isolation, together with the authorisation gate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import Any

import pytest

from bot.app.core.live_config import LiveConfig
from bot.app.notifications.telegram import TelegramNotifier
from bot.app.risk.manager import RiskManager

pytestmark = pytest.mark.filterwarnings(
    "ignore::pytest.PytestDeprecationWarning",
    "ignore::DeprecationWarning",
)

# Expected inline keyboard payload for news alerts (Russian captions, stable
# English ``callback_data``).
EXPECTED_KEYBOARD = [
    [
        {"text": "⏸ Пауза 2ч", "callback_data": "news_pause_2h"},
        {"text": "🚨 Закрыть всё", "callback_data": "news_kill_all"},
    ],
    [
        {"text": "✅ Игнорировать", "callback_data": "news_ignore"},
    ],
]


def _make_config(**overrides: Any) -> LiveConfig:
    """Build a ``LiveConfig`` with test secrets and optional overrides."""
    params: dict[str, Any] = {
        "_env_file": None,
        "bybit_api_key": "test-key",
        "bybit_api_secret": "test-secret",
        "telegram_bot_token": "test-token",
        "telegram_admin_id": 1,
        "dry_run": False,
    }
    params.update(overrides)
    return LiveConfig(**params)


class _FakeRunner:
    """Minimal duck-typed stand-in for :class:`LiveRunner` control methods."""

    def __init__(self) -> None:
        self.paused_hours: float | None = None
        self.kill_calls: int = 0

    async def pause_for_hours(self, hours: float) -> datetime:
        self.paused_hours = hours
        return datetime(2026, 1, 1, 2, 0, tzinfo=UTC)

    async def kill_all(self) -> None:
        self.kill_calls += 1


def _record_calls(notifier: TelegramNotifier) -> list[tuple[str, dict[str, Any]]]:
    """Replace ``_call`` with a recorder and return the collected calls list."""
    calls: list[tuple[str, dict[str, Any]]] = []

    async def fake_call(method: str, payload: dict[str, Any]) -> dict[str, Any]:
        calls.append((method, payload))
        return {"ok": True, "result": True}

    notifier._call = fake_call  # type: ignore[method-assign]
    return calls


def _callback_update(data: str, sender_id: int = 1) -> dict[str, Any]:
    """Return a Telegram ``callback_query`` update for button ``data``."""
    return {
        "update_id": 1,
        "callback_query": {
            "id": "cb-1",
            "data": data,
            "from": {"id": sender_id},
            "message": {"chat": {"id": sender_id}},
        },
    }


async def _noop_kill() -> None:
    """No-op ``on_kill`` callback used where the runner path is exercised."""


def _dispatch(
    notifier: TelegramNotifier,
    update: dict[str, Any],
    runner: _FakeRunner | None,
    on_kill: Callable[[], Awaitable[None]] = _noop_kill,
) -> None:
    """Run one update through the dispatcher and always clean up resources."""
    risk_manager = RiskManager(notifier.config)

    async def runner_() -> None:
        await notifier._handle_update(
            update, risk_manager, lambda: "status", on_kill, runner
        )
        await notifier.close()

    asyncio.run(runner_())


# --- send_news_alert: inline keyboard payload -----------------------------


def test_send_news_alert_attaches_inline_keyboard() -> None:
    """``send_news_alert`` posts the alert with the three action buttons."""
    notifier = TelegramNotifier(_make_config())
    calls = _record_calls(notifier)

    asyncio.run(notifier.send_news_alert("<b>🚨 МАКРО-СОБЫТИЕ</b>"))

    assert len(calls) == 1
    method, payload = calls[0]
    assert method == "sendMessage"
    assert payload["chat_id"] == 1
    assert payload["text"] == "<b>🚨 МАКРО-СОБЫТИЕ</b>"
    assert payload["parse_mode"] == "HTML"
    assert payload["reply_markup"] == {"inline_keyboard": EXPECTED_KEYBOARD}


def test_send_news_alert_dry_run_skips_request() -> None:
    """In ``DRY_RUN`` mode the alert is logged, never sent."""
    notifier = TelegramNotifier(_make_config(dry_run=True))
    calls = _record_calls(notifier)

    asyncio.run(notifier.send_news_alert("news"))

    assert calls == []


# --- callback_query handling ----------------------------------------------


def test_callback_pause_2h_pauses_and_answers() -> None:
    """``news_pause_2h`` pauses for two hours, answers and confirms."""
    notifier = TelegramNotifier(_make_config())
    runner = _FakeRunner()
    calls = _record_calls(notifier)

    _dispatch(notifier, _callback_update("news_pause_2h"), runner)

    assert runner.paused_hours == 2.0
    methods = [method for method, _ in calls]
    assert "answerCallbackQuery" in methods
    assert "sendMessage" in methods
    answer = next(
        payload for method, payload in calls if method == "answerCallbackQuery"
    )
    assert answer["callback_query_id"] == "cb-1"
    message = next(payload for method, payload in calls if method == "sendMessage")
    assert "приостановлена на 2 часа" in message["text"]


def test_callback_kill_all_closes_and_confirms() -> None:
    """``news_kill_all`` closes every position and confirms via Telegram."""
    notifier = TelegramNotifier(_make_config())
    runner = _FakeRunner()
    calls = _record_calls(notifier)

    _dispatch(notifier, _callback_update("news_kill_all"), runner)

    assert runner.kill_calls == 1
    methods = [method for method, _ in calls]
    assert "answerCallbackQuery" in methods
    assert "sendMessage" in methods
    message = next(payload for method, payload in calls if method == "sendMessage")
    assert "Закрываю все позиции" in message["text"]


def test_callback_ignore_answers_only() -> None:
    """``news_ignore`` acknowledges the tap and keeps trading running."""
    notifier = TelegramNotifier(_make_config())
    calls = _record_calls(notifier)

    _dispatch(notifier, _callback_update("news_ignore"), _FakeRunner())

    assert [method for method, _ in calls] == ["answerCallbackQuery"]
    assert calls[0][1]["text"] == "✅ Игнорировано, торговля продолжается"


def test_callback_from_unauthorised_sender_is_ignored() -> None:
    """A callback from a chat other than the admin is dropped."""
    notifier = TelegramNotifier(_make_config(telegram_admin_id=42))
    runner = _FakeRunner()
    calls = _record_calls(notifier)

    _dispatch(notifier, _callback_update("news_pause_2h", sender_id=7), runner)

    assert calls == []
    assert runner.paused_hours is None

