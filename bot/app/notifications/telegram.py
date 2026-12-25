"""Lightweight async Telegram Bot API controller for the live bot.

A thin :mod:`aiohttp` wrapper around the Telegram Bot API
(``https://api.telegram.org/bot{token}/...``) that keeps the bot's dependency
surface minimal (no ``python-telegram-bot``). It provides two capabilities:

* :meth:`TelegramNotifier.send_message` — push a Russian HTML alert to the
  configured admin chat, logging (never raising) on transport/HTTP errors so a
  Telegram outage can never crash the trading loop.
* :meth:`TelegramNotifier.poll_commands` — a ``getUpdates`` long-polling loop
  that accepts control commands *strictly* from
  :attr:`bot.app.core.live_config.LiveConfig.telegram_admin_id` (``/status``,
  ``/pause``, ``/resume``, ``/kill``).
* Deep-link login for ``botbybit.ru`` — ``/start login_<token>`` is accepted
  from *any* user, completes the one-time token in the portal's
  :class:`web.db.WebUserStore` and replies with an inline button opening
  ``https://botbybit.ru/auth/magic?token=<token>``.

Russian text is used for all user-facing Telegram messages; code, comments and
log lines stay in English (see ``AGENTS.md``).
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import aiohttp
from loguru import logger

from bot.app.core.live_config import LiveConfig
from bot.app.risk.manager import RiskManager
from web.db import WebUserStore

if TYPE_CHECKING:  # pragma: no cover - import cycle guard (runner imports us)
    from bot.app.execution.runner import LiveRunner

__all__ = ["TelegramNotifier"]

# Suffix of the Bot API method path; the base URL and token are injected per
# request from :class:`LiveConfig` (``telegram_base_url`` / bot token).
_API_PATH: Final[str] = "/bot"

# Public origin of the ``botbybit.ru`` portal used for the deep-link login
# button after ``/start login_<token>``. Overridable via ``WEB_SITE_URL``.
_DEFAULT_SITE_URL: Final[str] = "https://botbybit.ru"

# Prefix of the Telegram deep-link payload (``t.me/<bot>?start=login_<token>``).
_LOGIN_DEEPLINK_PREFIX: Final[str] = "login_"


# ``getUpdates`` long-poll timeout (seconds) and the transient-error backoff.
# The long poll is kept at ``15`` s so the whole request stays safely under the
# ``25`` s Vercel Edge proxy limit; otherwise the proxy aborts the connection and
# the platform restarts the container.
_POLL_TIMEOUT: Final[int] = 15
_POLL_BACKOFF_SECONDS: Final[float] = 5.0

# Per-request HTTP timeout (seconds) for the whole request/response cycle. It is
# kept above the ``getUpdates`` long-poll timeout (:data:`_POLL_TIMEOUT`) so the
# client never aborts a legitimate long poll before Telegram replies, while still
# staying under the ``25`` s Vercel Edge proxy limit.
_HTTP_TIMEOUT: Final[int] = 60

# Inline action keyboard attached to every news-risk alert. Button captions are
# Russian (user-facing) while ``callback_data`` stays English/stable. The layout
# is two rows of two buttons so the destructive action never sits next to the
# safe "ignore" tap: [pause, kill] then [auto-guard, ignore].
_NEWS_ACTION_KEYBOARD: Final[list[list[dict[str, str]]]] = [
    [
        {"text": "⏸ Пауза 2ч", "callback_data": "news_pause_2h"},
        {"text": "🚨 Закрыть всё", "callback_data": "news_kill_all"},
    ],
    [
        {"text": "🤖 Авто-защита", "callback_data": "news_auto_prompt"},
        {"text": "✅ Игнорировать", "callback_data": "news_ignore"},
    ],
]

# Public admin terminal URL referenced by the news alert keyboard.
_DEFAULT_ADMIN_URL: Final[str] = "https://botbybit.ru/admin"

# Bybit USDT-perpetual terminal deep link. ``{base}`` is the base asset of the
# traded pair (e.g. ``ETH`` for ``ETH/USDT``); the inline button opens the
# matching futures terminal so the admin can mirror the entry in one tap.
_BYBIT_FUTURES_URL_TEMPLATE: Final[str] = "https://www.bybit.com/trade/usdt/{base}USDT"

# Initial protective stop distance expressed in ATR units (mirrors the live
# engine's ``ATR_STOP_MULT``); used to derive the trailing-stop distance shown
# on the entry card when the caller does not provide it explicitly.
_SIGNAL_TRAIL_ATR_MULT: Final[float] = 1.2

# Portal database (shared with the web application) where the admin terminal
# writes control commands polled by :meth:`TelegramNotifier.poll_commands`.
_BOT_COMMANDS_TABLE: Final[str] = "bot_commands"

# Hours the ``pause_2h`` web command suspends trading for.
_PAUSE_WEB_COMMAND_HOURS: Final[float] = 2.0

# Key/value settings table (in the live trading SQLite DB) that persists the
# auto news-guard toggle across restarts.
_BOT_SETTINGS_TABLE: Final[str] = "bot_settings"

# Setting keys used by the mandatory 2-step auto news-guard confirmation flow.
_AUTO_NEWS_GUARD_KEY: Final[str] = "auto_news_guard"
_AUTO_NEWS_CONFIRMED_KEY: Final[str] = "auto_news_confirmed_at"


class TelegramNotifier:
    """Minimal async Telegram Bot API client for alerts and admin control.

    The notifier owns its own :class:`aiohttp.ClientSession`, created lazily and
    reused across requests; call :meth:`close` on shutdown to release it. When
    :attr:`LiveConfig.dry_run` is ``True`` outgoing alerts are logged instead of
    being sent, mirroring the gateway's safety behaviour.
    """

    def __init__(self, config: LiveConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None
        # ``getUpdates`` cursor: the id of the last processed update.
        self._offset: int = 0

    # --- session lifecycle -----------------------------------------------
    async def _get_session(self) -> aiohttp.ClientSession:
        """Return the shared session, creating it on first use."""
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=_HTTP_TIMEOUT)
            )
        return self._session

    async def close(self) -> None:
        """Close the shared HTTP session if it is open."""
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    # --- helpers ----------------------------------------------------------
    def _method_url(self, method: str) -> str:
        """Return the fully-qualified Bot API URL for ``method``.

        The host is taken from :attr:`LiveConfig.telegram_base_url` so a
        reverse-proxy relay can be used in environments where
        ``api.telegram.org`` is unreachable.
        """
        base_url = self.config.telegram_base_url.rstrip("/")
        return f"{base_url}{_API_PATH}{self.config.telegram_bot_token}/{method}"

    def _request_kwargs(self) -> dict[str, Any]:
        """Return optional ``aiohttp`` request kwargs (proxy) when configured."""
        if self.config.telegram_proxy:
            return {"proxy": self.config.telegram_proxy}
        return {}

    async def _call(self, method: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        """POST ``payload`` to Bot API ``method``; return the JSON or ``None``.

        Transport errors and non-2xx responses are logged and swallowed so the
        caller never sees an exception from a Telegram outage.
        """
        try:
            session = await self._get_session()
            async with session.post(
                self._method_url(method), json=payload, **self._request_kwargs()
            ) as response:
                data: dict[str, Any] = await response.json(content_type=None)
                if response.status != 200 or not data.get("ok", False):
                    logger.warning(
                        "telegram: {} failed (status={}): {}",
                        method,
                        response.status,
                        data.get("description"),
                    )
                    return None
                return data
        except (TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.warning(
                "telegram: {} transport error: {}: {}",
                method,
                type(exc).__name__,
                exc,
            )
            return None

    # --- outgoing alerts --------------------------------------------------
    async def send_message(self, text: str) -> None:
        """Send ``text`` (Russian HTML) to the configured admin chat.

        Never raises: any failure is logged as a warning so the trading loop is
        unaffected by Telegram availability.
        """
        if self.config.dry_run:
            logger.info(
                "DRY_RUN telegram alert to admin {}: {}",
                self.config.telegram_admin_id,
                text,
            )
            return
        await self._call(
            "sendMessage",
            {
                "chat_id": self.config.telegram_admin_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
            },
        )

    @staticmethod
    def _bybit_futures_url(symbol: str) -> str:
        """Return the Bybit USDT-perpetual terminal URL for ``symbol``.

        ``symbol`` is a pair such as ``"ETH/USDT"``; the base asset is extracted
        (``"ETH"``) and upper-cased so ``ETH/USDT`` and ``eth/usdt`` both map to
        ``https://www.bybit.com/trade/usdt/ETHUSDT``.
        """
        base = symbol.split("/")[0].upper()
        return _BYBIT_FUTURES_URL_TEMPLATE.format(base=base)

    @staticmethod
    def _signal_trailing_distance(atr_1h: float) -> float:
        """Return the trailing-stop distance shown on the entry card.

        Mirrors the live engine's ratcheting stop: ``1.2 * ATR`` expressed in
        price units (absolute distance, not a percentage of the entry).
        """
        return _SIGNAL_TRAIL_ATR_MULT * atr_1h

    async def send_signal_card(
        self,
        symbol: str,
        side: str,
        entry_price: float,
        stop_loss: float,
        tp1_price: float,
        trail_distance: float,
    ) -> None:
        """Send a Russian entry-signal card with 1-tap copy and Bybit deep link.

        Price levels (entry, Stop-Loss, TP1, trailing distance) are wrapped in
        ``<code>`` tags so a single tap on mobile Telegram copies the exact
        value. An inline URL button opens the matching Bybit USDT-perpetual
        terminal for ``symbol`` so the admin can mirror the entry instantly.

        Never raises: in ``DRY_RUN`` the card is logged instead of being sent,
        mirroring :meth:`send_message`.
        """
        direction = "ЛОНГ" if side == "LONG" else "ШОРТ"
        text = (
            f"🚀 <b>Сигнал на вход</b> {direction} {symbol}\n"
            f"Вход: <code>{entry_price:.6g}</code>\n"
            f"Стоп-лосс: <code>{stop_loss:.6g}</code>\n"
            f"Тейк-профит 1: <code>{tp1_price:.6g}</code>\n"
            f"Дистанция трейлинга: <code>{trail_distance:.6g}</code>"
        )
        button_text = f"⚡ Открыть {symbol.split('/')[0].upper()}USDT на Bybit"
        keyboard = [
            [{"text": button_text, "url": self._bybit_futures_url(symbol)}],
        ]
        if self.config.dry_run:
            logger.info(
                "DRY_RUN telegram signal card to admin {}: {}",
                self.config.telegram_admin_id,
                text,
            )
            return
        await self._call(
            "sendMessage",
            {
                "chat_id": self.config.telegram_admin_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": {"inline_keyboard": keyboard},
            },
        )

    async def send_news_alert(
        self,
        text: str,
        article_url: str | None = None,
        admin_url: str = _DEFAULT_ADMIN_URL,
    ) -> None:
        """Send a Russian news-risk alert with inline action buttons.

        Attaches :data:`_NEWS_ACTION_KEYBOARD` so the admin can pause, kill all
        or ignore the alert with a single tap (handled in
        :meth:`poll_commands`). When ``article_url`` is provided an extra row
        links to the published ``/news/{slug}`` breakdown and to the ``/admin``
        control panel; without it the keyboard is unchanged. Never raises:
        failures are only logged.
        """
        keyboard = [list(row) for row in _NEWS_ACTION_KEYBOARD]
        if article_url:
            keyboard.append(
                [
                    {"text": "📖 Читать разбор на сайте", "url": article_url},
                    {"text": "🎛 Управление в кабинете", "url": admin_url},
                ]
            )
        if self.config.dry_run:
            logger.info(
                "DRY_RUN telegram news alert to admin {}: {}",
                self.config.telegram_admin_id,
                text,
            )
            return
        await self._call(
            "sendMessage",
            {
                "chat_id": self.config.telegram_admin_id,
                "text": text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": {"inline_keyboard": keyboard},
            },
        )

    # --- auto news-guard (2-step disclaimer flow) -------------------------
    @staticmethod
    def _auto_news_disclaimer_text() -> str:
        """Return the Russian risk & responsibility warning for Auto-защита.

        Step 1 of the mandatory 2-step flow: it explains the mechanism (local vs
        global macro pause, automatic 2h expiry) and the user's responsibility
        before the toggle can be enabled.
        """
        return (
            "🤖 <b>Авто-защита новостей — подтверждение</b>\n"
            "\n"
            "<b>1) Механизм работы</b>\n"
            "• Локальная новость по монете — бот сам ставит на паузу на 2 часа "
            "только затронутую монету.\n"
            "• Глобальная/макро-новость — на паузу 2 часа ставится весь портфель.\n"
            "• По истечении 2 часов пауза снимается автоматически, придёт "
            "спокойное уведомление о продолжении торговли. Вручную включать "
            "ничего не нужно.\n"
            "\n"
            "<b>2) Риски и ответственность</b>\n"
            "• Во время паузы возможен пропуск сильных движений рынка.\n"
            "• Включая автономный режим, вы принимаете эти риски и подтверждаете "
            "согласие с автоматическими паузами торговли.\n"
            "\n"
            "Подтвердите включение:"
        )

    @staticmethod
    def _auto_news_disclaimer_keyboard() -> list[list[dict[str, str]]]:
        """Return the confirm/cancel inline keyboard for the disclaimer (step 1)."""
        return [
            [
                {
                    "text": "✅ Подтверждаю и включаю",
                    "callback_data": "news_auto_confirm",
                },
                {"text": "❌ Отмена", "callback_data": "news_auto_cancel"},
            ]
        ]

    async def send_auto_news_disclaimer(self) -> None:
        """Send the step-1 disclaimer with confirm/cancel buttons to the admin.

        No setting is changed here; the toggle is only persisted once the admin
        taps ``news_auto_confirm`` (step 2).
        """
        if self.config.dry_run:
            logger.info(
                "DRY_RUN telegram auto-news disclaimer to admin {}",
                self.config.telegram_admin_id,
            )
            return
        await self._call(
            "sendMessage",
            {
                "chat_id": self.config.telegram_admin_id,
                "text": self._auto_news_disclaimer_text(),
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": {"inline_keyboard": self._auto_news_disclaimer_keyboard()},
            },
        )

    async def _send_status_with_auto_button(self, text: str) -> None:
        """Send the ``/status`` summary with the Auto-защита state and button.

        Appends a human-readable ``Авто-защита новостей: ВКЛ/ВЫКЛ`` line and
        mirrors :meth:`send_message` by attaching a single inline button. When
        the guard is already on the button turns into
        ``🔴 Выключить Авто-защиту`` (``callback_data="news_auto_off"``), else it
        opens the 2-step disclaimer flow (``news_auto_prompt``). Captions are
        kept short so they never truncate on mobile.
        """
        enabled = self.is_auto_news_guard_enabled()
        state = "ВКЛ" if enabled else "ВЫКЛ"
        status_text = f"{text.rstrip()}\n\nАвто-защита новостей: {state}"
        if enabled:
            button = {"text": "🔴 Выключить Авто-защиту", "callback_data": "news_auto_off"}
        else:
            button = {"text": "🤖 Авто-защита", "callback_data": "news_auto_prompt"}
        if self.config.dry_run:
            logger.info(
                "DRY_RUN telegram status to admin {}: {}",
                self.config.telegram_admin_id,
                status_text,
            )
            return
        await self._call(
            "sendMessage",
            {
                "chat_id": self.config.telegram_admin_id,
                "text": status_text,
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": {"inline_keyboard": [[button]]},
            },
        )

    async def _answer_callback(self, callback_id: str, text: str) -> None:
        """Acknowledge an inline-button callback (dismisses the spinner)."""
        if self.config.dry_run:
            logger.info(
                "DRY_RUN telegram callback answer {}: {}", callback_id, text
            )
            return
        await self._call(
            "answerCallbackQuery",
            {"callback_query_id": callback_id, "text": text},
        )

    # --- deep-link login (botbybit.ru) ------------------------------------
    @staticmethod
    def _login_token_from_text(text: str) -> str | None:
        """Return the token from a ``/start login_<token>`` message, else ``None``.

        Accepts ``/start login_<token>`` and ``/start@<bot> login_<token>``
        (case-insensitive command, ``@bot`` suffix stripped). Returns ``None``
        for every other message, including a bare ``/start`` and an empty
        payload after the ``login_`` prefix.
        """
        parts = text.split(maxsplit=1)
        if len(parts) != 2:
            return None
        if parts[0].split("@")[0].lower() != "/start":
            return None
        payload = parts[1].strip()
        if not payload.startswith(_LOGIN_DEEPLINK_PREFIX):
            return None
        token = payload[len(_LOGIN_DEEPLINK_PREFIX) :].strip()
        return token or None

    def _web_db_path(self) -> str:
        """Return the portal SQLite path used to complete login tokens."""
        return os.getenv("WEB_DB_PATH", "/app/data/web/users.db")

    def _site_url(self) -> str:
        """Return the public portal origin (``WEB_SITE_URL`` or botbybit.ru)."""
        return os.getenv("WEB_SITE_URL", _DEFAULT_SITE_URL).rstrip("/")

    # --- bot settings (live SQLite DB) ------------------------------------
    def _settings_db_path(self) -> str:
        """Return the live trading SQLite path that stores ``bot_settings``."""
        return self.config.db_path

    def _set_bot_setting(self, key: str, value: str) -> None:
        """Upsert ``key`` -> ``value`` in ``bot_settings`` (never raises).

        The table is created on first use. Storage failures are logged and
        swallowed so a broken database can never crash the control loop.
        """
        conn: sqlite3.Connection | None = None
        try:
            path = Path(self._settings_db_path())
            if path.parent and str(path.parent) not in ("", "."):
                path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(str(path), timeout=5.0)
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {_BOT_SETTINGS_TABLE} ("
                "key TEXT PRIMARY KEY, "
                "value TEXT NOT NULL, "
                "updated_at TEXT NOT NULL)"
            )
            conn.execute(
                f"INSERT INTO {_BOT_SETTINGS_TABLE} (key, value, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (str(key), str(value), datetime.now(UTC).isoformat()),
            )
            conn.commit()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("telegram: bot setting write failed ({}): {}", key, exc)
        finally:
            if conn is not None:
                conn.close()

    def _get_bot_setting(self, key: str) -> str | None:
        """Return the stored ``key`` value, or ``None`` when absent/unreadable."""
        db_path = self._settings_db_path()
        if not os.path.exists(db_path):
            return None
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_path, timeout=5.0)
            cursor = conn.execute(
                f"SELECT value FROM {_BOT_SETTINGS_TABLE} WHERE key = ?", (str(key),)
            )
            row = cursor.fetchone()
            return str(row[0]) if row is not None else None
        except (sqlite3.Error, OSError) as exc:
            logger.warning("telegram: bot setting read failed ({}): {}", key, exc)
            return None
        finally:
            if conn is not None:
                conn.close()

    def _delete_bot_setting(self, key: str) -> None:
        """Remove ``key`` from ``bot_settings`` (never raises)."""
        db_path = self._settings_db_path()
        if not os.path.exists(db_path):
            return
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_path, timeout=5.0)
            conn.execute(
                f"DELETE FROM {_BOT_SETTINGS_TABLE} WHERE key = ?", (str(key),)
            )
            conn.commit()
        except (sqlite3.Error, OSError) as exc:
            logger.warning("telegram: bot setting delete failed ({}): {}", key, exc)
        finally:
            if conn is not None:
                conn.close()

    def is_auto_news_guard_enabled(self) -> bool:
        """Return ``True`` when the persisted auto news-guard toggle is on.

        Read by :func:`bot.main._news_watcher` before every automatic pause. Any
        missing table/row is treated as "disabled".
        """
        return self._get_bot_setting(_AUTO_NEWS_GUARD_KEY) == "1"

    async def _send_login_button(self, chat_id: int, token: str) -> None:
        """Reply with the inline button opening ``/auth/magic?token=<token>``.

        Sent to the requesting user's ``chat_id`` (not the admin) as the final
        step of the deep-link login. Never raises: failures are only logged.
        """
        url = f"{self._site_url()}/auth/magic?token={token}"
        if self.config.dry_run:
            logger.info("DRY_RUN telegram login button to {}: {}", chat_id, url)
            return
        await self._call(
            "sendMessage",
            {
                "chat_id": chat_id,
                # The plain domain is intentionally omitted from the body: Telegram
                # auto-links it to "/" above the magic-link button and splits the
                # login flow. The button caption already names botbybit.ru.
                "text": (
                    "✅ <b>Вход подтверждён.</b>\n"
                    "Нажмите кнопку ниже, чтобы открыть личный кабинет:"
                ),
                "parse_mode": "HTML",
                "disable_web_page_preview": True,
                "reply_markup": {
                    "inline_keyboard": [
                        [{"text": "🔐 Войти в кабинет botbybit.ru", "url": url}]
                    ]
                },
            },
        )

    async def _handle_login_start(
        self,
        token: str,
        chat_id: int,
        sender: dict[str, Any],
    ) -> None:
        """Complete ``token`` for any Telegram user and reply with a login button.

        Writes the sender's ``chat_id``, ``username`` and ``first_name`` into
        the portal's :class:`WebUserStore`, then sends the inline button
        linking to ``https://botbybit.ru/auth/magic?token=<token>``. Available
        to every user (not only the admin). Unknown or expired tokens are
        rejected with a short Russian hint.
        """
        store = WebUserStore(self._web_db_path())
        try:
            telegram_id = sender.get("id")
            if telegram_id is None:
                telegram_id = chat_id
            username = sender.get("username")
            first_name = sender.get("first_name")
            completed = store.complete_login_token(
                token,
                int(telegram_id),
                str(username) if username is not None else None,
                str(first_name) if first_name is not None else None,
            )
        finally:
            store.close()

        if not completed:
            logger.warning(
                "telegram: login token rejected for chat {} (unknown or expired)",
                chat_id,
            )
            if self.config.dry_run:
                logger.info("DRY_RUN telegram login rejection to {}", chat_id)
                return
            await self._call(
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": (
                        "⚠️ Ссылка для входа устарела или недействительна.\n"
                        "Откройте страницу входа на botbybit.ru и повторите попытку."
                    ),
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                },
            )
            return

        await self._send_login_button(chat_id, token)

    # --- web admin controls (botbybit.ru/admin) ---------------------------
    def _drain_web_commands(self) -> list[tuple[int, str]]:
        """Return pending ``bot_commands`` rows written by the admin terminal.

        The ``/admin`` page stores one row per button press (``pause_2h``,
        ``resume``, ``kill_all``). Each pending row is returned as
        ``(row_id, action)`` and marked ``handled`` in the same transaction so a
        command is honoured exactly once. Missing tables or databases are
        treated as "no commands" and never raise.
        """
        db_path = self._web_db_path()
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_path, timeout=5.0)
            conn.execute(
                f"CREATE TABLE IF NOT EXISTS {_BOT_COMMANDS_TABLE} ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "action TEXT NOT NULL, "
                "status TEXT NOT NULL DEFAULT 'pending', "
                "created_at TEXT NOT NULL, "
                "handled_at TEXT)"
            )
            cursor = conn.execute(
                f"SELECT id, action FROM {_BOT_COMMANDS_TABLE} "
                "WHERE status = 'pending' ORDER BY id ASC"
            )
            rows = [(int(row[0]), str(row[1])) for row in cursor.fetchall()]
            if rows:
                handled_at = datetime.now(UTC).isoformat()
                conn.executemany(
                    f"UPDATE {_BOT_COMMANDS_TABLE} SET status = 'handled', "
                    "handled_at = ? WHERE id = ?",
                    [(handled_at, row_id) for row_id, _ in rows],
                )
            conn.commit()
            return rows
        except (sqlite3.Error, OSError) as exc:
            logger.warning("telegram: web command poll failed: {}", exc)
            return []
        finally:
            if conn is not None:
                conn.close()

    async def _apply_web_command(
        self,
        action: str,
        risk_manager: RiskManager,
        on_kill: Callable[[], Awaitable[None]],
        runner: LiveRunner | None,
    ) -> None:
        """Honour one ``/admin`` control command and confirm in Telegram."""
        if action == "pause_2h":
            resume_at = datetime.now(UTC) + timedelta(hours=_PAUSE_WEB_COMMAND_HOURS)
            if runner is not None:
                resume_at = await runner.pause_for_hours(_PAUSE_WEB_COMMAND_HOURS)
            risk_manager.paused = True
            await self.send_message(
                "⏸ <b>Пауза 2ч из кабинета botbybit.ru.</b>\n"
                f"Авто-возобновление: {resume_at:%Y-%m-%d %H:%M} UTC"
            )
        elif action == "resume":
            risk_manager.paused = False
            await self.send_message("▶️ <b>Торговля возобновлена из кабинета.</b>")
        elif action == "kill_all":
            risk_manager.killed = True
            if runner is not None:
                await runner.kill_all()
            else:
                await on_kill()
            await self.send_message(
                "🚨 <b>Команда из кабинета: закрываю все позиции.</b>"
            )
        elif action == "auto_news_on":
            self._set_bot_setting(_AUTO_NEWS_GUARD_KEY, "1")
            self._set_bot_setting(
                _AUTO_NEWS_CONFIRMED_KEY, datetime.now(UTC).isoformat()
            )
            await self.send_message(
                "✅ <b>Авто-защита новостей включена из кабинета botbybit.ru.</b>"
            )
        elif action == "auto_news_off":
            self._delete_bot_setting(_AUTO_NEWS_GUARD_KEY)
            self._delete_bot_setting(_AUTO_NEWS_CONFIRMED_KEY)
            await self.send_message(
                "🔴 <b>Авто-защита новостей выключена из кабинета botbybit.ru.</b>"
            )
        else:
            logger.warning("telegram: unknown web command {!r}", action)

    # --- command polling --------------------------------------------------
    async def poll_commands(
        self,
        risk_manager: RiskManager,
        status_provider: Callable[[], str],
        on_kill: Callable[[], Awaitable[None]],
        runner: LiveRunner | None = None,
    ) -> None:
        """Long-poll ``getUpdates`` and dispatch admin control commands.

        Only updates whose ``message.chat.id`` equals
        :attr:`LiveConfig.telegram_admin_id` are honoured; every other sender is
        ignored (and logged). Supported commands:

        * ``/status`` — replies with ``status_provider()``.
        * ``/pause``  — sets ``risk_manager.paused = True``.
        * ``/resume`` — sets ``risk_manager.paused = False``.
        * ``/kill``   — sets ``risk_manager.killed = True`` and awaits ``on_kill``.

        Inline-button ``callback_query`` updates from the news alert are also
        dispatched when ``runner`` is supplied (pause 2h / close all / ignore).

        The loop runs forever until cancelled; transient API errors log a warning
        and back off for :data:`_POLL_BACKOFF_SECONDS` instead of terminating,
        while :class:`asyncio.CancelledError` is re-raised so shutdown works.
        """
        logger.info(
            "telegram: command polling started for admin {}",
            self.config.telegram_admin_id,
        )
        while True:
            try:
                for _row_id, action in self._drain_web_commands():
                    await self._apply_web_command(
                        action, risk_manager, on_kill, runner
                    )
                updates = await self._fetch_updates()
                if updates is None:
                    await asyncio.sleep(_POLL_BACKOFF_SECONDS)
                    continue
                for update in updates:
                    await self._handle_update(
                        update, risk_manager, status_provider, on_kill, runner
                    )
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - never let polling die
                logger.warning(
                    "telegram: poll iteration failed: {}: {}",
                    type(exc).__name__,
                    exc,
                )
                await asyncio.sleep(_POLL_BACKOFF_SECONDS)

    async def _fetch_updates(self) -> list[dict[str, Any]] | None:
        """Fetch pending updates, advancing the offset; ``None`` on error."""
        result = await self._call(
            "getUpdates",
            {
                "offset": self._offset,
                "timeout": _POLL_TIMEOUT,
                "allowed_updates": ["message", "callback_query"],
            },
        )
        if result is None:
            return None
        updates = result.get("result") or []
        for update in updates:
            self._offset = max(self._offset, int(update["update_id"]) + 1)
        return updates

    async def _handle_update(
        self,
        update: dict[str, Any],
        risk_manager: RiskManager,
        status_provider: Callable[[], str],
        on_kill: Callable[[], Awaitable[None]],
        runner: LiveRunner | None = None,
    ) -> None:
        """Dispatch a single update.

        Handles ``callback_query`` updates, the deep-link login
        ``/start login_<token>`` from any user, and admin control commands
        from :attr:`LiveConfig.telegram_admin_id` only.
        """
        callback = update.get("callback_query")
        if callback is not None:
            await self._handle_callback(callback, runner, on_kill)
            return

        message = update.get("message") or {}
        chat = message.get("chat") or {}
        sender = message.get("from") or {}
        sender_id = chat.get("id")
        text = (message.get("text") or "").strip()

        # Deep-link login: ``/start login_<token>`` is accepted from ANY user
        # (not just the admin) so subscribers can sign in to botbybit.ru.
        login_token = self._login_token_from_text(text)
        if login_token is not None and sender_id is not None:
            await self._handle_login_start(login_token, int(sender_id), sender)
            return

        if sender_id != self.config.telegram_admin_id:
            logger.warning(
                "telegram: ignoring command from unauthorised chat {}", sender_id
            )
            return
        if not text.startswith("/"):
            return

        command = text.split()[0].split("@")[0].lower()
        if command == "/status":
            await self._send_status_with_auto_button(status_provider())
        elif command == "/pause":
            risk_manager.paused = True
            await self.send_message("⏸️ Торговля приостановлена вручную.")
        elif command == "/resume":
            risk_manager.paused = False
            await self.send_message("▶️ Торговля возобновлена.")
        elif command == "/kill":
            risk_manager.killed = True
            await self.send_message("🛑 Аварийная остановка: закрываю все позиции.")
            await on_kill()
        else:
            await self.send_message(
                "Неизвестная команда. Доступно: /status, /pause, /resume, /kill"
            )

    async def _handle_callback(
        self,
        callback: dict[str, Any],
        runner: LiveRunner | None,
        on_kill: Callable[[], Awaitable[None]],
    ) -> None:
        """Dispatch an authorised inline-button ``callback_query`` from a news alert.

        Only callbacks sent by :attr:`LiveConfig.telegram_admin_id` are honoured.
        Recognised ``callback_data`` values:

        * ``news_pause_2h``     — pause trading for two hours via ``runner``.
        * ``news_kill_all``     — close every position via ``runner`` (or ``on_kill``).
        * ``news_ignore``       — acknowledge and continue trading.
        * ``news_auto_prompt``  — send the 2-step Auto-защита disclaimer (step 1).
        * ``news_auto_confirm`` — persist ``auto_news_guard = 1`` (step 2).
        * ``news_auto_cancel``  — decline the disclaimer; nothing is persisted.
        * ``news_auto_off``     — clear the persisted ``auto_news_guard`` toggle.
        """
        data = str(callback.get("data") or "")
        callback_id = str(callback.get("id") or "")
        sender = callback.get("from") or {}
        message = callback.get("message") or {}
        chat = message.get("chat") or {}
        sender_id = sender.get("id")
        if sender_id is None:
            sender_id = chat.get("id")
        if sender_id != self.config.telegram_admin_id:
            logger.warning(
                "telegram: ignoring callback {} from unauthorised chat {}",
                data,
                sender_id,
            )
            return

        if data == "news_pause_2h":
            if runner is not None:
                resume_at = await runner.pause_for_hours(2.0)
                await self._answer_callback(callback_id, "⏸ Пауза на 2 часа")
                await self.send_message(
                    "⏸ <b>Торговля приостановлена на 2 часа.</b>\n"
                    f"Авто-возобновление: {resume_at:%Y-%m-%d %H:%M} UTC"
                )
            else:  # pragma: no cover - runner is always wired in production
                await self._answer_callback(callback_id, "⏸ Пауза недоступна")
        elif data == "news_kill_all":
            if runner is not None:
                await runner.kill_all()
            else:  # pragma: no cover - runner is always wired in production
                await on_kill()
            await self._answer_callback(callback_id, "🚨 Закрываю все позиции")
            await self.send_message(
                "🚨 <b>Закрываю все позиции по команде новостей.</b>"
            )
        elif data == "news_ignore":
            await self._answer_callback(
                callback_id, "✅ Игнорировано, торговля продолжается"
            )
        elif data == "news_auto_prompt":
            await self._answer_callback(callback_id, "🤖 Авто-защита: подтверждение")
            await self.send_auto_news_disclaimer()
        elif data == "news_auto_confirm":
            now = datetime.now(UTC).isoformat()
            self._set_bot_setting(_AUTO_NEWS_GUARD_KEY, "1")
            self._set_bot_setting(_AUTO_NEWS_CONFIRMED_KEY, now)
            await self._answer_callback(callback_id, "🤖 Авто-защита включена")
            await self._call(
                "sendMessage",
                {
                    "chat_id": self.config.telegram_admin_id,
                    "text": (
                        "✅ <b>Авто-защита новостей включена.</b>\n"
                        "Локальная новость ставит на паузу 2ч только затронутую "
                        "монету, глобальная/макро — весь портфель. По истечении "
                        "2 часов пауза снимается автоматически."
                    ),
                    "parse_mode": "HTML",
                    "disable_web_page_preview": True,
                    "reply_markup": {
                        "inline_keyboard": [
                            [
                                {
                                    "text": "🔴 Выключить Авто-защиту",
                                    "callback_data": "news_auto_off",
                                }
                            ]
                        ]
                    },
                },
            )
        elif data == "news_auto_cancel":
            await self._answer_callback(callback_id, "❌ Отменено")
            await self.send_message(
                "❌ <b>Авто-защита не включена.</b> Режим остаётся выключенным."
            )
        elif data == "news_auto_off":
            self._delete_bot_setting(_AUTO_NEWS_GUARD_KEY)
            self._delete_bot_setting(_AUTO_NEWS_CONFIRMED_KEY)
            await self._answer_callback(callback_id, "🔴 Авто-защита выключена")
            await self.send_message(
                "🔴 <b>Авто-защита новостей выключена.</b> "
                "Автоматические паузы по новостям больше не применяются."
            )
        else:
            logger.warning("telegram: unknown callback data {}", data)
            await self._answer_callback(callback_id, "Неизвестное действие.")
