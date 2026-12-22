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

Russian text is used for all user-facing Telegram messages; code, comments and
log lines stay in English (see ``AGENTS.md``).
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any, Final

import aiohttp
from loguru import logger

from bot.app.core.live_config import LiveConfig
from bot.app.risk.manager import RiskManager

__all__ = ["TelegramNotifier"]

# Suffix of the Bot API method path; the base URL and token are injected per
# request from :class:`LiveConfig` (``telegram_base_url`` / bot token).
_API_PATH: Final[str] = "/bot"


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

    # --- command polling --------------------------------------------------
    async def poll_commands(
        self,
        risk_manager: RiskManager,
        status_provider: Callable[[], str],
        on_kill: Callable[[], Awaitable[None]],
    ) -> None:
        """Long-poll ``getUpdates`` and dispatch admin control commands.

        Only updates whose ``message.chat.id`` equals
        :attr:`LiveConfig.telegram_admin_id` are honoured; every other sender is
        ignored (and logged). Supported commands:

        * ``/status`` — replies with ``status_provider()``.
        * ``/pause``  — sets ``risk_manager.paused = True``.
        * ``/resume`` — sets ``risk_manager.paused = False``.
        * ``/kill``   — sets ``risk_manager.killed = True`` and awaits ``on_kill``.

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
                updates = await self._fetch_updates()
                if updates is None:
                    await asyncio.sleep(_POLL_BACKOFF_SECONDS)
                    continue
                for update in updates:
                    await self._handle_update(
                        update, risk_manager, status_provider, on_kill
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
                "allowed_updates": ["message"],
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
    ) -> None:
        """Dispatch a single update if it is an authorised admin command."""
        message = update.get("message") or {}
        chat = message.get("chat") or {}
        sender_id = chat.get("id")
        text = (message.get("text") or "").strip()
        if sender_id != self.config.telegram_admin_id:
            logger.warning(
                "telegram: ignoring command from unauthorised chat {}", sender_id
            )
            return
        if not text.startswith("/"):
            return

        command = text.split()[0].split("@")[0].lower()
        if command == "/status":
            await self.send_message(status_provider())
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
