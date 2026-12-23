"""Production entrypoint for the Makefab live Strategy v4.5 trading bot.

Boots the full live stack — configuration, Bybit gateway, isolated risk engine,
Telegram controller and the hourly :class:`~bot.app.execution.runner.LiveRunner`
— and then runs two long-lived ``asyncio`` tasks until a shutdown signal:

1. Telegram admin command polling (``/status``, ``/pause``, ``/resume``, ``/kill``).
2. An hourly scheduler that wakes ``5`` seconds past every closed ``1H`` UTC
   candle boundary (``:00:05 UTC``) and triggers one trading cycle.

Logging goes to ``stdout`` (Portainer-ready) and to a rotating file under
:attr:`bot.app.core.live_config.LiveConfig.log_dir` (``10 MB`` x ``5`` files).
Log lines, code and comments are English; all Telegram messages are Russian
(see ``AGENTS.md``). ``DRY_RUN`` and ``TESTNET`` default to ``True`` and the
process fails fast when the required secrets are missing.
"""

from __future__ import annotations

import asyncio
import os
import signal
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from loguru import logger

from bot.app.core.live_config import LiveConfig
from bot.app.exchange.bybit_gateway import BybitGateway
from bot.app.execution.runner import LiveRunner
from bot.app.notifications.news_guard import NewsRiskGuard, format_alert_ru
from bot.app.notifications.telegram import TelegramNotifier
from bot.app.risk.manager import RiskManager
from web.news_seo import SeoNewsStore

__all__ = ["main", "seconds_until_next_hour_tick"]

# Rotating file sink policy (see ``AGENTS.md``): 10 MB per file x 5 files.
_LOG_MAX_BYTES: Final[int] = 10 * 1024 * 1024
_LOG_RETENTION: Final[int] = 5

# Log format shared by the stdout and file sinks (structured, Portainer-friendly).
_LOG_FORMAT: Final[str] = (
    "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level>"
)

# Scheduler offset (seconds) past the closed 1H boundary; aligns with ``:00:05``.
_HOUR_TICK_OFFSET_SECONDS: Final[int] = 5

# Background news-risk poll cadence (seconds); 10 minutes per the task spec.
_NEWS_POLL_INTERVAL_SECONDS: Final[int] = 600

# Portal SQLite database where live news alerts are published as SEO articles.
_WEB_DB_PATH_ENV: Final[str] = "WEB_DB_PATH"
_WEB_DB_PATH_DEFAULT: Final[str] = "/app/data/web/users.db"


def configure_logging(config: LiveConfig) -> None:
    """Install ``stdout`` and rotating-file loguru sinks.

    The ``stdout`` sink is kept first so container logs are captured by
    Portainer's Docker log driver; the file sink writes under
    :attr:`LiveConfig.log_dir` with a ``10 MB`` x ``5`` rotation policy.
    """
    logger.remove()
    logger.add(sys.stdout, level="INFO", format=_LOG_FORMAT, colorize=False)

    log_dir = Path(config.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    logger.add(
        log_dir / "tradingbot_{time:YYYY-MM-DD}.log",
        level="DEBUG",
        format=_LOG_FORMAT,
        rotation=_LOG_MAX_BYTES,
        retention=_LOG_RETENTION,
        encoding="utf-8",
        enqueue=True,
    )


def seconds_until_next_hour_tick(now_utc: datetime) -> float:
    """Return seconds until the next closed ``1H`` UTC boundary plus ``5`` s.

    The target wall-clock instant is the upcoming ``:00`` minute of an hour with
    :data:`_HOUR_TICK_OFFSET_SECONDS` added (``:00:05 UTC``), i.e. the moment the
    previous hourly candle is guaranteed to be closed on every exchange feed.
    """
    next_hour = (
        now_utc.replace(minute=0, second=0, microsecond=0) + timedelta(hours=1)
    )
    target = next_hour + timedelta(seconds=_HOUR_TICK_OFFSET_SECONDS)
    return (target - now_utc).total_seconds()


async def _hourly_scheduler(runner: LiveRunner) -> None:
    """Sleep to each closed 1H UTC boundary (``:00:05``) and run one cycle.

    The very first cycle runs immediately so the bot acts on the last closed
    candle right after startup instead of waiting for the next hour boundary.
    """
    logger.info("scheduler: first hourly cycle on startup")
    await runner.run_hourly_cycle()

    while True:
        delay = seconds_until_next_hour_tick(datetime.now(UTC))
        logger.info("scheduler: next cycle in {:.1f}s", delay)
        await asyncio.sleep(delay)
        try:
            await runner.run_hourly_cycle()
        except Exception as exc:  # noqa: BLE001 - a bad cycle must not kill the scheduler
            logger.exception("scheduler: hourly cycle failed: {}", exc)


async def _news_watcher(news_guard: NewsRiskGuard, notifier: TelegramNotifier) -> None:
    """Poll the news guard every :data:`_NEWS_POLL_INTERVAL_SECONDS` and alert.

    The first poll runs after one interval (not on startup) so a fresh deploy
    does not immediately re-alert headlines already seen by a previous run. Each
    deduplicated :class:`~bot.app.notifications.news_guard.NewsAlert` is rendered
    to Russian HTML and pushed with action buttons via
    :meth:`TelegramNotifier.send_news_alert`. Fresh alerts are also ingested into
    the portal's :class:`web.news_seo.SeoNewsStore` so live market events appear
    automatically on ``https://botbybit.ru/news``. Feed errors are logged and
    never terminate the loop; :class:`asyncio.CancelledError` is re-raised so
    shutdown works.
    """
    logger.info(
        "news watcher: started (interval={}s)", _NEWS_POLL_INTERVAL_SECONDS
    )
    while True:
        await asyncio.sleep(_NEWS_POLL_INTERVAL_SECONDS)
        try:
            alerts = await news_guard.poll_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a feed outage must not kill the loop
            logger.exception("news watcher: poll failed: {}", exc)
            continue
        if alerts:
            _publish_alerts_to_portal(alerts)
        for alert in alerts:
            await notifier.send_news_alert(format_alert_ru(alert))


def _publish_alerts_to_portal(alerts: list[Any]) -> None:
    """Publish each fresh news alert as an SEO article on the web portal.

    Opens :class:`SeoNewsStore` against the portal SQLite database
    (:envvar:`WEB_DB_PATH`, default :data:`_WEB_DB_PATH_DEFAULT`) and ingests
    every alert idempotently, so live market events surface on
    ``https://botbybit.ru/news``. Any storage failure is logged and swallowed so
    it can never break the trading bot's news loop.
    """
    db_path = os.getenv(_WEB_DB_PATH_ENV, _WEB_DB_PATH_DEFAULT)
    store: SeoNewsStore | None = None
    try:
        store = SeoNewsStore(db_path)
        for alert in alerts:
            slug = store.ingest_from_news_alert(
                alert.title,
                alert.source,
                list(alert.matched_tags),
                alert.severity,
            )
            logger.info("news watcher: published article slug={}", slug)
    except Exception as exc:  # noqa: BLE001 - publishing must not break the bot
        logger.exception("news watcher: portal publish failed: {}", exc)
    finally:
        if store is not None:
            store.close()


def _mode_label(config: LiveConfig) -> tuple[str, str]:
    """Return the Russian ``(execution, network)`` mode labels for alerts."""
    execution = "DRY-RUN" if config.dry_run else "LIVE"
    if config.demo_trading:
        network = "DEMO-TRADING"
    else:
        network = "TESTNET" if config.testnet else "MAINNET"
    return execution, network


def _startup_alert(config: LiveConfig) -> str:
    """Build the Russian startup message shown to the Telegram admin."""
    execution, network = _mode_label(config)
    pairs = ", ".join(config.pairs)
    return (
        "🤖 <b>Торговый бот запущен</b>\n"
        f"Режим исполнения: <b>{execution}</b>\n"
        f"Сеть биржи: <b>{network}</b> "
        f"(DRY_RUN={config.dry_run}, TESTNET={config.testnet})\n"
        f"Пары: {pairs}\n"
        f"Риск на сделку: {config.risk_per_trade:.4g}\n"
        f"Макс. позиций: {config.max_open_positions}"
    )


def _shutdown_alert(config: LiveConfig) -> str:
    """Build the Russian shutdown message shown to the Telegram admin."""
    execution, network = _mode_label(config)
    return (
        "🛑 <b>Торговый бот остановлен</b>\n"
        f"Режим: {execution} / {network}"
    )


def _install_signal_handlers() -> asyncio.Event:
    """Register SIGINT/SIGTERM handlers that set the returned stop event."""
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _request_stop() -> None:
        logger.info("shutdown: stop signal received")
        stop_event.set()

    for signame in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, signame, None)
        if sig is None:  # pragma: no cover - platform without the signal
            continue
        try:
            loop.add_signal_handler(sig, _request_stop)
        except NotImplementedError:  # pragma: no cover - Windows proactor loop
            signal.signal(sig, lambda *_: _request_stop())

    return stop_event


async def _wait_for_stop(
    tasks: list[asyncio.Task[Any]], stop_event: asyncio.Event
) -> None:
    """Return when a stop signal fires or any background task finishes."""
    stop_waiter: asyncio.Task[Any] = asyncio.ensure_future(stop_event.wait())
    try:
        await asyncio.wait([*tasks, stop_waiter], return_when=asyncio.FIRST_COMPLETED)
    finally:
        stop_waiter.cancel()


async def _run_stack() -> None:
    """Build the live stack and run both background tasks until cancelled.

    Config (and therefore the required secrets) is validated first, so a
    misconfigured deployment fails fast before any network call is made.
    """
    config = LiveConfig()  # type: ignore[call-arg]  # secrets resolved from env/.env
    configure_logging(config)
    logger.info(
        "startup: DRY_RUN={} TESTNET={} pairs={}",
        config.dry_run,
        config.testnet,
        config.pairs,
    )

    gateway = BybitGateway(config)
    risk_manager = RiskManager(config)
    telegram = TelegramNotifier(config)
    runner = LiveRunner(config, gateway, risk_manager, telegram)
    news_guard = NewsRiskGuard(config)

    stop_event = _install_signal_handlers()
    tasks: list[asyncio.Task[Any]] = []

    try:
        await gateway.load_specs()
        await telegram.send_message(_startup_alert(config))

        tasks = [
            asyncio.create_task(
                telegram.poll_commands(
                    risk_manager, runner.status_text, runner.emergency_kill, runner
                ),
                name="telegram-poll",
            ),
            asyncio.create_task(
                _hourly_scheduler(runner),
                name="hourly-scheduler",
            ),
            asyncio.create_task(
                _news_watcher(news_guard, telegram),
                name="news-watcher",
            ),
        ]
        await _wait_for_stop(tasks, stop_event)
    finally:
        logger.info("shutdown: cancelling background tasks")
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        await telegram.send_message(_shutdown_alert(config))
        await gateway.close()
        await news_guard.close()
        await telegram.close()
        runner.close()
        logger.info("shutdown: complete")


async def main() -> None:
    """Async entrypoint: run the live stack end-to-end."""
    await _run_stack()


if __name__ == "__main__":
    asyncio.run(main())
