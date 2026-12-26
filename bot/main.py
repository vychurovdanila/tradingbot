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
import html
import os
import signal
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

from loguru import logger

from bot.app.core.live_config import LiveConfig
from bot.app.exchange.bybit_gateway import BybitGateway
from bot.app.execution.runner import ClosedTrade, LiveRunner
from bot.app.notifications.news_guard import NewsAlert, NewsRiskGuard
from bot.app.notifications.telegram import TelegramNotifier
from bot.app.risk.manager import RiskManager
from web.news_seo import SeoNewsStore

__all__ = ["main", "seconds_until_next_hour_tick", "seconds_until_utc_hour"]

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

# Duration (seconds) of an automatic news pause — 2 hours per the task spec.
_AUTO_NEWS_PAUSE_SECONDS: Final[int] = 7200

# Daily GigaChat liquidity briefing wake-up: 09:00 MSK == 06:00 UTC.
_BRIEFING_HOUR_UTC: Final[int] = 6

# Post-mortem drain cadence (seconds); the closed-trade buffer is polled every
# 15 minutes so an AI review lands shortly after a position closes.
_POSTMORTEM_POLL_INTERVAL_SECONDS: Final[int] = 900

# Portal SQLite database where live news alerts are published as SEO articles.
_WEB_DB_PATH_ENV: Final[str] = "WEB_DB_PATH"
_WEB_DB_PATH_DEFAULT: Final[str] = "/app/data/web/users.db"

# Public portal origin used to build ``/news/{slug}`` links in Telegram alerts.
_WEB_SITE_URL_DEFAULT: Final[str] = "https://botbybit.ru"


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
    Before each cycle any news-guard pause whose 2h timer has elapsed is reported
    with a single calm "trading resumed" notice.
    """
    logger.info("scheduler: first hourly cycle on startup")
    await _notify_expired_pauses(runner.risk_manager, runner.notifier)
    await runner.run_hourly_cycle()

    while True:
        delay = seconds_until_next_hour_tick(datetime.now(UTC))
        logger.info("scheduler: next cycle in {:.1f}s", delay)
        await asyncio.sleep(delay)
        try:
            await _notify_expired_pauses(runner.risk_manager, runner.notifier)
            await runner.run_hourly_cycle()
        except Exception as exc:  # noqa: BLE001 - a bad cycle must not kill the scheduler
            logger.exception("scheduler: hourly cycle failed: {}", exc)


async def _notify_expired_pauses(
    risk_manager: RiskManager, notifier: TelegramNotifier
) -> None:
    """Send one calm "trading resumed" notice per just-expired news pause.

    Called from the hourly scheduler and the news watcher so a 2h pause is
    lifted automatically (no manual re-enable) and the operator is told trading
    continues as usual.
    """
    for target in risk_manager.pop_expired_pauses():
        logger.info("news guard: pause expired for {} — trading resumed", target)
        await notifier.send_message(
            "✅ 2-часовая новостная пауза "
            f"(<b>{target}</b>) завершена, торговля продолжается в штатном режиме."
        )


def _site_url() -> str:
    """Return the public portal origin (``WEB_SITE_URL`` or botbybit.ru)."""
    return os.getenv("WEB_SITE_URL", _WEB_SITE_URL_DEFAULT).rstrip("/")


def _format_news_alert_ru(alert: NewsAlert) -> str:
    """Render ``alert`` as a clean Russian HTML block for Telegram.

    Uses bullet points, an explicit affected-coins line and a short risk
    context so the operator can triage the headline at a glance. When the
    GigaChat analyst has produced Russian copy the translated ``ru_title`` and
    ``ru_tldr`` headline the card (instead of the raw English headline) and its
    ``ru_market_impact`` / ``ru_risk_comment`` replace the static risk note, so
    every message is a unique, article-specific analysis. Macro alerts
    (``severity == "high"``) without AI copy keep the stronger macro risk note.
    """
    is_macro = alert.severity == "high"
    header = "🚨 МАКРО-СОБЫТИЕ" if is_macro else "⚡ НОВОСТЬ РЫНКА"
    coins = ", ".join(alert.matched_tags) if alert.matched_tags else "—"
    lines = [f"<b>{header}</b>", f"• <b>{html.escape(alert.ru_title or alert.title)}</b>"]
    if alert.ru_tldr:
        lines.append(f"• {html.escape(alert.ru_tldr)}")
    lines.append(f"• Источник: {html.escape(alert.source)}")
    lines.append(f"• Затронуты: {html.escape(coins)}")
    if alert.ru_market_impact:
        lines.append(f"• Влияние: {html.escape(alert.ru_market_impact)}")
    if alert.risk_verdict:
        lines.append(f"• Вердикт: <b>{html.escape(alert.risk_verdict)}</b>")
    if alert.ru_risk_comment:
        risk = alert.ru_risk_comment
    elif is_macro:
        risk = (
            "Риск: повышенная волатильность на макро-выходе — входы "
            "приостановлены до стабилизации."
        )
    else:
        risk = (
            "Риск: точечная реакция по затронутым монетам — следим за "
            "подтверждением на закрытой 1H-свече."
        )
    lines.append(f"• {html.escape(risk)}")
    if alert.url:
        lines.append(f'• <a href="{alert.url}">Первоисточник</a>')
    return "\n".join(lines)


def _portfolio_pairs() -> list[str]:
    """Return the configured portfolio pairs (7 by default) as a list."""
    return list(LiveConfig().pairs)


def _affected_pairs(alert: NewsAlert, pairs: list[str]) -> list[str]:
    """Return the portfolio ``pairs`` whose base coin is tagged in ``alert``.

    ``alert.matched_tags`` holds short tags such as ``"XRP"`` or ``"BTC"``; a
    pair like ``"XRP/USDT:USDT"`` matches when its base coin (``XRP``) is present.
    """
    tags = {str(tag).upper() for tag in alert.matched_tags}
    affected: list[str] = []
    for pair in pairs:
        base = pair.split("/", 1)[0].strip().upper()
        if base and base in tags:
            affected.append(pair)
    return affected


async def _news_watcher(
    news_guard: NewsRiskGuard,
    notifier: TelegramNotifier,
    risk_manager: RiskManager,
) -> None:
    """Poll the news guard every :data:`_NEWS_POLL_INTERVAL_SECONDS` and alert.

    The first poll runs after one interval (not on startup) so a fresh deploy
    does not immediately re-alert headlines already seen by a previous run. Each
    deduplicated :class:`~bot.app.notifications.news_guard.NewsAlert` is published
    to the portal's :class:`web.news_seo.SeoNewsStore` first to obtain its slug,
    then rendered to clean Russian HTML and pushed with action buttons plus a
    direct link to ``/news/{slug}`` and the ``/admin`` control panel via
    :meth:`TelegramNotifier.send_news_alert`.

    When the persisted ``auto_news_guard`` toggle is on (see
    :meth:`TelegramNotifier.is_auto_news_guard_enabled`) a pause is triggered
    *only* for headlines whose GigaChat ``risk_verdict`` is ``PAUSE_PORTFOLIO``
    or ``PAUSE_COIN``: a portfolio-wide verdict pauses the whole book for two
    hours and a coin-specific verdict pauses only the affected pairs, each
    announced with a calm notice. ``INFO_ONLY`` news still informs the operator
    but never halts trading. Expired pauses are lifted automatically with a
    single "trading resumed" message. Feed errors are logged and never terminate
    the loop; :class:`asyncio.CancelledError` is re-raised so shutdown works.
    """
    logger.info(
        "news watcher: started (interval={}s)", _NEWS_POLL_INTERVAL_SECONDS
    )
    pairs = notifier.config.pairs
    while True:
        await asyncio.sleep(_NEWS_POLL_INTERVAL_SECONDS)
        try:
            alerts = await news_guard.poll_once()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a feed outage must not kill the loop
            logger.exception("news watcher: poll failed: {}", exc)
            continue
        slugs = _publish_alerts_to_portal(alerts) if alerts else {}
        base = _site_url()
        auto_guard = notifier.is_auto_news_guard_enabled()
        for alert in alerts:
            slug = slugs.get(alert.alert_id)
            article_url = f"{base}/news/{slug}" if slug else None
            await notifier.send_news_alert(
                _format_news_alert_ru(alert), article_url=article_url
            )
            if auto_guard and alert.risk_verdict in {"PAUSE_PORTFOLIO", "PAUSE_COIN"}:
                await _apply_auto_news_pause(alert, notifier, risk_manager, pairs)
        await _notify_expired_pauses(risk_manager, notifier)


async def _apply_auto_news_pause(
    alert: NewsAlert,
    notifier: TelegramNotifier,
    risk_manager: RiskManager,
    pairs: list[str],
) -> None:
    """Apply an automatic 2h news pause for ``alert`` under the auto-guard.

    ``PAUSE_PORTFOLIO`` pauses the whole portfolio; ``PAUSE_COIN`` pauses only
    the affected pairs (falling back to a portfolio pause when no specific pair
    matches). Each case sends one calm Russian notice that trading resumes
    automatically after two hours.
    """
    window = _AUTO_NEWS_PAUSE_SECONDS
    affected = _affected_pairs(alert, pairs)
    is_global = alert.risk_verdict == "PAUSE_PORTFOLIO" or not affected
    if is_global:
        risk_manager.pause_for(window)
        logger.info("news guard: portfolio paused for {}s (auto)", window)
        await notifier.send_message(
            "🤖 <b>Авто-защита: глобальная/макро-новость.</b>\n"
            "Весь портфель поставлен на паузу 2 часа. По истечении торговля "
            "возобновится автоматически — вручную включать ничего не нужно."
        )
        return
    for pair in affected:
        risk_manager.pause_symbol_for(pair, window)
    labels = ", ".join(sorted({pair.split("/", 1)[0] for pair in affected}))
    logger.info("news guard: paused pairs for {}s (auto): {}", window, affected)
    await notifier.send_message(
        "🤖 <b>Авто-защита: локальная новость.</b>\n"
        f"Пары <b>{labels}</b> поставлены на паузу 2 часа. По истечении "
        "торговля возобновится автоматически — вручную включать ничего не нужно."
    )


def _publish_alerts_to_portal(alerts: list[NewsAlert]) -> dict[str, str]:
    """Publish each fresh news alert as an SEO article on the web portal.

    Opens :class:`SeoNewsStore` against the portal SQLite database
    (:envvar:`WEB_DB_PATH`, default :data:`_WEB_DB_PATH_DEFAULT`) and ingests
    every alert idempotently, so live market events surface on
    ``https://botbybit.ru/news``. Returns a ``{alert_id: slug}`` map so the
    caller can link the Telegram alert to the published ``/news/{slug}`` page.
    Any storage failure is logged and swallowed so it can never break the
    trading bot's news loop.
    """
    db_path = os.getenv(_WEB_DB_PATH_ENV, _WEB_DB_PATH_DEFAULT)
    slugs: dict[str, str] = {}
    store: SeoNewsStore | None = None
    try:
        store = SeoNewsStore(db_path)
        for alert in alerts:
            slug = store.ingest_from_news_alert(
                alert.title,
                alert.source,
                list(alert.matched_tags),
                alert.severity,
                ru_title=alert.ru_title,
                ru_tldr=alert.ru_tldr,
                ru_market_impact=alert.ru_market_impact,
                ru_risk_comment=alert.ru_risk_comment,
                risk_verdict=alert.risk_verdict,
            )
            slugs[alert.alert_id] = slug
            logger.info("news watcher: published article slug={}", slug)
    except Exception as exc:  # noqa: BLE001 - publishing must not break the bot
        logger.exception("news watcher: portal publish failed: {}", exc)
    finally:
        if store is not None:
            store.close()
    return slugs


async def _daily_briefing(news_guard: NewsRiskGuard, notifier: TelegramNotifier) -> None:
    """Send one GigaChat liquidity briefing per day at 09:00 MSK (06:00 UTC).

    Sleeps to the next :data:`_BRIEFING_HOUR_UTC`, asks the analyst for the
    briefing and sends the Russian card. When the AI step is unavailable or the
    answer is malformed the day is skipped (no boilerplate). A bad cycle is
    logged and never kills the loop; :class:`asyncio.CancelledError` is re-raised
    so shutdown works.
    """
    logger.info("daily briefing: scheduled for {:02d}:00 UTC", _BRIEFING_HOUR_UTC)
    while True:
        delay = seconds_until_utc_hour(datetime.now(UTC), _BRIEFING_HOUR_UTC)
        logger.info("daily briefing: next in {:.0f}s", delay)
        await asyncio.sleep(delay)
        try:
            context = _market_context(list(notifier.config.pairs))
            briefing = await news_guard.daily_liquidity_briefing(context)
            if briefing:
                await notifier.send_message(_format_briefing_ru(briefing))
                logger.info("daily briefing: sent")
            else:
                logger.info("daily briefing: analyst unavailable; skipped")
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad briefing must not kill the loop
            logger.exception("daily briefing: failed: {}", exc)


async def _post_mortem_watcher(
    runner: LiveRunner,
    news_guard: NewsRiskGuard,
    notifier: TelegramNotifier,
) -> None:
    """Drain just-closed trades every :data:`_POSTMORTEM_POLL_INTERVAL_SECONDS`.

    Each :class:`~bot.app.execution.runner.ClosedTrade` buffered on the runner is
    turned into a GigaChat post-mortem (with a Pip-Boy cover prompt) and sent as
    a Russian review card. Failures are logged and swallowed so a review backlog
    can never break the trading loop.
    """
    logger.info(
        "post-mortem watcher: started (interval={}s)",
        _POSTMORTEM_POLL_INTERVAL_SECONDS,
    )
    while True:
        await asyncio.sleep(_POSTMORTEM_POLL_INTERVAL_SECONDS)
        try:
            while runner.closed_trades:
                trade = runner.closed_trades.popleft()
                review = await news_guard.trade_post_mortem(
                    trade.symbol,
                    trade.side,
                    trade.entry_price,
                    trade.exit_price,
                    trade.qty,
                    trade.pnl,
                    trade.reason,
                )
                if review:
                    await notifier.send_message(_format_postmortem_ru(trade, review))
                    logger.info("post-mortem: sent review for {}", trade.symbol)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad review must not kill the loop
            logger.exception("post-mortem watcher: failed: {}", exc)


def seconds_until_utc_hour(now_utc: datetime, hour: int) -> float:
    """Return seconds until the next ``hour:00:00`` UTC instant.

    Used by the daily-briefing scheduler so the memo fires once per day at the
    configured UTC hour (09:00 MSK == 06:00 UTC), independent of process start.
    """
    target = now_utc.replace(hour=hour, minute=0, second=0, microsecond=0)
    if target <= now_utc:
        target += timedelta(days=1)
    return (target - now_utc).total_seconds()


def _market_context(pairs: list[str]) -> str:
    """Build the Russian market-context block for the daily briefing prompt.

    Only locally-known facts are passed (portfolio coins and the current UTC
    session window); no exchange call is made so the briefing never blocks on the
    network and cannot break the trading stack.
    """
    coins = ", ".join(sorted({pair.split("/", 1)[0] for pair in pairs}))
    now_utc = datetime.now(UTC)
    return (
        f"Монеты портфеля: {coins or '—'}.\n"
        f"Торговая сессия (UTC): {now_utc:%Y-%m-%d %H:%M}.\n"
        "Оцени баланс ликвидности, вероятные зоны ликвидаций и риски фандинга "
        "на предстоящую сессию."
    )


def _format_briefing_ru(briefing: dict[str, Any]) -> str:
    """Render the daily liquidity briefing JSON as a Russian Telegram card."""
    title = str(briefing.get("ru_title") or "Утренний брифинг ликвидности").strip()
    tldr = str(briefing.get("ru_tldr") or "").strip()
    note = str(briefing.get("liquidity_note") or "").strip()
    risk = str(briefing.get("risk_level") or "MEDIUM").strip().upper()
    watch = briefing.get("watch_coins")
    coins = ", ".join(str(c) for c in watch) if isinstance(watch, list) and watch else "—"
    lines = [
        "🧭 <b>Утренний брифинг ликвидности (09:00 МСК)</b>",
        f"• <b>{html.escape(title)}</b>",
    ]
    if tldr:
        lines.append(f"• {html.escape(tldr)}")
    if note:
        lines.append(f"• Ликвидность: {html.escape(note)}")
    lines.append(f"• В фокусе: {html.escape(coins)}")
    lines.append(f"• Риск сессии: <b>{html.escape(risk)}</b>")
    return "\n".join(lines)


def _format_postmortem_ru(trade: ClosedTrade, review: dict[str, Any]) -> str:
    """Render a closed-trade AI post-mortem as a Russian Telegram card."""
    title = str(review.get("ru_title") or f"Разбор сделки {trade.symbol}").strip()
    tldr = str(review.get("ru_tldr") or "").strip()
    verdict = str(review.get("verdict") or "").strip()
    lessons = str(review.get("lessons") or "").strip()
    lines = [
        "📋 <b>Разбор закрытой сделки</b>",
        f"• <b>{html.escape(title)}</b>",
        f"• Итог: {trade.pnl:+.4f} USDT ({html.escape(trade.side)})",
    ]
    if tldr:
        lines.append(f"• {html.escape(tldr)}")
    if verdict:
        lines.append(f"• Оценка: {html.escape(verdict)}")
    if lessons:
        lines.append(f"• Вывод: {html.escape(lessons)}")
    return "\n".join(lines)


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
                _news_watcher(news_guard, telegram, risk_manager),
                name="news-watcher",
            ),
            asyncio.create_task(
                _daily_briefing(news_guard, telegram),
                name="daily-briefing",
            ),
            asyncio.create_task(
                _post_mortem_watcher(runner, news_guard, telegram),
                name="post-mortem-watcher",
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
