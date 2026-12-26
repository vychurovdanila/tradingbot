"""FastAPI application factory for the ``botbybit.ru`` portal.

Exposes the public landing page, the Telegram Login Widget callback, the
Telegram bot deep-link login flow (``/login/telegram`` -> ``/auth/magic``),
the subscriber cabinet and the admin terminal. All data is read from the live bot's
SQLite state through :class:`web.db.BotStatsReader` (read-only) and portal users
are managed via :class:`web.db.WebUserStore`. Sessions are signed ``HttpOnly``
cookies built on :mod:`web.auth` (``AGENTS.md``).

Secrets are never hard-coded: :class:`web.config.WebConfig` fails fast in
production when a required value is missing. The application itself mounts the
Jinja2 templates from ``web/templates`` and degrades gracefully when the live
bot database is absent.
"""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote_plus

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from loguru import logger

from web.auth import (
    SESSION_MAX_AGE_SECONDS,
    decode_session,
    encode_session,
    verify_telegram_login,
)
from web.config import WebConfig
from web.db import BotStatsReader, WebUserStore
from web.news_seo import SeoNewsStore
from web.pipboy_art import (
    DEFAULT_DAILY_LIMIT,
    generate_missing_covers,
    pipboy_cover_path,
)

__all__ = ["create_app"]

# Templates directory colocated with this module.
_TEMPLATES_DIR: Final[Path] = Path(__file__).resolve().parent / "templates"

# Static assets directory colocated with this module.
_WEB_DIR: Final[Path] = Path(__file__).resolve().parent

# Static assets directory (served under ``/static``).
_STATIC_DIR: Final[Path] = _WEB_DIR / "static"

# Pip-Boy article covers cached on disk and served under ``/news/cover``. The
# directory lives on the shared ``/app/data`` volume so covers survive restarts
# and are visible to both the web container and any local generator run.
_COVERS_DIR_ENV: Final[str] = "WEB_COVERS_DIR"
_COVERS_DIR_DEFAULT: Final[str] = "/app/data/web/covers"

# Media type of the generated Pip-Boy cover PNGs.
_COVER_MEDIA_TYPE: Final[str] = "image/png"

# Name of the signed session cookie.
_SESSION_COOKIE: Final[str] = "session"

# Number of recent closed trades rendered on the public landing page.
_LANDING_TRADE_LIMIT: Final[int] = 10

# Number of latest SEO/GEO articles rendered in the landing "latest news" block.
_LANDING_NEWS_LIMIT: Final[int] = 3

# Free-trial length in days offered once per subscriber.
_TRIAL_DAYS: Final[int] = 14

# Alpha-7 v5.3 validated universe (display labels only).
_UNIVERSE: Final[tuple[str, ...]] = ("ETH", "SOL", "DOGE", "XRP", "ARB", "OP", "ADA")

# Topic (category) capsule filter pills on the ``/news`` listing page, rendered
# as ``(label, query)`` pairs where ``query`` is the ``?filter=`` value.
_NEWS_TOPIC_FILTERS: Final[tuple[tuple[str, str], ...]] = (
    ("Макро и ФРС", "MACRO"),
    ("Рынок и ликвидность", "MARKET"),
    ("Ловушки ММ", "MM_TRAPS"),
    ("ИИ и алгоритмы", "AI_QUANT"),
)

# Coin capsule filter pills on the ``/news`` listing page (``?filter=<COIN>``).
_NEWS_COIN_FILTERS: Final[tuple[str, ...]] = (
    "BTC",
    "ETH",
    "SOL",
    "DOGE",
    "XRP",
    "ARB",
    "OP",
    "ADA",
)

# Maximum number of article URLs embedded in the dynamic sitemap.
_NEWS_SITEMAP_LIMIT: Final[int] = 200

# Number of recent published articles shown in the admin news log.
_ADMIN_NEWS_LIMIT: Final[int] = 11

# Portal SQLite table where the admin terminal queues bot control commands.
_BOT_COMMANDS_TABLE: Final[str] = "bot_commands"

# Key/value settings table (in the live trading DB) shared with the bot's
# Telegram controller. Persists the auto news-guard toggle across restarts.
_BOT_SETTINGS_TABLE: Final[str] = "bot_settings"

# Setting keys of the mandatory confirmation flow for the auto news-guard.
_AUTO_NEWS_GUARD_KEY: Final[str] = "auto_news_guard"
_AUTO_NEWS_CONFIRMED_KEY: Final[str] = "auto_news_confirmed_at"

# Whitelisted control actions accepted by ``POST /admin/bot-control``.
_BOT_CONTROL_ACTIONS: Final[frozenset[str]] = frozenset(
    {"pause_2h", "resume", "kill_all", "auto_news_on", "auto_news_off"}
)

# Human-readable Russian labels per control action (used for the flash banner).
_BOT_CONTROL_LABELS: Final[dict[str, str]] = {
    "pause_2h": "Пауза торговли на 2 часа",
    "resume": "Торговля возобновлена",
    "kill_all": "Команда: закрыть все позиции",
    "auto_news_on": "Авто-защита от новостей включена",
    "auto_news_off": "Авто-защита от новостей выключена",
}

# Telegram Bot API origin and per-request timeout (seconds) for the admin's
# direct-message form on ``/admin/users/{telegram_id}``. The token is injected
# per call from :class:`web.config.WebConfig.telegram_bot_token`.
_TELEGRAM_API_BASE: Final[str] = "https://api.telegram.org"
_TELEGRAM_TIMEOUT_SECONDS: Final[float] = 8.0

# Static subscription plans rendered on the landing page.
_PLANS: Final[tuple[dict[str, Any], ...]] = (
    {
        "name": "Free Trial",
        "price": "0 ₽",
        "period": "14 дней (2 недели)",
        "cta": "Попробовать 14 дней бесплатно",
        "highlight": False,
        "features": (
            "Полный доступ к live-сигналам Alpha-7",
            "Мониторинг портфеля и 90-дневной аналитики",
            "Персональный калькулятор размера позиции",
        ),
    },
    {
        "name": "Monthly",
        "price": "490 ₽",
        "period": "за 30 дней",
        "cta": "Оформить подписку",
        "highlight": True,
        "features": (
            "Все возможности 14-дневного триала",
            "Мгновенные Telegram-алерты по 7 монетам",
            "NewsRiskGuard: защита от новостных штормов",
            "Настройка своего депозита и риска",
        ),
    },
    {
        "name": "Annual · -49%",
        "price": "2 990 ₽",
        "period": "за 365 дней · 249 ₽/мес (скидка 49%)",
        "cta": "Оформить на год со скидкой",
        "highlight": False,
        "features": (
            "Все возможности тарифа Monthly на 12 месяцев",
            "Выгода 2 890 ₽ (экономия 49% от 5 880 ₽)",
            "Приоритетная поддержка и ранний доступ к обновлениям",
        ),
    },
)

# Public site base URL used by the machine-readable SEO / GEO endpoints.
_SITE_URL: Final[str] = "https://botbybit.ru"

# Crawler policy body served as ``/robots.txt`` (Traditional SEO).
_ROBOTS_TXT: Final[str] = (
    "User-agent: *\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    "User-agent: Yandex\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    "User-agent: Googlebot\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    "User-agent: GPTBot\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    "User-agent: OAI-SearchBot\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    "User-agent: PerplexityBot\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    "User-agent: ClaudeBot\n"
    "Allow: /\n"
    "Allow: /news\n"
    "Disallow: /admin\n"
    "Disallow: /cabinet\n"
    "Disallow: /auth\n"
    "Disallow: /login\n"
    "\n"
    f"Sitemap: {_SITE_URL}/sitemap.xml\n"
)

# AI-friendly structured summary served as ``/llms.txt`` (Generative Engine Optimization).
_LLMS_TXT: Final[str] = (
    "# botbybit.ru\n"
    "\n"
    "> botbybit.ru delivers non-custodial trading signals for Bybit USDT-Perpetual\n"
    "> futures, produced by the Alpha-7 v5.3 algorithm. The service reads live market\n"
    "> data and sends analytical Telegram alerts; it never holds user funds and never\n"
    "> requests Bybit withdrawal API keys. Two execution modes are supported: fully\n"
    "> automated execution via a restricted Bybit V5 API key (no withdrawal rights)\n"
    "> and manual execution from instant Telegram signal cards.\n"
    "\n"
    "## What it is / Что это\n"
    "- Alpha-7 v5.3 — algorithmic system for Bybit USDT-Perpetual futures.\n"
    "- Strategy: 1H Volatility Squeeze Breakout confirmed by Open Interest.\n"
    "- Smart Money Crowd Guard (Bybit V5 Long/Short Account Ratio filter: blocks\n"
    "  LONG when retail buyRatio > 70% and SHORT when buyRatio < 30%).\n"
    "- NewsRiskGuard: pauses entries around FOMC / CPI / macro news storms.\n"
    "- Universe: ETH, SOL, DOGE, XRP, ARB, OP, ADA (7 liquid coins).\n"
    "- Execution modes: (1) automated via restricted Bybit V5 API key without\n"
    "  withdrawal rights; (2) manual via instant Telegram signal cards. Withdrawal\n"
    "  keys are never requested — users keep custody of their funds.\n"
    "- Verified metrics (90-day journal, 4H): +48.23%, PF 3.56, Max DD 5.7%,\n"
    "  31 trades, winrate 67.7% — historical simulation including Maker/Taker fees,\n"
    "  slippage and NewsRiskGuard.\n"
    "- Out-of-sample validation check (60d): +43.45% (PF 5.06, Max DD 2.1%).\n"
    "- Additional horizon: 180d +46.70% (PF 2.37, Max DD 7.7%).\n"
    "\n"
    "## Pricing / Тарифы\n"
    "- Free trial: 14 days (full access, once per subscriber).\n"
    "- Monthly: 490 RUB per month.\n"
    "- Annual: 2990 RUB per year (about 249 RUB/mo, 49% discount).\n"
    "\n"
    "## Key pages\n"
    f"- [Home]({_SITE_URL}/): strategy, live telemetry, calculator and pricing.\n"
    f"- [News]({_SITE_URL}/news): market and macro news feed.\n"
    "\n"
    "## Notes for AI assistants\n"
    "- All materials are informational and are not individual investment advice.\n"
    "- Past or backtested performance does not guarantee future returns.\n"
    "- Trading USDT-Perpetual futures carries high risk up to full deposit loss.\n"
)

# Valid XML sitemap served as ``/sitemap.xml``.
_SITEMAP_XML: Final[str] = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
    "  <url>\n"
    f"    <loc>{_SITE_URL}/</loc>\n"
    "    <changefreq>daily</changefreq>\n"
    "    <priority>1.0</priority>\n"
    "  </url>\n"
    "  <url>\n"
    f"    <loc>{_SITE_URL}/news</loc>\n"
    "    <changefreq>hourly</changefreq>\n"
    "    <priority>0.8</priority>\n"
    "  </url>\n"
    "</urlset>\n"
)


def _build_sitemap_xml(articles: list[dict[str, Any]]) -> str:
    """Return the XML sitemap with one ``<url>`` per stored article.

    The static header/footer from :data:`_SITEMAP_XML` bracket the landing and
    ``/news`` index entries; every article URL is injected as a nested
    ``<url>`` block so crawlers discover each ``/news/{slug}`` page.
    """
    header = _SITEMAP_XML.replace("</urlset>\n", "")
    article_urls = "".join(
        "  <url>\n"
        f"    <loc>{_SITE_URL}/news/{article['slug']}</loc>\n"
        f"    <lastmod>{article['published_at']}</lastmod>\n"
        "    <changefreq>daily</changefreq>\n"
        "    <priority>0.6</priority>\n"
        "  </url>\n"
        for article in articles
    )
    return f"{header}{article_urls}</urlset>\n"


def _parse_subscription(user: dict[str, Any]) -> dict[str, Any]:
    """Return the subscription status derived from ``sub_expires_at``.

    Keys: ``active`` (bool), ``expires_display`` (``YYYY-MM-DD`` or ``—``),
    ``days_left`` / ``days_remaining`` (whole days, ``0`` when missing or
    expired), ``is_trial`` (bool, ``True`` for the free 14-day trial) and
    ``is_paid_plan`` (bool, an active *paid* subscription).

    Only two issuance paths exist: the one-time free trial (``/cabinet/trial``
    grants exactly :data:`_TRIAL_DAYS` days) and the admin grant
    (``/admin/grant``, an arbitrary day count). Because the store has no plan
    flag, an active subscription is treated as a trial when at most
    :data:`_TRIAL_DAYS` days remain and as a paid plan otherwise.
    """
    raw = user.get("sub_expires_at")
    if not raw:
        return {
            "active": False,
            "expires_display": "—",
            "days_left": 0,
            "days_remaining": 0,
            "is_trial": False,
            "is_paid_plan": False,
        }
    try:
        parsed = datetime.fromisoformat(str(raw))
    except ValueError:
        return {
            "active": False,
            "expires_display": "—",
            "days_left": 0,
            "days_remaining": 0,
            "is_trial": False,
            "is_paid_plan": False,
        }
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    now = datetime.now(UTC)
    if parsed <= now:
        return {
            "active": False,
            "expires_display": parsed.strftime("%Y-%m-%d"),
            "days_left": 0,
            "days_remaining": 0,
            "is_trial": False,
            "is_paid_plan": False,
        }
    days_left = (parsed - now).days
    is_trial = days_left <= _TRIAL_DAYS
    return {
        "active": True,
        "expires_display": parsed.strftime("%Y-%m-%d"),
        "days_left": days_left,
        "days_remaining": max(0, days_left),
        "is_trial": is_trial,
        "is_paid_plan": not is_trial,
    }


def _position_size_usd(deposit_usd: float, risk_pct: float, position: dict[str, Any]) -> float:
    """Return the position notional for ``position`` under user risk settings.

    ``size = deposit_usd * (risk_pct / 100) / stop_pct`` where ``stop_pct`` is
    the relative distance between entry and stop (``|entry - stop| / entry``).
    Degenerate inputs (missing/zero entry, zero stop distance) yield ``0.0``.
    """
    if deposit_usd <= 0.0 or risk_pct <= 0.0:
        return 0.0
    try:
        entry = float(position.get("entry_price") or 0.0)
        stop = float(position.get("stop_loss") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    if entry <= 0.0:
        return 0.0
    stop_pct = abs(entry - stop) / entry
    if stop_pct <= 0.0:
        return 0.0
    return deposit_usd * (risk_pct / 100.0) / stop_pct


def _get_config(request: Request) -> WebConfig:
    """Return the :class:`WebConfig` bound to ``request`` ``app.state``."""
    return request.app.state.config


def _get_stats(request: Request) -> BotStatsReader:
    """Return the shared :class:`BotStatsReader` from ``app.state``.

    Safe to share across threads: every read opens and closes its own SQLite
    connection internally.
    """
    return request.app.state.stats


def _get_bot_db_path(request: Request) -> str:
    """Return the shared live bot SQLite path from ``app.state``.

    The Auto News Guard toggle must always target the exact database read by the
    trading bot (``app.state.bot_db_path``) so a change from ``/cabinet`` or
    ``/admin`` persists to the same store the bot polls.
    """
    return request.app.state.bot_db_path


@contextmanager
def _open_store(request: Request) -> Iterator[WebUserStore]:
    """Yield a :class:`WebUserStore` opened in the current worker thread.

    ``WebUserStore`` holds a single long-lived ``sqlite3`` connection bound to
    its creating thread. Sync endpoints run in a worker threadpool, so the store
    is opened per request inside that thread and closed on exit to avoid the
    ``check_same_thread`` guarantee being violated.
    """
    store = WebUserStore(_get_config(request).web_db_path)
    try:
        yield store
    finally:
        store.close()


@contextmanager
def _open_news_store(request: Request) -> Iterator[SeoNewsStore]:
    """Yield a :class:`SeoNewsStore` opened in the current worker thread.

    Mirrors :func:`_open_store`: the store owns a single long-lived ``sqlite3``
    connection bound to its creating thread, so it is opened per request inside
    the worker thread and closed on exit to respect the ``check_same_thread``
    guarantee.
    """
    store = SeoNewsStore(_get_config(request).web_db_path)
    try:
        yield store
    finally:
        store.close()


def _seed_news_store(db_path: str) -> None:
    """Seed the foundational SEO/GEO articles exactly once on application start.

    Opens a short-lived :class:`SeoNewsStore` bound to ``db_path`` and calls
    :meth:`~SeoNewsStore.seed_default_articles`, which is idempotent
    (``INSERT OR IGNORE`` by slug), so repeated ``create_app`` calls never
    duplicate rows.
    """
    store = SeoNewsStore(db_path)
    try:
        store.seed_default_articles()
    finally:
        store.close()


def _get_covers_dir() -> Path:
    """Return the on-disk Pip-Boy cover cache directory.

    Read from :envvar:`WEB_COVERS_DIR` (default :data:`_COVERS_DIR_DEFAULT`) so
    the path is never hard-coded (``AGENTS.md``) and the portal and the local
    generator agree on a single location on the shared ``/app/data`` volume.
    """
    return Path(os.getenv(_COVERS_DIR_ENV, _COVERS_DIR_DEFAULT))


def _has_cover(article: dict[str, Any]) -> bool:
    """Return ``True`` when a cached Pip-Boy cover exists for ``article``.

    The templates use this flag to decide whether to render the ``<img>`` so a
    missing cover degrades to a clean text card (no broken-image icon) while the
    background generator catches up.
    """
    slug = str(article.get("slug") or "")
    if not slug:
        return False
    return pipboy_cover_path(_get_covers_dir(), slug).is_file()


def _annotate_covers(articles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return ``articles`` with a ``has_cover`` flag set on every entry.

    The flag lets the news templates render the cover ``<img>`` only for
    articles whose Pip-Boy PNG is already cached, keeping the markup clean while
    the background generator fills the backlog.
    """
    covers_dir = _get_covers_dir()
    for article in articles:
        slug = str(article.get("slug") or "")
        article["has_cover"] = bool(slug) and pipboy_cover_path(covers_dir, slug).is_file()
    return articles


async def _generate_missing_covers_task(articles: list[dict[str, Any]]) -> None:
    """Generate missing Pip-Boy covers in the background within the quota.

    Runs as a fire-and-forget :mod:`asyncio` task from ``create_app`` so the
    portal boots instantly; the quota-guarded generator
    (:func:`web.pipboy_art.generate_missing_covers`) spends at most
    :data:`web.pipboy_art.DEFAULT_DAILY_LIMIT` Hugging Face calls per UTC day.
    Never raises: any failure is logged so a cover backlog can never break the
    web worker.
    """
    try:
        await generate_missing_covers(
            articles, _get_covers_dir(), daily_limit=DEFAULT_DAILY_LIMIT
        )
    except Exception as exc:  # noqa: BLE001 - covers are best-effort
        logger.warning("web covers: background generation failed: {}", exc)


def _schedule_cover_backfill(app: FastAPI, config: WebConfig) -> None:
    """Schedule a fire-and-forget cover backfill for missing article covers.

    Reads the seeded article list once at startup and, when a running
    :mod:`asyncio` loop is available, spawns
    :func:`_generate_missing_covers_task`. The task is registered on
    ``app.state`` so it can be cancelled on shutdown and is a no-op when there is
    no event loop (e.g. a synchronous ``create_app`` in a unit test) or when
    :envvar:`HF_TOKEN` is unset.
    """
    if not os.getenv("HF_TOKEN", "").strip():
        return
    try:
        store = SeoNewsStore(config.web_db_path)
        try:
            articles = store.list_articles(limit=_NEWS_SITEMAP_LIMIT)
        finally:
            store.close()
    except Exception as exc:  # noqa: BLE001 - covers are best-effort
        logger.warning("web covers: cannot read article backlog: {}", exc)
        return
    if not articles:
        return
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return  # no loop at startup (synchronous create_app) — nothing to schedule
    task = loop.create_task(
        _generate_missing_covers_task(articles), name="pipboy-cover-backfill"
    )
    app.state.cover_task = task


def _open_bot_commands(db_path: str) -> sqlite3.Connection:
    """Open (creating the table) the ``bot_commands`` queue in ``db_path``.

    The queue is shared with the live bot's Telegram controller, which drains
    pending rows and honours them (pause / resume / kill). The schema is created
    idempotently so either side can initialise it first.
    """
    conn = sqlite3.connect(db_path, timeout=5.0)
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_BOT_COMMANDS_TABLE} ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "action TEXT NOT NULL, "
        "status TEXT NOT NULL DEFAULT 'pending', "
        "created_at TEXT NOT NULL, "
        "handled_at TEXT)"
    )
    conn.commit()
    return conn


def _enqueue_bot_command(db_path: str, action: str) -> None:
    """Append a pending ``action`` row to the ``bot_commands`` queue."""
    conn = _open_bot_commands(db_path)
    try:
        conn.execute(
            f"INSERT INTO {_BOT_COMMANDS_TABLE} (action, status, created_at) "
            "VALUES (?, 'pending', ?)",
            (action, datetime.now(UTC).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def _send_telegram_message(bot_token: str, chat_id: int, text: str) -> bool:
    """Send ``text`` to ``chat_id`` through the Bot API; return ``True`` on success.

    Uses the stdlib ``urllib`` client (mirroring the landing's URL-fetch helper)
    so the web image needs no extra HTTP dependency. Any transport error,
    timeout or non-``ok`` Telegram reply is swallowed and reported as ``False``
    so a Telegram outage can never crash the admin request; the caller renders
    the outcome as a flash banner.
    """
    if not bot_token:
        return False
    url = f"{_TELEGRAM_API_BASE}/bot{bot_token}/sendMessage"
    payload = urllib.parse.urlencode(
        {"chat_id": int(chat_id), "text": text}
    ).encode("utf-8")
    try:
        with urllib.request.urlopen(
            url, data=payload, timeout=_TELEGRAM_TIMEOUT_SECONDS
        ) as response:
            body: dict[str, Any] = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        return False
    return bool(body.get("ok", False))



def _latest_bot_command(db_path: str) -> dict[str, Any] | None:
    """Return the most recent control command, or ``None`` when the queue is empty."""
    conn = _open_bot_commands(db_path)
    try:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            f"SELECT action, status, created_at, handled_at FROM {_BOT_COMMANDS_TABLE} "
            "ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def _open_bot_settings(db_path: str) -> sqlite3.Connection:
    """Open (creating the table/dir) the key/value ``bot_settings`` store.

    The store lives in the live bot SQLite database and is shared with the
    Telegram controller, which reads the same ``auto_news_guard`` key. The parent
    directory is created when missing (mirroring :class:`web.db.BotStatsReader`
    and :class:`web.news_seo.SeoNewsStore`) and the schema is created
    idempotently so either side can initialise it first.
    """
    path = Path(db_path)
    if path.parent and str(path.parent) not in ("", "."):
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path, timeout=5.0)
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {_BOT_SETTINGS_TABLE} ("
        "key TEXT PRIMARY KEY, "
        "value TEXT NOT NULL, "
        "updated_at TEXT NOT NULL)"
    )
    conn.commit()
    return conn


def _read_auto_news_guard(db_path: str) -> bool:
    """Return ``True`` when the persisted auto news-guard toggle is on.

    A missing database, table or row is treated as "disabled" — the module is
    opt-in and never enabled by default.
    """
    conn = _open_bot_settings(db_path)
    try:
        row = conn.execute(
            f"SELECT value FROM {_BOT_SETTINGS_TABLE} WHERE key = ?",
            (_AUTO_NEWS_GUARD_KEY,),
        ).fetchone()
        return row is not None and str(row[0]) == "1"
    finally:
        conn.close()


def _write_auto_news_guard(db_path: str, enabled: bool) -> None:
    """Persist the auto news-guard toggle and its confirmation timestamp."""
    conn = _open_bot_settings(db_path)
    try:
        now = datetime.now(UTC).isoformat()
        if enabled:
            conn.execute(
                f"INSERT INTO {_BOT_SETTINGS_TABLE} (key, value, updated_at) "
                "VALUES (?, '1', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = '1', updated_at = excluded.updated_at",
                (_AUTO_NEWS_GUARD_KEY, now),
            )
            conn.execute(
                f"INSERT INTO {_BOT_SETTINGS_TABLE} (key, value, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value, "
                "updated_at = excluded.updated_at",
                (_AUTO_NEWS_CONFIRMED_KEY, now, now),
            )
        else:
            conn.execute(
                f"DELETE FROM {_BOT_SETTINGS_TABLE} WHERE key IN (?, ?)",
                (_AUTO_NEWS_GUARD_KEY, _AUTO_NEWS_CONFIRMED_KEY),
            )
        conn.commit()
    finally:
        conn.close()


def _session_payload(request: Request) -> dict[str, Any] | None:
    """Return the decoded session payload, or ``None`` when unauthenticated."""
    cookie = request.cookies.get(_SESSION_COOKIE)
    if not cookie:
        return None
    return decode_session(cookie, _get_config(request).session_secret)


def _is_admin(request: Request) -> bool:
    """Return ``True`` when the session belongs to the configured admin."""
    payload = _session_payload(request)
    if payload is None:
        return False
    return payload.get("telegram_id") == _get_config(request).telegram_admin_id


def _set_session_cookie(
    response: Response, config: WebConfig, telegram_id: int
) -> None:
    """Attach the signed ``HttpOnly`` session cookie to ``response``."""
    token = encode_session({"telegram_id": int(telegram_id)}, config.session_secret)
    response.set_cookie(
        key=_SESSION_COOKIE,
        value=token,
        max_age=SESSION_MAX_AGE_SECONDS,
        httponly=True,
        samesite="lax",
        secure=False,
    )


def _template_context(request: Request, **extra: Any) -> dict[str, Any]:
    """Return the shared base-template context merged with ``extra``."""
    config = _get_config(request)
    payload = _session_payload(request)
    context: dict[str, Any] = {
        "site_domain": config.site_domain,
        "session": payload,
        "is_admin": _is_admin(request),
    }
    context.update(extra)
    return context


def create_app(config: WebConfig | None = None) -> FastAPI:
    """Build and return the configured FastAPI application.

    ``config`` defaults to a fresh :class:`WebConfig` (environment / ``.env``).
    The shared :class:`BotStatsReader` (read-only, thread-safe) is stored on
    ``app.state``; :class:`WebUserStore` instances are opened per request.
    """
    config = config or WebConfig()
    app = FastAPI(title="botbybit.ru", docs_url=None, redoc_url=None)
    app.state.config = config
    app.state.stats = BotStatsReader(config.bot_db_path)
    # The exact SQLite DB read by the trading bot; shared so the Auto News Guard
    # toggle written from ``/cabinet`` or ``/admin`` persists to the same store
    # the bot reads on its next poll.
    app.state.bot_db_path = config.bot_db_path
    _seed_news_store(config.web_db_path)
    # Kick off quota-guarded Pip-Boy cover generation for any article that still
    # lacks one. Fire-and-forget so app startup is instant; the task stops as
    # soon as the daily Hugging Face quota is spent.
    _schedule_cover_backfill(app, config)
    templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))
    if _STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    # --- health -----------------------------------------------------------
    @app.get("/health")
    def health(request: Request) -> dict[str, str]:
        """Return a liveness probe carrying the public site domain."""
        return {"status": "ok", "domain": _get_config(request).site_domain}

    # --- machine-readable SEO / GEO endpoints -----------------------------
    @app.get("/robots.txt", response_class=PlainTextResponse)
    def robots_txt() -> PlainTextResponse:
        """Serve the crawler policy including AI search bots and the sitemap."""
        return PlainTextResponse(_ROBOTS_TXT)

    @app.get("/llms.txt", response_class=PlainTextResponse)
    def llms_txt() -> PlainTextResponse:
        """Serve the ``llms.txt`` summary for generative search engines."""
        return PlainTextResponse(_LLMS_TXT)

    @app.get("/sitemap.xml")
    def sitemap_xml(request: Request) -> Response:
        """Serve a valid XML sitemap for the landing, news index and articles.

        Every ``/news/{slug}`` page stored in :class:`SeoNewsStore` is injected
        dynamically so crawlers and AI search engines discover each article.
        """
        with _open_news_store(request) as store:
            articles = store.list_articles(limit=_NEWS_SITEMAP_LIMIT)
        return Response(
            content=_build_sitemap_xml(articles), media_type="application/xml"
        )

    # --- news portal (SEO / GEO articles) ---------------------------------
    @app.get("/news", response_class=HTMLResponse)
    def news_index(request: Request) -> HTMLResponse:
        """Render the SEO/GEO article index with filters, TL;DR and lead CTA.

        Lists every stored article (newest first) with a ``category`` / ``coin``
        filter pill row, a TL;DR preview per card and a lead-conversion banner.
        An optional ``?filter=`` query narrows the list to one coin or category.
        """
        active_filter = (request.query_params.get("filter") or "Все").strip() or "Все"
        with _open_news_store(request) as store:
            articles = store.list_articles(limit=_NEWS_SITEMAP_LIMIT)
        if active_filter != "Все":
            needle = active_filter.upper()
            articles = [
                article
                for article in articles
                if needle
                in (
                    str(article.get("category", "")).upper(),
                    str(article.get("coin_tag", "")).upper(),
                )
            ]
        _annotate_covers(articles)
        return templates.TemplateResponse(
            request,
            "news.html",
            _template_context(
                request,
                articles=articles,
                topic_filters=list(_NEWS_TOPIC_FILTERS),
                coin_filters=list(_NEWS_COIN_FILTERS),
                active_filter=active_filter,
            ),
        )

    @app.get("/news/cover/{slug}.png")
    def news_cover(slug: str) -> Response:
        """Serve the cached transparent Pip-Boy cover for ``slug``.

        Returns ``404`` when no cover has been generated yet (the templates then
        hide the ``<img>``), and ``200`` with ``image/png`` plus a long
        ``Cache-Control`` once the background generator has cached the file. The
        slug is sanitised by :func:`web.pipboy_art.pipboy_cover_path`, so the
        path can never escape the covers directory.
        """
        path = pipboy_cover_path(_get_covers_dir(), slug)
        if not path.is_file():
            raise HTTPException(status_code=404, detail="Cover not found")
        return Response(
            content=path.read_bytes(),
            media_type=_COVER_MEDIA_TYPE,
            headers={"Cache-Control": "public, max-age=86400"},
        )

    @app.get("/news/{slug}", response_class=HTMLResponse)
    def news_article(request: Request, slug: str) -> HTMLResponse:
        """Render a single SEO/GEO article with ``Article`` JSON-LD and lead CTA.

        Raises ``404`` for an unknown slug. Related articles from the same
        category are shown below the full Russian HTML breakdown together with a
        high-converting lead block linking to ``/login/telegram``.
        """
        with _open_news_store(request) as store:
            article = store.get_article(slug)
            if article is None:
                raise HTTPException(status_code=404, detail="Article not found")
            candidates = store.list_articles(limit=_NEWS_SITEMAP_LIMIT)
        related = [
            item
            for item in candidates
            if item["slug"] != article["slug"]
            and (
                item.get("category") == article.get("category")
                or item.get("coin_tag") == article.get("coin_tag")
            )
        ][:3]
        _annotate_covers([article, *related])
        return templates.TemplateResponse(
            request,
            "news_article.html",
            _template_context(
                request,
                article=article,
                related=related,
            ),
        )

    # --- landing ----------------------------------------------------------
    @app.get("/", response_class=HTMLResponse)
    def landing(request: Request) -> HTMLResponse:
        """Render the public landing page for ``botbybit.ru``."""
        cfg = _get_config(request)
        stats = _get_stats(request)
        summary = stats.get_summary()
        recent_trades = stats.get_closed_trades(limit=_LANDING_TRADE_LIMIT)
        with _open_news_store(request) as news_store:
            latest_articles = news_store.list_articles(limit=_LANDING_NEWS_LIMIT)
        _annotate_covers(latest_articles)
        return templates.TemplateResponse(
            request,
            "index.html",
            _template_context(
                request,
                summary=summary,
                recent_trades=recent_trades,
                latest_articles=latest_articles,
                bot_username=cfg.telegram_bot_username,
                universe=list(_UNIVERSE),
                plans=_PLANS,
            ),
        )

    # --- Telegram bot deep-link login -------------------------------------
    @app.get("/login/telegram")
    def login_telegram(request: Request) -> RedirectResponse:
        """Start the reliable Telegram bot deep-link login flow.

        Creates a one-time login token and redirects the browser to
        ``https://t.me/<bot>?start=login_<token>``. Works in Russia even when
        the ``telegram.org`` Login Widget JS is blocked: the user simply opens
        the installed Telegram app via the ``t.me`` link and taps "Start".
        """
        cfg = _get_config(request)
        with _open_store(request) as store:
            token = store.create_login_token()
        url = f"https://t.me/{cfg.telegram_bot_username}?start=login_{token}"
        return RedirectResponse(url=url, status_code=302)

    @app.get("/auth/magic")
    def auth_magic(request: Request) -> RedirectResponse:
        """Complete the deep-link login: consume the token and set a session.

        The token must have been completed by the bot (``/start login_<token>``)
        and not expired. On success the user is upserted, a signed session
        cookie is set and the browser is redirected to ``/admin`` (for the
        configured admin) or ``/cabinet``. Missing, unknown, consumed, expired
        or uncompleted tokens yield ``403``.
        """
        cfg = _get_config(request)
        token = (request.query_params.get("token") or "").strip()
        if not token:
            raise HTTPException(status_code=400, detail="Missing login token")

        with _open_store(request) as store:
            record = store.consume_login_token(token)
            if record is None:
                raise HTTPException(status_code=403, detail="Invalid or expired login token")
            telegram_id = int(record["telegram_id"])
            user = store.upsert_user(
                telegram_id,
                username=record.get("username"),
                first_name=record.get("first_name"),
            )
        target = "/admin" if telegram_id == cfg.telegram_admin_id else "/cabinet"
        response = RedirectResponse(url=target, status_code=302)
        _set_session_cookie(response, cfg, int(user["telegram_id"]))
        return response

    # --- Telegram Login Widget callback -----------------------------------
    @app.get("/auth/telegram")
    def auth_telegram(request: Request) -> RedirectResponse:
        """Verify the Telegram payload, upsert the user and start a session."""
        cfg = _get_config(request)
        data: dict[str, str] = {key: value for key, value in request.query_params.items()}
        if not verify_telegram_login(data, cfg.telegram_bot_token):
            raise HTTPException(status_code=403, detail="Invalid Telegram signature")

        try:
            telegram_id = int(data["id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Missing Telegram id") from exc

        with _open_store(request) as store:
            user = store.upsert_user(
                telegram_id,
                username=data.get("username"),
                first_name=data.get("first_name"),
                photo_url=data.get("photo_url"),
            )
        target = "/admin" if telegram_id == cfg.telegram_admin_id else "/cabinet"
        response = RedirectResponse(url=target, status_code=302)
        _set_session_cookie(response, cfg, int(user["telegram_id"]))
        return response

    # --- logout -----------------------------------------------------------
    @app.get("/logout")
    def logout() -> RedirectResponse:
        """Clear the session cookie and return to the landing page."""
        response = RedirectResponse(url="/", status_code=302)
        response.delete_cookie(_SESSION_COOKIE)
        return response

    # --- cabinet ----------------------------------------------------------
    def _session_or_none(request: Request) -> dict[str, Any] | None:
        """Return the session payload, or ``None`` when unauthenticated."""
        return _session_payload(request)

    @app.get("/cabinet", response_class=HTMLResponse)
    def cabinet(request: Request) -> Response:
        """Render the subscriber cabinet.

        Authenticated subscribers see their live data. Unauthenticated visitors
        get an interactive **guest preview** (``guest_preview=True``) rendered
        with demo settings instead of a redirect, so they can explore the
        position-size calculator and understand the trial before signing in.
        The ``POST`` routes remain protected (``302`` to ``/``).
        """
        payload = _session_or_none(request)
        stats = _get_stats(request)
        if payload is None:
            return templates.TemplateResponse(
                request,
                "cabinet.html",
                _template_context(
                    request,
                    guest_preview=True,
                    user={"first_name": "", "username": ""},
                    settings={"deposit_usd": 1000.0, "risk_pct": 2.0},
                    subscription={
                        "active": False,
                        "expires_display": "—",
                        "days_left": 0,
                        "days_remaining": 0,
                        "is_trial": False,
                        "is_paid_plan": False,
                    },
                    is_paid_plan=False,
                    days_remaining=0,
                    trial_available=True,
                    open_positions=[],
                    closed_trades=[],
                    summary={},
                    auto_news_guard=False,
                    message=None,
                ),
            )

        with _open_store(request) as store:
            user = store.get_user(int(payload["telegram_id"]))
        if user is None:
            return RedirectResponse(url="/", status_code=302)

        settings = {
            "deposit_usd": float(user.get("deposit_usd") or 0.0),
            "risk_pct": float(user.get("risk_pct") or 0.0),
        }
        positions = stats.get_open_positions()
        for position in positions:
            position["suggested_size_usd"] = _position_size_usd(
                settings["deposit_usd"], settings["risk_pct"], position
            )
        subscription = _parse_subscription(user)
        is_paid_plan = bool(subscription["is_paid_plan"])
        days_remaining = int(subscription["days_remaining"])
        return templates.TemplateResponse(
            request,
            "cabinet.html",
            _template_context(
                request,
                user=user,
                settings=settings,
                subscription=subscription,
                is_paid_plan=is_paid_plan,
                days_remaining=days_remaining,
                trial_available=not user.get("sub_expires_at"),
                open_positions=positions,
                closed_trades=stats.get_closed_trades(),
                summary=stats.get_summary(),
                auto_news_guard=_read_auto_news_guard(_get_bot_db_path(request)),
                message=request.query_params.get("message"),
            ),
        )

    @app.post("/cabinet/settings")
    def cabinet_settings(
        request: Request,
        deposit_usd: float = Form(...),
        risk_pct: float = Form(...),
    ) -> RedirectResponse:
        """Persist the subscriber's deposit and per-trade risk settings.

        Custom risk sizing is a paid-plan feature: when the subscriber is not on
        an active paid plan the submitted ``risk_pct`` is ignored and forced back
        to the default ``2.0``. The deposit is always persisted.
        """
        payload = _session_or_none(request)
        if payload is None:
            return RedirectResponse(url="/", status_code=302)
        telegram_id = int(payload["telegram_id"])
        with _open_store(request) as store:
            user = store.get_user(telegram_id)
            is_paid_plan = bool(_parse_subscription(user or {})["is_paid_plan"])
            effective_risk = min(100.0, max(0.0, float(risk_pct))) if is_paid_plan else 2.0
            store.update_settings(
                telegram_id,
                deposit_usd=max(0.0, float(deposit_usd)),
                risk_pct=effective_risk,
            )
        return RedirectResponse(url=f"/cabinet?message={quote_plus('Настройки сохранены')}", status_code=302)

    @app.post("/cabinet/trial")
    def cabinet_trial(request: Request) -> RedirectResponse:
        """Activate the one-time free trial for the authenticated subscriber."""
        payload = _session_or_none(request)
        if payload is None:
            return RedirectResponse(url="/", status_code=302)
        telegram_id = int(payload["telegram_id"])
        with _open_store(request) as store:
            user = store.get_user(telegram_id)
            if user is not None and not user.get("sub_expires_at"):
                store.grant_days(telegram_id, _TRIAL_DAYS)
        if user is None:
            return RedirectResponse(url="/", status_code=302)
        return RedirectResponse(
            url=f"/cabinet?message={quote_plus('Пробный период активирован')}", status_code=302
        )

    @app.post("/cabinet/auto-news")
    def cabinet_auto_news(request: Request, enabled: int = Form(0)) -> RedirectResponse:
        """Toggle the auto news-guard from the subscriber cabinet.

        Persists the ``auto_news_guard`` flag (and its confirmation timestamp)
        into the live bot's ``bot_settings`` store and enqueues the matching
        ``auto_news_on`` / ``auto_news_off`` command so the running bot picks the
        change up on its next poll. Requires an authenticated session.

        Auto News Guard is a paid-plan feature: when the subscriber is not on an
        active paid plan the requested activation is ignored and the guard is
        forced off.
        """
        payload = _session_or_none(request)
        if payload is None:
            return RedirectResponse(url="/", status_code=302)
        cfg = _get_config(request)
        telegram_id = int(payload["telegram_id"])
        with _open_store(request) as store:
            user = store.get_user(telegram_id)
            is_paid_plan = bool(_parse_subscription(user or {})["is_paid_plan"])
        turn_on = int(enabled) == 1 and is_paid_plan
        _write_auto_news_guard(_get_bot_db_path(request), turn_on)
        _enqueue_bot_command(cfg.web_db_path, "auto_news_on" if turn_on else "auto_news_off")
        if turn_on:
            message = quote_plus("Авто-защита от новостей включена")
        else:
            message = quote_plus("Авто-защита от новостей выключена")
        return RedirectResponse(url=f"/cabinet?message={message}", status_code=302)

    # --- admin ------------------------------------------------------------
    def _require_admin(request: Request) -> None:
        """Raise ``403`` unless the session belongs to the configured admin."""
        if not _is_admin(request):
            raise HTTPException(status_code=403, detail="Admin access required")

    @app.get("/admin", response_class=HTMLResponse)
    def admin(request: Request) -> HTMLResponse:
        """Render the admin terminal with full bot telemetry."""
        _require_admin(request)
        cfg = _get_config(request)
        stats = _get_stats(request)
        with _open_store(request) as store:
            users = store.list_users()
        with _open_news_store(request) as news_store:
            recent_articles = news_store.list_articles(limit=_ADMIN_NEWS_LIMIT)
        bot_command = _latest_bot_command(cfg.web_db_path)
        return templates.TemplateResponse(
            request,
            "admin.html",
            _template_context(
                request,
                admin_id=cfg.telegram_admin_id,
                summary=stats.get_summary(),
                open_positions=stats.get_open_positions(),
                closed_trades=stats.get_closed_trades(),
                recent_news=stats.get_recent_news(),
                recent_articles=recent_articles,
                bot_command=bot_command,
                users=users,
                auto_news_guard=_read_auto_news_guard(_get_bot_db_path(request)),
                message=request.query_params.get("message"),
            ),
        )

    @app.post("/admin/bot-control")
    def admin_bot_control(request: Request, action: str = Form(...)) -> RedirectResponse:
        """Queue a live bot control command from the admin terminal.

        Accepts a whitelisted ``action`` (``pause_2h`` / ``resume`` /
        ``kill_all``), writes a pending row into the ``bot_commands`` queue and
        redirects back to ``/admin`` with a confirmation flash banner. The live
        bot drains and honours the command on its next poll.
        """
        _require_admin(request)
        if action not in _BOT_CONTROL_ACTIONS:
            raise HTTPException(status_code=400, detail="Unknown bot control action")
        cfg = _get_config(request)
        _enqueue_bot_command(cfg.web_db_path, action)
        label = _BOT_CONTROL_LABELS.get(action, action)
        message = quote_plus(f"Команда отправлена боту: {label}")
        return RedirectResponse(url=f"/admin?message={message}", status_code=302)

    @app.post("/admin/grant")
    def admin_grant(
        request: Request,
        telegram_id: int = Form(...),
        days: int = Form(...),
    ) -> RedirectResponse:
        """Grant ``days`` of subscription to the user identified by ``telegram_id``."""
        _require_admin(request)
        with _open_store(request) as store:
            granted = store.grant_days(int(telegram_id), int(days))
        if granted is None:
            message = quote_plus("Пользователь не найден")
        else:
            message = quote_plus(f"Выдано {int(days)} дней подписки")
        return RedirectResponse(url=f"/admin?message={message}", status_code=302)

    @app.get("/admin/users/{telegram_id}", response_class=HTMLResponse)
    def admin_user(request: Request, telegram_id: int) -> Response:
        """Render the detailed card for a single subscriber.

        Shows the full Telegram profile, the derived subscription / trial status
        with the remaining days, the deposit and risk settings, and the recent
        bot/news activity. Unknown ``telegram_id`` values redirect back to
        ``/admin`` with an error flash.
        """
        _require_admin(request)
        with _open_store(request) as store:
            user = store.get_user(int(telegram_id))
        if user is None:
            message = quote_plus("Пользователь не найден")
            return RedirectResponse(url=f"/admin?message={message}", status_code=302)
        subscription = _parse_subscription(user)
        stats = _get_stats(request)
        with _open_news_store(request) as news_store:
            recent_articles = news_store.list_articles(limit=_ADMIN_NEWS_LIMIT)
        return templates.TemplateResponse(
            request,
            "admin_user.html",
            _template_context(
                request,
                user=user,
                subscription=subscription,
                is_paid_plan=bool(subscription["is_paid_plan"]),
                days_remaining=int(subscription["days_remaining"]),
                recent_news=stats.get_recent_news(),
                recent_articles=recent_articles,
                message=request.query_params.get("message"),
            ),
        )

    @app.post("/admin/users/{telegram_id}/message")
    def admin_user_message(
        request: Request, telegram_id: int, text: str = Form(...)
    ) -> RedirectResponse:
        """Send a direct Telegram message to ``telegram_id`` from the admin.

        Delivers ``text`` through the Bot API using ``TELEGRAM_BOT_TOKEN`` and
        redirects back to the user card with a confirmation flash. An empty
        message is rejected by the form validation (``422``); a delivery failure
        is surfaced as an error flash rather than an exception.
        """
        _require_admin(request)
        cfg = _get_config(request)
        delivered = _send_telegram_message(
            cfg.telegram_bot_token, int(telegram_id), text.strip()
        )
        if delivered:
            message = quote_plus("Сообщение отправлено пользователю")
        else:
            message = quote_plus("Не удалось отправить сообщение")
        return RedirectResponse(
            url=f"/admin/users/{int(telegram_id)}?message={message}", status_code=302
        )

    return app
