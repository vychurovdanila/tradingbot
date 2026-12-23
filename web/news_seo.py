"""SEO/GEO article store for the ``botbybit.ru`` news section.

:class:`SeoNewsStore` owns a SQLite ``seo_articles`` table and provides three
capabilities:

* :meth:`~SeoNewsStore.seed_default_articles` idempotently inserts six
  foundational Russian SEO/GEO articles that target high-intent search queries
  ("торговый бот для фьючерсов Bybit", "стратегия пробоя волатильности
  Volatility Squeeze", ...). Every article ships a crisp ``summary_tldr`` block
  optimised for AI search citations plus a structured Russian HTML body.
* :meth:`~SeoNewsStore.ingest_from_news_alert` turns any live
  :class:`bot.app.notifications.news_guard.NewsRiskGuard` alert into a
  structured market-impact breakdown article with a deterministic URL-safe slug,
  a TL;DR takeaway, a per-coin risk analysis and an explanation of how
  ``Alpha-7 v5.2`` reacts.
* :meth:`~SeoNewsStore.list_articles` / :meth:`~SeoNewsStore.get_article`
  expose the stored rows for the portal templates.

Code, comments and docstrings stay English; all article copy is Russian
(``AGENTS.md``). Only the stdlib :mod:`sqlite3` module is used.
"""

from __future__ import annotations

import hashlib
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

__all__ = ["SeoNewsStore"]

# --- table ----------------------------------------------------------------
_ARTICLES_TABLE: Final[str] = "seo_articles"
_CREATE_ARTICLES_SQL: Final[str] = f"""
CREATE TABLE IF NOT EXISTS {_ARTICLES_TABLE} (
    slug TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    summary_tldr TEXT NOT NULL,
    category TEXT NOT NULL,
    coin_tag TEXT NOT NULL,
    body_html TEXT NOT NULL,
    keywords TEXT NOT NULL,
    published_at TEXT NOT NULL
)
"""

# Columns returned by :meth:`SeoNewsStore.list_articles` and
# :meth:`SeoNewsStore.get_article`.
_ARTICLE_COLUMNS: Final[tuple[str, ...]] = (
    "slug",
    "title",
    "summary_tldr",
    "category",
    "coin_tag",
    "body_html",
    "keywords",
    "published_at",
)

# Default page size for the article listing.
_DEFAULT_ARTICLE_LIMIT: Final[int] = 30

# Portfolio symbols watched by the live bot (:mod:`bot.app.notifications.news_guard`).
_PORTFOLIO_SYMBOLS: Final[tuple[str, ...]] = ("BTC", "ETH", "SOL", "DOGE", "XRP")

# Macro keyword -> Russian risk phrase for the per-coin risk analysis section.
_MACRO_KEYWORDS: Final[dict[str, str]] = {
    "fomc": "решение ФРС по ставке",
    "cpi": "публикация индекса потребительских цен",
    "fed": "комментарии ФРС",
    "inflation": "данные по инфляции",
    "rate": "пересмотр процентной ставки",
}

# Crypto volatility keyword -> Russian catalyst phrase. Keys mirror the English
# words emitted by ``VOLATILITY_KEYWORDS`` in ``news_guard``.
_CRYPTO_KEYWORDS: Final[dict[str, str]] = {
    "hack": "взлом или эксплойт",
    "exploit": "эксплойт уязвимости",
    "sec": "регуляторное давление SEC",
    "lawsuit": "судебное разбирательство",
    "etf": "новость про ETF",
    "ban": "угроза запрета или ограничений",
    "outage": "сбой или остановка торгов",
    "halt": "приостановка работы биржи",
    "liquidation": "каскад ликвидаций",
    "delist": "делистинг инструмента",
    "emergency": "экстренное вмешательство",
}

# Cyrillic -> Latin transliteration table used by :func:`_transliterate`.
_TRANSLIT: Final[dict[str, str]] = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "i", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "h", "ц": "c", "ч": "ch", "ш": "sh", "щ": "sch", "ъ": "",
    "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def _transliterate(value: str) -> str:
    """Return ``value`` with Cyrillic characters mapped to Latin equivalents."""
    return "".join(_TRANSLIT.get(char, char) for char in value)


def _slugify(value: str) -> str:
    """Return a deterministic URL-safe slug for ``value``.

    Latin letters and digits are kept lower-cased; every other character run is
    collapsed to a single hyphen. Cyrillic input is transliterated so alert
    titles always produce a readable slug. When nothing survives the
    transformation a short SHA-256 digest is used so the slug is never empty.
    """
    text = _transliterate(value).lower()
    slug = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    if slug:
        return slug
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]


# ``slug -> (title, summary_tldr, category, coin_tag, keywords, body_html)`` for
# the six foundational Russian SEO/GEO articles.
_DEFAULT_ARTICLES: Final[tuple[tuple[str, str, str, str, str, str, str], ...]] = (
    (
        "torgovyi-bot-fyuchersy-bybit",
        "Торговый бот для фьючерсов Bybit: как работает Alpha-7 v5.2",
        ("Alpha-7 v5.2 — это алгоритмический торговый бот для фьючерсов Bybit, "
        "который торгует портфель BTC, ETH, SOL, DOGE и XRP по стратегиям пробоя "
        "волатильности с жёстким контролем риска на сделку."),
        "Новости",
        "BYBIT",
        ("торговый бот для фьючерсов Bybit, фьючерсный бот Bybit, "
        "алготрейдинг Bybit, автоматическая торговля криптой"),
        ("<h2>Что делает торговый бот для фьючерсов Bybit</h2>"
        "<p>Alpha-7 v5.2 открывает и закрывает позиции на фьючерсах Bybit "
        "автоматически, круглосуточно, без эмоций и ручных ошибок. Портфель "
        "состоит из пяти ликвидных инструментов: BTC, ETH, SOL, DOGE и XRP.</p>"
        "<h3>За счёт чего зарабатывает бот</h3>"
        "<ul>"
        "<li>Отбор только «чистых» пробоев: каждая сделка оценивается строго по "
        "закрытым барам, без заглядывания в будущее.</li>"
        "<li>Риск на сделку фиксирован и настраивается пользователем.</li>"
        "<li>Обязательный учёт комиссии 0.08% за сторону (0.16% круговой) и "
        "проскальзывания в каждом расчёте.</li>"
        "<li>Автоматическая защита депозита от высоковолатильных новостей.</li>"
        "</ul>"
        "<h3>Что видно в подписке</h3>"
        "<p>Вы получаете живые сигналы, историю сделок, текущую доходность и "
        "отдельную ленту аналитики по каждой монете портфеля.</p>"),
    ),
    (
        "strategiya-proboya-volatility-squeeze",
        "Стратегия пробоя волатильности Volatility Squeeze: пошаговый разбор",
        ("Volatility Squeeze — это стратегия пробоя волатильности: бот ждёт "
        "сжатие диапазона, подтверждает импульс объёмом и входит в сторону "
        "пробоя с заранее рассчитанным стопом и целью."),
        "Стратегия",
        "BTC",
        ("стратегия пробоя волатильности, Volatility Squeeze, "
        "пробой диапазона крипта, торговля пробоя BTC"),
        ("<h2>Суть стратегии Volatility Squeeze</h2>"
        "<p>Рынок цикличен: за сжатием волатильности почти всегда следует "
        "импульсный выход. Стратегия ловит именно этот момент, когда диапазон "
        "сузился до минимума и готов «взорваться».</p>"
        "<h3>Как это формализовано в Alpha-7 v5.2</h3>"
        "<ol>"
        "<li>Определение сжатия: волатильность падает ниже средних значений.</li>"
        "<li>Ожидание закрытого бара, который пробивает границу диапазона.</li>"
        "<li>Подтверждение объёмом и направлением тренда старшего таймфрейма.</li>"
        "<li>Вход в сторону пробоя со стопом за границей сжатия.</li>"
        "</ol>"
        "<h3>Почему важно ждать закрытия бара</h3>"
        "<p>Оценка только по закрытым барам исключает ложные пробои внутри "
        "формирующейся свечи и заглядывание в будущее — это базовое правило "
        "робота.</p>"),
    ),
    (
        "kak-zashchitit-depozit-ot-novostei-fomc-cpi",
        "Как защитить депозит от новостей ФРС: FOMC и CPI",
        ("Защита депозита от FOMC и CPI строится на трёх шагах: снижении риска "
        "перед публикацией, автоматической паузе на время выхода данных и "
        "отложенном входе после стабилизации волатильности."),
        "Новости",
        "BTC",
        ("защита депозита от новостей ФРС, FOMC, CPI, "
        "волатильность на новостях, риск-менеджмент крипта"),
        ("<h2>Почему FOMC и CPI так опасны</h2>"
        "<p>Решение ФРС по ставке (FOMC) и индекс потребительских цен (CPI) "
        "выходят строго по расписанию и мгновенно двигают рынок на проценты. "
        "Именно в эти минуты ручные трейдеры чаще всего теряют депозит.</p>"
        "<h3>Три шага защиты депозита</h3>"
        "<ol>"
        "<li>Снижение риска на сделку заранее, до окна публикации.</li>"
        "<li>Автоматическая пауза робота на время выхода данных.</li>"
        "<li>Отложенный вход: торговля возобновляется после стабилизации.</li>"
        "</ol>"
        "<h3>Как этим управляет бот</h3>"
        "<p>Alpha-7 v5.2 следит за экономическим календарём и активностью "
        "макро-новостей, поэтому открытые позиции защищены без участия "
        "пользователя.</p>"),
    ),
    (
        "analitika-i-signaly-sol-eth-bybit",
        "Аналитика и сигналы SOL и ETH на Bybit",
        ("Сигналы SOL и ETH на Bybit объединяют анализ волатильности, объёма и "
        "тренда старшего таймфрейма: бот входит по подтверждённому импульсу, а "
        "пользователь получает понятное объяснение каждой сделки."),
        "Сигналы",
        "SOL",
        ("аналитика SOL, сигналы ETH, сигналы SOL Bybit, "
        "аналитика ETH Bybit, торговые сигналы крипта"),
        ("<h2>Где рождаются сигналы SOL и ETH</h2>"
        "<p>SOL и ETH — самые волатильные монеты портфеля, поэтому входы по ним "
        "проходят через дополнительный фильтр качества.</p>"
        "<h3>Что анализирует робот</h3>"
        "<ul>"
        "<li>Сжатие и пробой волатильности на рабочем таймфрейме.</li>"
        "<li>Подтверждение объёмом: слабые импульсы отбрасываются.</li>"
        "<li>Тренд старшего таймфрейма как фильтр направления.</li>"
        "</ul>"
        "<h3>Что получает подписчик</h3>"
        "<p>Каждый сигнал сопровождается кратким объяснением: почему вход, где "
        "стоп и где цель. Никаких «чёрных ящиков» — только прозрачная логика.</p>"),
    ),
    (
        "signaly-doge-xrp-bez-riska-likvidacii",
        "Сигналы DOGE и XRP без риска ликвидации",
        ("Сигналы DOGE и XRP безопасны для депозита, когда риск на сделку "
        "фиксирован и позиция всегда защищена стопом: даже резкий выпад против "
        "позиции не приводит к ликвидации всего счёта."),
        "Сигналы",
        "DOGE",
        ("сигналы DOGE, сигналы XRP, торговля без ликвидации, "
        "риск-менеджмент фьючерсы, защита депозита Bybit"),
        ("<h2>Почему DOGE и XRP опасны без правил</h2>"
        "<p>DOGE и XRP двигаются импульсно и могут «сходить» против позиции на "
        "десятки процентов. Без контроля риска это прямой путь к ликвидации.</p>"
        "<h3>Как бот исключает ликвидацию</h3>"
        "<ul>"
        "<li>Риск на сделку фиксирован и рассчитывается заранее.</li>"
        "<li>У каждой позиции есть обязательный стоп-лосс.</li>"
        "<li>Размер позиции масштабируется под депозит пользователя.</li>"
        "</ul>"
        "<h3>Результат для подписчика</h3>"
        "<p>Даже серия неудачных входов остаётся в границах допустимой просадки, "
        "а сам счёт никогда не сгорает за одну сделку.</p>"),
    ),
    (
        "kak-torgovat-arb-op-ada-po-otkrytomu-interesu",
        "Как торговать ARB, OP и ADA по открытому интересу",
        ("Торговля ARB, OP и ADA по открытому интересу строится на анализе "
        "фандинга и динамики позиций: рост открытого интереса вместе с "
        "импульсом цены подтверждает силу движения."),
        "Стратегия",
        "ARB",
        ("торговля ARB, торговля OP, торговля ADA, "
        "открытый интерес фьючерсы, фандинг крипта"),
        ("<h2>Что такое открытый интерес</h2>"
        "<p>Open Interest (открытый интерес) — это сумма всех незакрытых "
        "фьючерсных позиций. Он показывает, сколько реальных денег стоит за "
        "движением цены.</p>"
        "<h3>Как читать ARB, OP и ADA</h3>"
        "<ol>"
        "<li>Рост открытого интереса вместе с ценой подтверждает тренд.</li>"
        "<li>Рост интереса при падающей цене — сигнал притока продавцов.</li>"
        "<li>Резкий рост фандинга предупреждает о перегреве позиций.</li>"
        "</ol>"
        "<h3>Как этим пользуется Alpha-7 v5.2</h3>"
        "<p>Открытый интерес и фандинг выступают подтверждающим фильтром: "
        "пробой волатильности учитывается только тогда, когда за движением "
        "стоят реальные деньги.</p>"),
    ),
)


class SeoNewsStore:
    """SQLite-backed store for the portal's SEO/GEO analytical articles.

    The store owns a single :mod:`sqlite3` connection and creates the
    ``seo_articles`` table on first use. ``slug`` is the primary key; articles
    are ordered by ``published_at`` descending. Code stays English, article
    copy is Russian (``AGENTS.md``).
    """

    def __init__(self, db_path: str) -> None:
        self.db_path = db_path
        path = Path(db_path)
        if path.parent and str(path.parent) not in ("", "."):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path))
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(_CREATE_ARTICLES_SQL)
        self._conn.commit()

    # --- lifecycle -------------------------------------------------------
    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()

    # --- helpers ---------------------------------------------------------
    @staticmethod
    def _row_to_dict(row: sqlite3.Row | None) -> dict[str, Any] | None:
        """Return ``row`` as a plain dict, or ``None`` when there is no row."""
        return dict(row) if row is not None else None

    def _insert_article(
        self,
        slug: str,
        title: str,
        summary_tldr: str,
        category: str,
        coin_tag: str,
        body_html: str,
        keywords: str,
        published_at: str,
    ) -> None:
        """Idempotently insert one article (``INSERT OR IGNORE`` by slug)."""
        self._conn.execute(
            f"""
            INSERT OR IGNORE INTO {_ARTICLES_TABLE}
                (slug, title, summary_tldr, category, coin_tag,
                 body_html, keywords, published_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                slug,
                title,
                summary_tldr,
                category,
                coin_tag,
                body_html,
                keywords,
                published_at,
            ),
        )

    # --- seeding ---------------------------------------------------------
    def seed_default_articles(self) -> int:
        """Populate the six foundational articles idempotently.

        Every article carries a crisp ``summary_tldr`` (optimised for AI search
        citations) and a structured Russian HTML body. Re-running this method is
        safe: existing slugs are left untouched via ``INSERT OR IGNORE``.
        Returns the number of default articles seeded.
        """
        published_at = datetime.now(UTC).isoformat()
        for (
            slug,
            title,
            summary_tldr,
            category,
            coin_tag,
            keywords,
            body_html,
        ) in _DEFAULT_ARTICLES:
            self._insert_article(
                slug,
                title,
                summary_tldr,
                category,
                coin_tag,
                body_html,
                keywords,
                published_at,
            )
        self._conn.commit()
        return len(_DEFAULT_ARTICLES)

    # --- ingestion -------------------------------------------------------
    def ingest_from_news_alert(
        self,
        title: str,
        source: str,
        matched_tags: list[str],
        severity: str,
    ) -> str:
        """Turn a live :class:`NewsRiskGuard` alert into an SEO article.

        Builds a deterministic URL-safe slug from the alert title and stores a
        structured market-impact breakdown: a TL;DR takeaway, per-coin risk
        analysis for the affected portfolio symbols and an explanation of how
        ``Alpha-7 v5.2`` reacts. Saves idempotently and returns the slug.
        """
        clean_title = title.strip() or "Без заголовка"
        currency = _parse_currency(clean_title)
        plain_title = _strip_currency_symbol(clean_title)
        coins = _affected_coins(matched_tags)
        catalyst = _catalyst_phrase(matched_tags, severity)
        severity_ru = _severity_ru(severity)

        slug = _slugify(f"{plain_title}-{source}")
        summary_tldr = (
            f"{severity_ru}: {plain_title}. Катализатор — {catalyst}. "
            f"Под наблюдением: {', '.join(coins)}. Alpha-7 v5.2 защищает "
            "депозит, автоматически снижая риск и ожидая подтверждения."
        )
        body_html = _build_body_html(
            plain_title,
            currency,
            source,
            severity_ru,
            catalyst,
            coins,
        )
        keywords = ", ".join(
            [plain_title, *coins, catalyst, "новости криптовалют", "риск депозита"]
        )
        self._insert_article(
            slug,
            f"{plain_title}: влияние на рынок и портфель",
            summary_tldr,
            "Новости",
            coins[0],
            body_html,
            keywords,
            datetime.now(UTC).isoformat(),
        )
        self._conn.commit()
        return slug

    # --- reading ---------------------------------------------------------
    def list_articles(self, limit: int = _DEFAULT_ARTICLE_LIMIT) -> list[dict[str, Any]]:
        """Return up to ``limit`` most recent articles (newest first)."""
        cursor = self._conn.execute(
            f"SELECT {', '.join(_ARTICLE_COLUMNS)} FROM {_ARTICLES_TABLE} "
            "ORDER BY published_at DESC, rowid DESC LIMIT ?",
            (int(limit),),
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_article(self, slug: str) -> dict[str, Any] | None:
        """Return the stored article for ``slug``, or ``None`` when unknown."""
        if not slug:
            return None
        cursor = self._conn.execute(
            f"SELECT {', '.join(_ARTICLE_COLUMNS)} FROM {_ARTICLES_TABLE} "
            "WHERE slug = ?",
            (str(slug),),
        )
        return self._row_to_dict(cursor.fetchone())


# --- module-level helpers for NewsRiskGuard ingestion ----------------------
def _parse_currency(title: str) -> str:
    """Extract the first quoted currency (``USD`` / ``RUB`` / ...) from a title.

    Falls back to ``USD`` when no uppercase quote-like token is present.
    """
    for quote in ("USD", "EUR", "RUB", "GBP", "JPY", "CNY"):
        if quote in title:
            return quote
    return "USD"


def _strip_currency_symbol(title: str) -> str:
    """Return ``title`` without the ``" (CUR)"`` suffix added by the macro feed."""
    return re.sub(r"\s*\((?:USD|EUR|RUB|GBP|JPY|CNY)\)\s*$", "", title).strip()


def _affected_coins(matched_tags: list[str]) -> list[str]:
    """Return the portfolio coins affected by ``matched_tags``.

    When no portfolio symbol fired (e.g. a pure macro print), the whole
    portfolio is considered exposed, so the breakdown still covers every coin.
    """
    coins = [
        str(tag).upper()
        for tag in matched_tags
        if str(tag).upper() in _PORTFOLIO_SYMBOLS
    ]
    return coins or list(_PORTFOLIO_SYMBOLS)


def _catalyst_phrase(matched_tags: list[str], severity: str) -> str:
    """Return a Russian phrase describing the alert's catalyst."""
    lowered = [str(tag).lower() for tag in matched_tags]
    for key, phrase in _MACRO_KEYWORDS.items():
        if any(key in tag for tag in lowered):
            return phrase
    for key, phrase in _CRYPTO_KEYWORDS.items():
        if key in lowered:
            return phrase
    if severity.strip().lower() == "high":
        return "макроэкономическая публикация"
    return "новостной катализатор"


def _severity_ru(severity: str) -> str:
    """Return the Russian severity label for ``severity``."""
    return "Высокая угроза" if severity.strip().lower() == "high" else "Средняя угроза"


def _build_body_html(
    plain_title: str,
    currency: str,
    source: str,
    severity_ru: str,
    catalyst: str,
    coins: list[str],
) -> str:
    """Return the structured Russian HTML body for an ingested alert article."""
    risk_items = "".join(
        f"<li><b>{coin}</b>: {catalyst} может вызвать резкий рост волатильности "
        "и проскальзывание на фьючерсах Bybit.</li>"
        for coin in coins
    )
    return (
        f"<h2>{plain_title}</h2>"
        f"<p>Источник: {source}. Уровень: {severity_ru}.</p>"
        "<h3>Что произошло</h3>"
        f"<p>Поступил сигнал новостного риска: {catalyst}. Подобные события "
        "исторически приводят к импульсным движениям рынка.</p>"
        f"<h3>Влияние на {currency} и валютный рынок</h3>"
        f"<p>Публикация оказывает давление на {currency} и через него на "
        "криптовалютный рынок: краткосрочная волатильность растёт, а "
        "направление движения часто непредсказуемо.</p>"
        "<h3>Риск-анализ портфеля</h3>"
        f"<ul>{risk_items}</ul>"
        "<h3>Как реагирует Alpha-7 v5.2</h3>"
        "<ul>"
        "<li>Снижает риск на сделку на время действия новостного катализатора.</li>"
        "<li>Приостанавливает новые входы до подтверждения по закрытым барам.</li>"
        "<li>Держит защитный стоп на каждой открытой позиции.</li>"
        "</ul>"
        f"<h3>TL;DR</h3><p>{catalyst} повышает риск для портфеля. "
        "Alpha-7 v5.2 автоматически защищает депозит и возобновляет торговлю "
        "после стабилизации волатильности.</p>"
    )

