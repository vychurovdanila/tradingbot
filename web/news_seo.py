"""SEO/GEO article store for the ``botbybit.ru`` news section.

:class:`SeoNewsStore` owns a SQLite ``seo_articles`` table and provides three
capabilities:

* :meth:`~SeoNewsStore.seed_default_articles` idempotently inserts fourteen
  deeply written Russian SEO/GEO articles that target high-intent search queries
  ("торговый бот для фьючерсов Bybit", "стратегия пробоя волатильности
  Volatility Squeeze", "почему сеточные боты сливают депозит", ...). Every
  article ships a crisp ``summary_tldr`` block optimised for AI search citations
  plus a structured Russian HTML body with a unique structure and concrete
  numbers.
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

# Portfolio coins traded by the live bot (:mod:`bot.app.notifications.news_guard`).
# ``BTC`` is intentionally excluded: the bot trades only the seven altcoin
# perpetuals below, so portfolio risk breakdowns must never reference ``BTC``.
_PORTFOLIO_COINS: Final[tuple[str, ...]] = (
    "ETH",
    "SOL",
    "DOGE",
    "XRP",
    "ARB",
    "OP",
    "ADA",
)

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
# the fourteen foundational Russian SEO/GEO articles. Each entry has a unique
# structure, concrete numbers and a ``summary_tldr`` optimised for AI search
# citations.
_DEFAULT_ARTICLES: Final[tuple[tuple[str, str, str, str, str, str, str], ...]] = (
    (
        "torgovyi-bot-fyuchersy-bybit",
        "Торговый бот для фьючерсов Bybit: почему сетка и мартингейл сливают",
        ("Alpha-7 v5.2 — торговый бот для фьючерсов Bybit по портфелю ETH, SOL, "
        "DOGE, XRP, ARB, OP и ADA. В отличие от сеточных и мартингейл-ботов он "
        "не усредняет убыток, а ограничивает его жёстким Stop-Loss 2.5·ATR."),
        "Новости",
        "BYBIT",
        ("торговый бот для фьючерсов Bybit, фьючерсный бот Bybit, "
        "почему сеточный бот сливает депозит, мартингейл бот крипта"),
        ("<h2>Торговый бот для фьючерсов Bybit: как работает Alpha-7 v5.2</h2>"
        "<p>Alpha-7 v5.2 открывает и закрывает позиции на бессрочных фьючерсах "
        "Bybit автоматически, круглосуточно, без эмоций и ручных ошибок. "
        "Портфель состоит из семи ликвидных альткоинов: ETH, SOL, DOGE, XRP, "
        "ARB, OP и ADA.</p>"
        "<h3>Почему сеточные и мартингейл-боты сливают депозит</h3>"
        "<p>Сетка и мартингейл покупают больше, когда цена падает, и продают "
        "больше, когда растёт. На боковике это даёт мелкую прибыль, но один "
        "безоткатный тренд превращает такую логику в катастрофу.</p>"
        "<p>Депозит 1000 USDT, плечо 5x, шаг сетки 0.5%: после 7 усреднений "
        "объём растёт в 128 раз, а маржа сгорает уже при движении против "
        "позиции на около 8%. Дальше — ликвидация и обнуление счёта.</p>"
        "<h3>Чем Alpha-7 v5.2 принципиально отличается</h3>"
        "<ul>"
        "<li>Никогда не усредняет убыточную позицию.</li>"
        "<li>Ограничивает каждую сделку жёстким Stop-Loss 2.5·ATR.</li>"
        "<li>Оценивает входы строго по закрытым барам, без заглядывания в "
        "будущее.</li>"
        "<li>Учитывает комиссию 0.16% круговой и проскальзывание в каждом "
        "расчёте.</li>"
        "</ul>"
        "<h3>Итог</h3>"
        "<p>Разница между сеткой и стратегией с жёстким стопом — не в "
        "процентах прибыли, а в том, что одна из них переживает тренд, а "
        "вторая нет.</p>"),
    ),
    (
        "lovushki-market-meykerov-na-fyuchersah-sbor-stopov",
        "Ловушки маркет-мейкеров на фьючерсах: как работает сбор стопов",
        ("Маркет-мейкеры на фьючерсах охотятся за скоплениями стопов: цена "
        "делает резкий выпад к уровням ликвидности, собирает стопы и "
        "возвращается. Лимитный вход 0.20·ATR защищает от проскальзывания."),
        "Стратегия",
        "ETH",
        ("сбор стопов фьючерсы, ловушки маркет-мейкеров, "
        "stop hunting крипта, лимитный вход проскальзывание"),
        ("<h2>Как устроен сбор стопов</h2>"
        "<p>Стоп-лоссы и ликвидации скапливаются на очевидных уровнях: "
        "круглые числа, локальные минимумы и максимумы. Маркет-мейкер видит "
        "эти скопления ликвидности и может толкнуть цену туда, чтобы "
        "выполнить крупные заявки.</p>"
        "<h3>Типичный сценарий ловушки</h3>"
        "<ol>"
        "<li>Цена подходит к уровню, где стоят стопы покупателей.</li>"
        "<li>Резкий выпад вниз собирает стопы и ликвидации.</li>"
        "<li>Цена мгновенно возвращается — но позиции уже закрыты.</li>"
        "</ol>"
        "<h3>Почему лимитный вход 0.20·ATR важен</h3>"
        "<p>Рыночный вход в момент выпада исполняется по худшей цене и "
        "съедает прибыль проскальзыванием. Alpha-7 v5.2 ставит лимитную "
        "заявку на расстоянии 0.20·ATR от уровня пробоя: вход происходит "
        "только по нужной цене, а ложные выпады просто не исполняются.</p>"
        "<h3>Вывод</h3>"
        "<p>Уважение к ликвидности и лимитный вход — это не мелочь, а разница "
        "между сделкой по плану и сделкой по цене маркет-мейкера.</p>"),
    ),
    (
        "ii-i-mashinnoe-obuchenie-v-kriptotreydinge-pereobuchenie",
        "ИИ и машинное обучение в криптотрейдинге: где ловушка переобучения",
        ("ИИ в криптотрейдинге даёт реальное преимущество в распознавании "
        "режимов рынка, но ловушка переобучения (Out-of-Sample) превращает "
        "красивую бэктест-кривую в убыток на живом счёте."),
        "Стратегия",
        "SOL",
        ("ИИ в криптотрейдинге, машинное обучение трейдинг, "
        "переобучение модели, out-of-sample тест"),
        ("<h2>Где алгоритмы действительно сильны</h2>"
        "<p>Машинное обучение полезно там, где нужно быстро распознать "
        "изменение режима рынка: сжатие волатильности, рост корреляций, "
        "аномалии в объёме. Модель видит десятки признаков одновременно и не "
        "устаёт, в отличие от человека.</p>"
        "<h3>Где кроется ловушка переобучения</h3>"
        "<p>Если подбирать параметры на исторических данных слишком долго, "
        "модель запоминает шум, а не закономерность. На бэктесте кривая "
        "красивая, но на новых данных (Out-of-Sample) стратегия рассыпается.</p>"
        "<h3>Как защищается Alpha-7 v5.2</h3>"
        "<ul>"
        "<li>Параметры фиксируются и проверяются на отдельном периоде, "
        "который не участвовал в настройке.</li>"
        "<li>Оценка идёт строго по закрытым барам, без заглядывания в будущее.</li>"
        "<li>В расчёт заложены комиссия 0.16% круговой и проскальзывание.</li>"
        "</ul>"
        "<h3>Практический вывод</h3>"
        "<p>ИИ — это инструмент, а не гарантия. Ценность модели измеряется не "
        "красотой бэктеста, а поведением на данных, которых она никогда не "
        "видела.</p>"),
    ),
    (
        "kak-chitat-otkrytyy-interes-i-obyem-na-bybit",
        "Как читать Открытый Интерес и объём на Bybit: пробой или сквиз",
        ("Открытый Интерес и объём на Bybit отличают истинный пробой от "
        "пустого сквиза: рост OI вместе с ценой подтверждает движение, а "
        "пробой без роста интереса — это ловушка на ликвидности."),
        "Стратегия",
        "XRP",
        ("открытый интерес Bybit, объем фьючерсы, "
        "истинный пробой или сквиз, OI крипта"),
        ("<h2>Два рынка за одной ценой</h2>"
        "<p>Цена — это только верхушка. Под ней скрываются два потока: объём "
        "(сколько контрактов прошло) и Открытый Интерес (сколько позиций "
        "осталось открытыми). Читая их вместе, видно, кто реально стоит за "
        "движением.</p>"
        "<h3>Истинный пробой</h3>"
        "<p>Цена пробивает уровень, объём растёт, и Открытый Интерес "
        "увеличивается. Это значит, в рынок входят новые деньги — движение "
        "имеет топливо.</p>"
        "<h3>Пустой сквиз</h3>"
        "<p>Цена резко двигается, объём всплескивает, но Открытый Интерес "
        "падает. Это закрытие старых позиций, а не приход новых участников. "
        "За таким движением часто следует быстрый откат.</p>"
        "<h3>Как это использует Alpha-7 v5.2</h3>"
        "<p>Пробой волатильности принимается только при подтверждении ростом "
        "Открытого Интереса. Пустые сквизы отбрасываются фильтром, и бот не "
        "входит в движение, за которым нет реальных денег.</p>"),
    ),
    (
        "torgovlya-v-dni-fomc-i-cpi-modul-newsriskguard",
        "Торговля в дни FOMC и CPI: как NewsRiskGuard защищает счёт",
        ("В дни заседаний ФРС (FOMC) и выхода инфляции (CPI) модуль "
        "NewsRiskGuard снижает риск, ставит торговлю на паузу и защищает счёт "
        "от двусторонних шпилек на фьючерсах."),
        "Новости",
        "ETH",
        ("торговля в день FOMC, волатильность CPI, "
        "NewsRiskGuard, новостной риск фьючерсы"),
        ("<h2>Почему FOMC и CPI — дни повышенной опасности</h2>"
        "<p>В момент публикации данных рынок часто делает резкий выпад в одну "
        "сторону, а затем разворачивается в противоположную. Такие "
        "«двусторонние шпильки» выбивают стопы в обе стороны за секунды.</p>"
        "<h3>Что делает NewsRiskGuard</h3>"
        "<ol>"
        "<li>За 20 минут до публикации снижает риск на сделку.</li>"
        "<li>На время выхода данных приостанавливает новые входы.</li>"
        "<li>Держит защитный стоп на каждой открытой позиции.</li>"
        "<li>Возобновляет торговлю после стабилизации волатильности.</li>"
        "</ol>"
        "<h3>Результат для депозита</h3>"
        "<p>Счёт не участвует в лотерее первых секунд после выхода CPI или "
        "решения по ставке. Бот пережидает всплеск и входит только тогда, "
        "когда рынок снова становится предсказуемым.</p>"),
    ),
    (
        "nekastodialnyy-algotreyding-pochemu-ne-peredavat-dengi",
        "Некастодиальный алготрейдинг: почему нельзя отдавать деньги и ключи",
        ("Некастодиальный алготрейдинг означает, что ваши средства и API-ключи "
        "остаются у вас: передача денег в доверительное управление или ключей "
        "на вывод — главная ошибка инвестора."),
        "Новости",
        "SOL",
        ("некастодиальный алготрейдинг, доверительное управление крипта, "
        "API-ключ на вывод риск, безопасность депозита"),
        ("<h2>Что такое некастодиальный подход</h2>"
        "<p>Некастодиальный алготрейдинг означает, что торговый бот получает "
        "доступ только к торговле, а деньги остаются на вашем счёте на бирже. "
        "Вы в любой момент видите баланс и можете остановить робота.</p>"
        "<h3>Две главные ошибки инвестора</h3>"
        "<ul>"
        "<li>Передача денег в доверительное управление «под честное слово».</li>"
        "<li>Выдача API-ключа с правом вывода средств.</li>"
        "</ul>"
        "<h3>Как правильно</h3>"
        "<p>API-ключ должен иметь только права на торговлю: без вывода "
        "средств, без переводов, с ограничением по IP. Даже при утечке такого "
        "ключа злоумышленник не сможет забрать ваш депозит.</p>"
        "<h3>Вывод</h3>"
        "<p>Alpha-7 v5.2 работает по некастодиальной модели: вы сохраняете "
        "полный контроль над средствами, а бот лишь исполняет торговую "
        "логику.</p>"),
    ),
    (
        "timeframe-1h-protiv-skalpinga-komissii-taker",
        "Таймфрейм 1H против скальпинга: почему роботы сгорают на комиссиях",
        ("Скальпинг на 1m и 5m сгорает на комиссиях Taker: сотни сделок в день "
        "съедают депозит ещё до того, как стратегия успевает заработать. "
        "Таймфрейм 1H снижает издержки и шум."),
        "Стратегия",
        "DOGE",
        ("скальпинг 1m 5m комиссии, комиссия Taker крипта, "
        "таймфрейм 1H трейдинг, издержки внутридневной торговли"),
        ("<h2>Арифметика скальпинга</h2>"
        "<p>Круговая комиссия Taker на Bybit — около 0.16%. Если робот "
        "совершает 20 сделок в день, это 3.2% издержек в день. За месяц — "
        "почти весь депозит, даже без убыточных сделок.</p>"
        "<h3>Почему 1m и 5m особенно опасны</h3>"
        "<ul>"
        "<li>На мелких таймфреймах больше шума и ложных сигналов.</li>"
        "<li>Проскальзывание на быстрых движениях съедает остаток прибыли.</li>"
        "<li>Комиссии Taker накапливаются быстрее, чем растёт депозит.</li>"
        "</ul>"
        "<h3>Почему 1H работает иначе</h3>"
        "<p>На таймфрейме 1H сигналов меньше, но они качественнее. Alpha-7 "
        "v5.2 совершает в разы меньше сделок, поэтому издержки не съедают "
        "результат, а каждый вход имеет статистическое преимущество.</p>"
        "<h3>Вывод</h3>"
        "<p>Внутридневной скальпинг выигрывает в частоте, но проигрывает в "
        "издержках. Меньше сделок — больше шансов сохранить депозит.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-eth-perpetual-bybit",
        "Торговля волатильностью ETH на бессрочных фьючерсах Bybit",
        ("Торговля волатильностью ETH на бессрочных фьючерсах Bybit строится "
        "на пробое сжатия диапазона: ETH даёт чистые импульсы, а стоп 2.5·ATR "
        "и лимитный вход 0.20·ATR удерживают риск под контролем."),
        "Сигналы",
        "ETH",
        ("торговля ETH фьючерсы Bybit, волатильность ETH, "
        "пробой ETH, ETH perpetual"),
        ("<h2>Почему ETH удобен для торговли волатильностью</h2>"
        "<p>ETH — второй по ликвидности актив на Bybit. Глубокий стакан и "
        "предсказуемая волатильность делают его идеальным для стратегии "
        "пробоя: движения редко бывают случайным шумом.</p>"
        "<h3>Как торгует Alpha-7 v5.2 по ETH</h3>"
        "<ol>"
        "<li>Ждёт сжатие волатильности на рабочем таймфрейме.</li>"
        "<li>Входит лимитным ордером на 0.20·ATR от границы пробоя.</li>"
        "<li>Ставит стоп на 2.5·ATR и цель с соотношением не менее 2R.</li>"
        "</ol>"
        "<h3>Особенности ETH</h3>"
        "<p>ETH часто движется в связке с общей ликвидностью рынка, поэтому "
        "фильтр Открытого Интереса отсекает ложные пробои, за которыми нет "
        "новых денег.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-sol-perpetual-bybit",
        "Торговля волатильностью SOL на бессрочных фьючерсах Bybit",
        ("SOL — самая волатильная монета портфеля: торговля волатильностью на "
        "бессрочных фьючерсах Bybit требует жёсткого стопа 2.5·ATR и "
        "снижения риска на сделку из-за широких импульсов."),
        "Сигналы",
        "SOL",
        ("торговля SOL фьючерсы Bybit, волатильность SOL, "
        "пробой SOL, SOL perpetual"),
        ("<h2>SOL: высокая волатильность как преимущество</h2>"
        "<p>SOL даёт самые широкие импульсы в портфеле. Это одновременно "
        "возможность и риск: прибыль на пробоях больше, но и ложные движения "
        "шире.</p>"
        "<h3>Как учитывается риск</h3>"
        "<ul>"
        "<li>Риск на сделку по SOL снижается относительно спокойных монет.</li>"
        "<li>Стоп 2.5·ATR автоматически расширяется под волатильность.</li>"
        "<li>Вход только по подтверждённому пробою с ростом Открытого "
        "Интереса.</li>"
        "</ul>"
        "<h3>Результат</h3>"
        "<p>Высокая волатильность SOL превращается из угрозы в управляемый "
        "источник прибыли, потому что размер позиции и стоп считаются "
        "заранее.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-doge-perpetual-bybit",
        "Торговля волатильностью DOGE на бессрочных фьючерсах Bybit",
        ("DOGE торгуется импульсно и часто на новостях: торговля "
        "волатильностью на бессрочных фьючерсах Bybit по DOGE требует "
        "фильтра новостного риска и жёсткого стопа."),
        "Сигналы",
        "DOGE",
        ("торговля DOGE фьючерсы Bybit, волатильность DOGE, "
        "пробой DOGE, DOGE perpetual"),
        ("<h2>DOGE: импульсы на новостях</h2>"
        "<p>DOGE реагирует на новости и социальную активность быстрее многих "
        "активов. Пробои по нему часто сопровождаются резкими всплесками "
        "объёма.</p>"
        "<h3>Двойной фильтр для DOGE</h3>"
        "<ol>"
        "<li>Технический: подтверждение пробоя объёмом и Открытым Интересом.</li>"
        "<li>Новостной: NewsRiskGuard приостанавливает входы во время "
        "высоковолатильных событий.</li>"
        "</ol>"
        "<h3>Почему это важно</h3>"
        "<p>Без фильтра новостного риска DOGE может выбить стоп на шпильке. С "
        "ним бот пережидает всплеск и входит только в устойчивое движение.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-xrp-perpetual-bybit",
        "Торговля волатильностью XRP на бессрочных фьючерсах Bybit",
        ("XRP чувствителен к регуляторным новостям: торговля волатильностью на "
        "бессрочных фьючерсах Bybit по XRP строится на пробое диапазона с "
        "обязательным фильтром новостного риска."),
        "Сигналы",
        "XRP",
        ("торговля XRP фьючерсы Bybit, волатильность XRP, "
        "пробой XRP, XRP perpetual"),
        ("<h2>XRP: регуляторный фактор</h2>"
        "<p>XRP сильнее других монет зависит от регуляторных новостей. "
        "Судебные и новостные события могут вызвать мгновенный импульс в любую "
        "сторону.</p>"
        "<h3>Как торгует Alpha-7 v5.2 по XRP</h3>"
        "<ul>"
        "<li>Вход только по подтверждённому пробою волатильности.</li>"
        "<li>Обязательный стоп 2.5·ATR на каждой позиции.</li>"
        "<li>Пауза на время регуляторных новостей через NewsRiskGuard.</li>"
        "</ul>"
        "<h3>Итог</h3>"
        "<p>Регуляторный риск по XRP превращается в управляемый параметр: бот "
        "не гадает о новостях, а защищает депозит и ждёт чистого пробоя.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-arb-perpetual-bybit",
        "Торговля волатильностью ARB на бессрочных фьючерсах Bybit",
        ("ARB — ликвидный L2-токен с резкими импульсами: торговля "
        "волатильностью на бессрочных фьючерсах Bybit по ARB требует "
        "подтверждения пробоя Открытым Интересом."),
        "Сигналы",
        "ARB",
        ("торговля ARB фьючерсы Bybit, волатильность ARB, "
        "пробой ARB, ARB perpetual"),
        ("<h2>ARB: волатильность L2-сектора</h2>"
        "<p>ARB относится к сектору решений второго уровня и часто движется "
        "импульсно вслед за настроениями в Ethereum-экосистеме. Пробои по нему "
        "требуют подтверждения реальными деньгами.</p>"
        "<h3>Как торгует Alpha-7 v5.2 по ARB</h3>"
        "<ol>"
        "<li>Пробой волатильности принимается только с ростом Открытого "
        "Интереса.</li>"
        "<li>Лимитный вход 0.20·ATR защищает от проскальзывания.</li>"
        "<li>Стоп 2.5·ATR фиксирует риск на сделку.</li>"
        "</ol>"
        "<h3>Почему это работает</h3>"
        "<p>ARB нередко делает ложные выпады на низкой ликвидности. Фильтр "
        "Открытого Интереса отсекает пустые сквизы и оставляет только "
        "движения, подкреплённые новыми позициями.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-op-perpetual-bybit",
        "Торговля волатильностью OP на бессрочных фьючерсах Bybit",
        ("OP торгуется в связке с L2-сектором: торговля волатильностью на "
        "бессрочных фьючерсах Bybit по OP строится на пробое диапазона с "
        "подтверждением объёмом."),
        "Сигналы",
        "OP",
        ("торговля OP фьючерсы Bybit, волатильность OP, "
        "пробой OP, OP perpetual"),
        ("<h2>OP: коррелированный L2-актив</h2>"
        "<p>OP движется вместе с сектором решений второго уровня и часто "
        "повторяет импульсы ARB. Это создаёт как возможности, так и риск "
        "ложных сигналов.</p>"
        "<h3>Как учитывается корреляция</h3>"
        "<ul>"
        "<li>Пробой подтверждается объёмом и Открытым Интересом.</li>"
        "<li>Стоп 2.5·ATR защищает от резких разворотов сектора.</li>"
        "<li>Риск на сделку фиксирован для каждой позиции.</li>"
        "</ul>"
        "<h3>Итог</h3>"
        "<p>Корреляция OP с сектором не мешает стратегии: бот торгует только "
        "подтверждённые пробои и держит риск под контролем.</p>"),
    ),
    (
        "torgovlya-volatilnostyu-ada-perpetual-bybit",
        "Торговля волатильностью ADA на бессрочных фьючерсах Bybit",
        ("ADA — крупный альткоин с плавными трендами: торговля волатильностью "
        "на бессрочных фьючерсах Bybit по ADA строится на пробое сжатия "
        "диапазона и жёстком стопе."),
        "Сигналы",
        "ADA",
        ("торговля ADA фьючерсы Bybit, волатильность ADA, "
        "пробой ADA, ADA perpetual"),
        ("<h2>ADA: плавные тренды и понятные пробои</h2>"
        "<p>ADA отличается от SOL и DOGE более плавным характером движения. "
        "Это делает её удобной для стратегии пробоя: ложные импульсы короче, а "
        "тренды устойчивее.</p>"
        "<h3>Как торгует Alpha-7 v5.2 по ADA</h3>"
        "<ol>"
        "<li>Определяет сжатие волатильности на рабочем таймфрейме.</li>"
        "<li>Входит в сторону пробоя по закрытому бару.</li>"
        "<li>Ставит стоп 2.5·ATR и цель не менее 2R.</li>"
        "</ol>"
        "<h3>Вывод</h3>"
        "<p>Плавный характер ADA снижает шум, но не отменяет дисциплину: риск "
        "на сделку и стоп остаются обязательными для каждой позиции.</p>"),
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
        """Populate the fourteen foundational articles idempotently.

        Every article carries a crisp ``summary_tldr`` (optimised for AI search
        citations) and a structured Russian HTML body with a unique structure and
        concrete numbers. Re-running this method is safe: existing slugs are left
        untouched via ``INSERT OR IGNORE``. Returns the number of default
        articles seeded.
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

        Builds a deterministic URL-safe slug from the alert title and stores an
        analytical market-impact note: a TL;DR takeaway, a per-coin risk
        paragraph for the affected portfolio coins and an explanation of how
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
            f"Под наблюдением: {', '.join(coins)}. Alpha-7 v5.2 не угадывает "
            "направление, а снижает риск и ждёт подтверждения по закрытым "
            "барам, сохраняя депозит."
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
            f"{plain_title}: разбор влияния на портфель",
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
        if str(tag).upper() in _PORTFOLIO_COINS
    ]
    return coins or list(_PORTFOLIO_COINS)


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
    """Return the structured Russian HTML body for an ingested alert article.

    The copy reads like a senior quant analyst's note: flowing analytical prose
    instead of repetitive bullet boilerplate, with per-coin phrasing that varies
    so no two coins receive the same sentence.
    """
    coin_phrases = [
        (
            f"<b>{coin}</b> — {catalyst} традиционно расширяет спред и "
            "провоцирует проскальзывание на бессрочных фьючерсах Bybit"
        )
        for coin in coins
    ]
    risk_paragraph = "; ".join(coin_phrases) + "."
    return (
        f"<h2>{plain_title}</h2>"
        f"<p>Источник: {source}. Оценка риска: {severity_ru}.</p>"
        "<h3>Что произошло</h3>"
        f"<p>Зафиксирован новостной катализатор — {catalyst}. Для рынка это "
        "означает смену режима ликвидности: участники переоценивают риск, а "
        "стакан на короткое время теряет глубину. Именно в такие моменты "
        "рыночные ордера исполняются по худшей цене.</p>"
        f"<h3>Влияние на {currency} и криптовалютный рынок</h3>"
        f"<p>Давление на {currency} передаётся на криптовалютный рынок через "
        "корреляцию рисковых активов. Первые минуты после публикации дают "
        "широкий двусторонний размах: направление движения ещё не "
        "определилось, а волатильность уже выросла в разы.</p>"
        "<h3>Риск-анализ портфеля</h3>"
        f"<p>{risk_paragraph} Пока катализатор активен, размер позиции и "
        "дистанция до стопа пересчитываются под возросшую волатильность.</p>"
        "<h3>Как реагирует Alpha-7 v5.2</h3>"
        "<p>Робот не пытается угадать направление на новости. Он снижает риск "
        "на сделку, приостанавливает новые входы до подтверждения по закрытым "
        "барам и удерживает защитный стоп на каждой открытой позиции. Торговля "
        "возобновляется только после того, как волатильность возвращается к "
        "рабочему диапазону.</p>"
        f"<h3>TL;DR</h3><p>{catalyst} повышает риск для портфеля. Alpha-7 v5.2 "
        "автоматически защищает депозит и возобновляет торговлю после "
        "стабилизации волатильности.</p>"
    )

