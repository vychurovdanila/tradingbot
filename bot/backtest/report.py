"""Standalone Plotly HTML report builder and CLI runner for Strategy v5.0.

Produces a single self-contained HTML file (Plotly.js embedded, no external
network dependency) with a Russian-labelled summary table, an equity curve and
a drawdown panel. Also exposes a ``python -m bot.backtest.report`` entry point
that loads ``{symbol}_5m.csv`` / ``{symbol}_15m.csv`` from
:attr:`BacktestConfig.data_dir`, runs :func:`bot.backtest.engine.run_backtest`
for every configured pair and writes
``reports_dir/backtest_v5_0.html``.

Code and comments are English; all report / CLI labels are Russian per the
project language rules.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from loguru import logger
from plotly.subplots import make_subplots

from bot.app.core.backtest_config import BacktestConfig
from bot.backtest.data_loader import normalize_symbol
from bot.backtest.engine import BacktestResult, run_backtest

__all__ = [
    "DEFAULT_REPORT_NAME",
    "DEFAULT_SYMBOLS",
    "build_summary_rows",
    "load_frames",
    "main",
    "parse_args",
    "render_report",
    "run_cli",
    "save_html_report",
]

# Default pairs and the report file name (overridable via CLI / settings).
DEFAULT_SYMBOLS: tuple[str, ...] = (
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
)
DEFAULT_REPORT_NAME: str = "backtest_v5_0.html"

# Russian table title and the (label, formatted value) metric rows.
TABLE_TITLE: str = "Сводные метрики"
METRIC_LABELS: tuple[str, ...] = (
    "Начальный депозит",
    "Итоговый баланс",
    "Чистый PnL %",
    "Макс. просадка %",
    "Win Rate %",
    "Profit Factor",
    "Sharpe Ratio",
    "Всего сделок",
)


def _num(value: float, digits: int = 2) -> str:
    """Format a float with fixed ``digits`` decimals (locale-safe, dot)."""
    return f"{value:.{digits}f}"


def build_summary_rows(result: BacktestResult) -> list[tuple[str, str]]:
    """Return the Russian summary table as ordered ``(label, value)`` rows.

    Percentages (PnL, drawdown, win rate) are rendered from the underlying
    fractions; bounds (``+inf`` profit factor) degrade gracefully.
    """
    win_rate_pct = result.win_rate * 100.0
    profit_factor = result.profit_factor
    profit_factor_text = "inf" if profit_factor == float("inf") else _num(profit_factor)
    values: tuple[str, ...] = (
        f"{result.initial_deposit:.2f} USDT",
        f"{result.final_equity:.2f} USDT",
        f"{result.net_pnl_pct * 100.0:+.2f} %",
        f"{result.max_drawdown_pct * 100.0:.2f} %",
        f"{win_rate_pct:.2f} %",
        profit_factor_text,
        _num(result.sharpe_ratio, 3),
        str(result.total_trades),
    )
    return list(zip(METRIC_LABELS, values, strict=True))


def _metric_table(rows: list[tuple[str, str]]) -> go.Table:
    """Build the Plotly summary-metric ``go.Table`` with Russian labels."""
    labels = [label for label, _ in rows]
    values = [value for _, value in rows]
    fill = ["#f5f7fa" if index % 2 == 0 else "white" for index in range(len(labels))]
    return go.Table(
        header={
            "values": ["<b>Метрика</b>", "<b>Значение</b>"],
            "fill_color": "#1f2933",
            "font": {"color": "white", "size": 14},
            "align": "left",
        },
        cells={
            "values": [labels, values],
            "fill_color": [fill, fill],
            "font": {"color": "#1f2933", "size": 13},
            "align": "left",
            "height": 26,
        },
    )


def render_report(result: BacktestResult) -> go.Figure:
    """Assemble the equity curve, drawdown panel and summary table figure.

    The equity x-axis is the UTC timestamp of each equity-curve point; the
    drawdown is the running peak-to-trough decline (in %).
    """
    stamps = [pd.Timestamp(ts, unit="ms", tz="UTC") for ts, _ in result.equity_curve]
    equity = [value for _, value in result.equity_curve]

    peak = result.initial_deposit
    drawdown_pct: list[float] = []
    for value in equity:
        peak = max(peak, value)
        drawdown_pct.append(((value - peak) / peak * 100.0) if peak > 0.0 else 0.0)

    figure = make_subplots(
        rows=3,
        cols=1,
        specs=[[{"type": "xy"}], [{"type": "xy"}], [{"type": "table"}]],
        row_heights=[0.32, 0.28, 0.40],
        vertical_spacing=0.07,
        subplot_titles=("Кривая баланса (Equity Curve)", "Просадка (Drawdown %)"),
    )

    figure.add_trace(
        go.Scatter(
            x=stamps,
            y=equity,
            mode="lines",
            name="Баланс",
            line={"color": "#2563eb", "width": 1.6},
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Scatter(
            x=stamps,
            y=drawdown_pct,
            mode="lines",
            name="Просадка, %",
            fill="tozeroy",
            line={"color": "#dc2626", "width": 1.2},
        ),
        row=2,
        col=1,
    )
    figure.add_trace(_metric_table(build_summary_rows(result)), row=3, col=1)

    figure.update_yaxes(title_text="Equity, USDT", row=1, col=1)
    figure.update_yaxes(title_text="Просадка, %", row=2, col=1)
    figure.update_xaxes(title_text="Время (UTC)", row=2, col=1)
    figure.update_layout(
        title={"text": "Strategy v4.5 — отчёт бэктеста", "x": 0.5, "xanchor": "center"},
        template="plotly_white",
        height=900,
        showlegend=False,
        margin={"l": 70, "r": 40, "t": 90, "b": 50},
    )
    return figure


def _decode_unicode_escapes(html: str) -> str:
    r"""Decode non-surrogate ``\uXXXX`` JSON escapes into real UTF-8 characters.

    Plotly serialises the figure with ``ensure_ascii=True``, so Cyrillic report
    labels are stored as ``\uXXXX`` sequences (often doubled, ``\\uXXXX``,
    because the figure JSON is embedded as a nested JSON string). Browsers
    decode either form, but the file requirement is genuine UTF-8, so we rewrite
    the escapes in place. Only BMP escapes outside the UTF-16 surrogate range are
    converted; surrogate halves (``\ud800``-``\udfff``, used for astral symbols
    in the vendored Plotly.js) are left escaped so no lone surrogates reach the
    UTF-8 encoder. Leading backslashes are consumed to avoid leaving a stray
    ``\`` behind.
    """

    def replace(match: re.Match[str]) -> str:
        code_point = int(match.group(1), 16)
        if 0xD800 <= code_point <= 0xDFFF:
            return match.group(0)  # keep surrogate escapes verbatim
        return chr(code_point)

    return re.sub(r"\\+u([0-9a-fA-F]{4})", replace, html)


def save_html_report(result: BacktestResult, output_path: Path) -> Path:
    r"""Write a standalone UTF-8 Plotly HTML report and return its path.

    The report embeds Plotly.js inline (``include_plotlyjs=True``) so the file
    opens offline. Parent directories are created on demand and ``\uXXXX``
    escapes are decoded so the Cyrillic labels are stored as real UTF-8.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure = render_report(result)
    figure.write_html(
        str(output_path),
        include_plotlyjs=True,
        full_html=True,
        auto_open=False,
    )
    html = output_path.read_text(encoding="utf-8")
    output_path.write_text(_decode_unicode_escapes(html), encoding="utf-8")
    logger.info("saved HTML report -> {}", output_path)
    return output_path


def load_frames(data_dir: str | Path, symbol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the ``(5m, 15m)`` kline frames for ``symbol`` from ``data_dir``.

    The symbol is normalized to Bybit notation (``ETH/USDT:USDT`` -> ``ETHUSDT``)
    before building the file names, so every configured CCXT pair resolves to the
    very files :class:`bot.backtest.data_loader.BybitDataLoader` writes
    (``{contract}_5m.csv`` / ``{contract}_15m.csv``). UTF-8 is used throughout.
    Raises ``FileNotFoundError`` when a frame is missing so the CLI can report
    which pair is unavailable.
    """
    directory = Path(data_dir)
    contract = normalize_symbol(symbol)
    frame_5m = pd.read_csv(directory / f"{contract}_5m.csv", encoding="utf-8")
    frame_15m = pd.read_csv(directory / f"{contract}_15m.csv", encoding="utf-8")
    return frame_5m, frame_15m


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Strategy v5.0 report runner."""
    parser = argparse.ArgumentParser(
        description="Run the Strategy v5.0 backtest and render an HTML report.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=list(DEFAULT_SYMBOLS),
        help="Trading pairs, e.g. BTC/USDT:USDT (default: %(default)s).",
    )
    parser.add_argument(
        "--data-dir",
        default=None,
        help="Override BACKTEST_DATA_DIR (default: the config value).",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="HTML report path (default: <reports_dir>/backtest_v5_0.html).",
    )
    return parser.parse_args(argv)


def _print_summary(result: BacktestResult) -> None:
    """Print the Russian summary table to ``stdout`` (no loguru formatting)."""
    rows = build_summary_rows(result)
    label_width = max(len(label) for label, _ in rows)
    print(f"=== {TABLE_TITLE} ===")
    for label, value in rows:
        print(f"{label.ljust(label_width)} : {value}")


def run_cli(argv: list[str] | None = None) -> int:
    """Load data, run the backtest and write the report; returns an exit code.

    Missing CSVs are reported per symbol; when no pair can be loaded the run
    exits with code ``0`` and a hint instead of raising.
    """
    args = parse_args(argv)
    config = BacktestConfig(
        _env_file=None,
        data_dir=args.data_dir or BacktestConfig().data_dir,
    )

    data_by_symbol: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}
    for pair in args.symbols:
        try:
            data_by_symbol[pair] = load_frames(config.data_dir, pair)
        except FileNotFoundError:
            # Report the very file names the loader expects: ``load_frames``
            # normalizes the pair (``ETH/USDT:USDT`` -> ``ETHUSDT``), so logging
            # the raw pair would point at files that never exist.
            contract = normalize_symbol(pair)
            logger.warning(
                "skipping {}: expected {}_5m.csv / {}_15m.csv in {}",
                pair, contract, contract, config.data_dir,
            )

    if not data_by_symbol:
        logger.error(
            "no data loaded from '{}'; run the data loader first "
            "(python -m bot.backtest.data_loader)",
            config.data_dir,
        )
        return 0

    result = run_backtest(data_by_symbol, config)
    _print_summary(result)

    output_path = Path(args.output) if args.output else (
        Path(config.reports_dir) / DEFAULT_REPORT_NAME
    )
    save_html_report(result, output_path)
    return 0


def main() -> int:
    """Module entry point used by ``python -m bot.backtest.report``."""
    return run_cli()


if __name__ == "__main__":  # pragma: no cover - CLI wiring
    raise SystemExit(main())
