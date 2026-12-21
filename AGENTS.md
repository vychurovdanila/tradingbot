# Makefab Trading Bot — Agent Protocol

## Silent Execution
- Work silently. Output only a brief bulleted summary at the end.
- No essays, no narration, no step-by-step commentary.
- Show results, diffs, and command output — not reasoning.

## Strict File Scope
- Read and edit ONLY the files explicitly listed in the task prompt.
- Never scan, read, or modify anything outside the declared scope.
- If a needed file is out of scope, stop and ask — do not assume.

## No Unsolicited Refactoring
- Do not refactor, rename, reformat, or "improve" code that was not requested.
- Touch only what the task requires; leave the rest untouched.

## Anti-Monolith
- Target under 600 lines per file; split into submodules only when adding major new features, NEVER spend extra turns trimming or condensing existing working code.

## Windows UTF-8 Safety
- Always pass `encoding="utf-8"` to Python file I/O (`open`, `read_text`, `write_text`).
- Never run inline `python -c` with complex quotes in PowerShell — use script files instead.

## Language
- English for code, comments, docstrings, and git commit messages.
- Russian for Telegram alerts, HTML reports, and UI text.

## Typing & Validation
- Strict type hints everywhere (functions, methods, variables where meaningful).
- Validate all configs and models via `pydantic` / `pydantic-settings`.

## Logging
- Structured `loguru` output to `stdout` (Portainer-ready).
- Optional file rotation: max `10 MB` per file x `5` files.

## Trading Guardrails
- Zero look-ahead bias: evaluate strictly on closed bars.
- `DRY_RUN: bool = True` by default.
- Risk isolation: all risk logic lives inside `bot/app/risk/`.
- Mandatory fees: `0.08%` per side (`0.16%` round-trip) fee + slippage in every backtest.

## Verification & Git
- Run `ruff check .` and `pytest` before committing.
- Atomic Conventional Commits, then `git push`.
