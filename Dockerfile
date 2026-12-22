# syntax=docker/dockerfile:1
# Production image for the Makefab live Strategy v4.5 trading bot.

FROM python:3.11-slim

# Keep Python output unbuffered so logs stream straight to Portainer.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Install runtime-only dependencies first (excluding heavy dev/plotting extras)
# so this layer stays cached across source-only changes and builds stay fast.
RUN pip install --no-cache-dir "numpy==1.26.4" "pandas==2.2.3" ccxt pydantic pydantic-settings loguru aiohttp

COPY bot ./bot

# Writable volumes for live SQLite state and rotated logs (mounted by compose).
RUN mkdir -p /app/data/live /app/logs

CMD ["python", "-m", "bot.main"]
