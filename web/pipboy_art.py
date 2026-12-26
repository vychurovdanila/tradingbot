"""Quota-guarded Pip-Boy cover art generator for the SEO/GEO news portal.

Every news article on ``botbybit.ru`` owns a bespoke cover illustration drawn in
the Fallout Pip-Boy / Vault-Boy stencil style:

* the raw Hugging Face FLUX.1-schnell render is requested with a flat black
  background (``#05080f``), so the ``Pillow`` post-processor can key it out;
* :func:`stylize_to_transparent_pipboy_png` turns the render into a *transparent*
  RGBA PNG — backdrop pixels become ``alpha=0``, all foreground ink becomes the
  deep obsidian silhouette fill (``#05080f``) and a crisp neon-emerald
  (``#34d399``) comic outline is drawn around every silhouette (exactly the
  two-colour look of the shipped ``_preview_pipboy.html`` reference);
* :func:`generate_hf_pipboy_cover` calls the Hugging Face Serverless Inference
  router (``HF_TOKEN``, ``black-forest-labs/FLUX.1-schnell``) through a strict
  daily quota (:data:`DEFAULT_DAILY_LIMIT` generations per UTC day, persisted in
  ``out_dir / ".daily_quota.json"``) and caches the finished PNG as
  ``out_dir / f"{slug}.png"`` so a slug is generated exactly once.

The module never raises: a missing token, an exhausted quota, a transport or
HTTP failure, or an undecodable payload all degrade to ``None`` so the portal
simply serves ``404`` (and hides the ``<img>``) until a cover exists.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import io
import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import aiohttp
from loguru import logger
from PIL import Image, ImageChops, ImageFilter, ImageOps
from PIL.PngImagePlugin import PngInfo

__all__ = [
    "DEFAULT_DAILY_LIMIT",
    "HF_COVER_MODEL",
    "build_scene_prompt",
    "generate_hf_pipboy_cover",
    "generate_missing_covers",
    "pipboy_cover_path",
    "stylize_to_transparent_pipboy_png",
]

# --- Style contract ---------------------------------------------------------
# Hugging Face Serverless Inference router for FLUX.1-schnell text-to-image.
HF_COVER_MODEL: Final[str] = "black-forest-labs/FLUX.1-schnell"
HF_COVER_URL: Final[str] = f"https://router.huggingface.co/hf-inference/models/{HF_COVER_MODEL}"

# Flat 2D stencil prompt suffix: black backdrop for the chroma key, a single
# ink colour so the post-processor owns the palette, no text or shading.
PIPBOY_PROMPT_PREFIX: Final[str] = (
    "Flat 2D comic stencil illustration in Vault-Boy / Pip-Boy style, thick "
    "clean outlines, single-colour black ink on a pure black background "
    "#05080f, high contrast, no gradients, no shading, no text, no watermark, "
    "no frame, centred composition, generous empty margin. Scene: "
)

# Obsidian silhouette fill and neon-emerald outline (Pip-Boy reference palette).
SILHOUETTE_RGB: Final[tuple[int, int, int]] = (5, 8, 15)
OUTLINE_RGB: Final[tuple[int, int, int]] = (52, 211, 153)

# Backdrop key thresholds: pixels brighter than ``_BG_ALPHA_HIGH`` are ink,
# pixels darker than ``_BG_ALPHA_LOW`` are the keyed-out backdrop (a two-step
# ramp so the antialiased FLUX edges keep a clean, comic-style hard boundary).
_BG_ALPHA_HIGH: Final[int] = 210
_BG_ALPHA_LOW: Final[int] = 130

# Plausible artwork coverage of the frame (0..1). Outside this window the
# backdrop polarity is considered inverted and flipped by ``_artwork_mask``.
_MIN_COVERAGE: Final[float] = 0.005
_MAX_COVERAGE: Final[float] = 0.90

# Working resolution of the post-processor (covers are square thumbnails).
_COVER_SIZE: Final[tuple[int, int]] = (1024, 1024)

# Crop that removes the outer margin before the square fit.
_CROP_INSET_PX: Final[int] = 2

# Outline rendering: dilate the filled mask by ``_OUTLINE_STROKE_PX`` and blur
# the dilation for rounded, comic-book stroke corners.
_OUTLINE_STROKE_PX: Final[int] = 2
_OUTLINE_BLUR: Final[float] = 0.9
_OUTLINE_INK_THRESHOLD: Final[int] = 20

# Hue/saturation window (0..255 scale) for "coloured ink" detection.
_INK_VALUE_MIN: Final[int] = 70
_INK_SATURATION_MIN: Final[int] = 40

# --- Quota / request policy --------------------------------------------------
DEFAULT_DAILY_LIMIT: Final[int] = 15
QUOTA_FILE_NAME: Final[str] = ".daily_quota.json"
_TOKEN_ENV: Final[str] = "HF_TOKEN"
_INFERENCE_TIMEOUT: Final[float] = 90.0
_ACCEPT_HEADER: Final[str] = "image/png"
# Errors worth one extra attempt (FLUX cold start / transient overload).
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({429, 503})
_DEFAULT_RETRY_DELAY_SECONDS: Final[float] = 4.0

_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")


# --- public helpers ---------------------------------------------------------
def sanitize_slug(slug: str) -> str:
    """Return ``slug`` reduced to a safe, lowercase, hyphenated file stem.

    Slugs arrive from the SQLite article store (already transliterated), but the
    HTTP endpoint accepts arbitrary user input, so every value is normalised
    before it is ever joined into a filesystem path.
    """
    cleaned = _SLUG_RE.sub("-", (slug or "").strip().lower()).strip("-")
    return cleaned[:120]


def pipboy_cover_path(out_dir: Path, slug: str) -> Path:
    """Return the cached cover path ``out_dir / f"{slug}.png"`` (may not exist)."""
    return Path(out_dir) / f"{sanitize_slug(slug)}.png"


def build_scene_prompt(scene_prompt: str) -> str:
    """Return the FLUX prompt: the flat stencil suffix plus ``scene_prompt``.

    The suffix pins the flat 2D Vault-Boy / Pip-Boy look and the pure-black
    backdrop so :func:`stylize_to_transparent_pipboy_png` can key it out.
    """
    scene = " ".join((scene_prompt or "").split())
    return f"{PIPBOY_PROMPT_PREFIX}{scene or 'a calm crypto trader silhouette'}."


# --- post-processing --------------------------------------------------------
def _prepare_canvas(raw_bytes: bytes) -> Image.Image:
    """Decode ``raw_bytes`` and fit it onto a square RGBA canvas.

    The outer uniform border (FLUX often pads the frame) is trimmed first, then
    the artwork is contained in :data:`_COVER_SIZE` so the silhouette is centred
    with a generous empty margin inside the transparent thumbnail.
    """
    with Image.open(io.BytesIO(raw_bytes)) as opened:
        source = opened.convert("RGB")
    inset = min(_CROP_INSET_PX, min(source.size) // 4)
    if inset > 0:
        width, height = source.size
        source = source.crop((inset, inset, width - inset, height - inset))
    fitted = ImageOps.contain(source, _COVER_SIZE, method=Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", _COVER_SIZE, (0, 0, 0, 0))
    offset = (
        (_COVER_SIZE[0] - fitted.width) // 2,
        (_COVER_SIZE[1] - fitted.height) // 2,
    )
    canvas.paste(fitted.convert("RGBA"), offset)
    return canvas


def _foreground_mask(rgb: Image.Image) -> Image.Image:
    """Return ``255`` where the artwork (silhouette ink) lies, ``0`` on backdrop.

    FLUX renders the stencil on the pure-black ``#05080f`` backdrop, so a
    luminance ramp separates the two: pixels at/above :data:`_BG_ALPHA_HIGH`
    are bright ink (``255``), pixels at/below :data:`_BG_ALPHA_LOW` are the
    keyed-out backdrop (``0``), and the two-step ramp between keeps comic-crisp
    edges on the antialiased border. Saturated/bright coloured accents are
    added so loud colours FLUX may paint are never keyed out. A light median
    pass removes isolated single-pixel speckle, and :func:`_artwork_mask` keeps
    the result plausible (an all-ink frame is re-keyed) so the keyed artwork is
    always what ends up outlined.
    """
    luminance = rgb.convert("L").filter(ImageFilter.MedianFilter(size=3))
    high, low = _BG_ALPHA_HIGH, max(_BG_ALPHA_LOW, _BG_ALPHA_HIGH - 1)

    def ramp(value: float) -> float:
        if value >= high:
            return 255.0
        if value <= low:
            return 0.0
        return (value - low) / (high - low) * 255.0

    mask = luminance.point(ramp).convert("L")
    _, saturation, value = rgb.convert("HSV").split()
    accents = ImageChops.multiply(
        value.point(lambda v: 255 if v >= _INK_VALUE_MIN else 0),
        saturation.point(lambda v: 255 if v >= _INK_SATURATION_MIN else 0),
    )
    return _clean_mask(ImageChops.lighter(mask, accents))


def _artwork_mask(rgb: Image.Image) -> Image.Image:
    """Return the foreground mask with an automatic backdrop-polarity guard.

    The stencil contract is dark backdrop + bright ink, but a render (or a test
    fixture) may invert that. The mask is judged by its artwork coverage: a
    believable foreground covers between :data:`_MIN_COVERAGE` and
    :data:`_MAX_COVERAGE` of the frame. When it is implausibly saturated
    (``>`` :data:`_MAX_COVERAGE`) the backdrop polarity is flipped, and when the
    foreground is implausibly sparse (``<`` :data:`_MIN_COVERAGE`) the inverted
    mask is preferred if it covers more — so the silhouette (and therefore its
    emerald outline) always survives the transparent key.
    """
    mask = _foreground_mask(rgb)
    coverage = _coverage(mask)
    if coverage <= _MAX_COVERAGE and coverage >= _MIN_COVERAGE:
        return mask
    inverted = ImageChops.invert(mask)
    if coverage > _MAX_COVERAGE:
        return inverted
    return inverted if _coverage(inverted) > coverage else mask


def _coverage(mask: Image.Image) -> float:
    """Return the fraction (``0.0``..``1.0``) of ``mask`` painted white."""
    histogram = mask.histogram()
    total = sum(histogram)
    if not total:
        return 0.0
    return histogram[255] / total


def _round_mask(mask: Image.Image, radius: int) -> Image.Image:
    """Grow ``mask`` by ``radius`` px using two stacked 3x3 max filters."""
    grown = mask
    for _ in range(max(1, radius)):
        grown = grown.filter(ImageFilter.MaxFilter(size=3))
    return grown


def _clean_mask(mask: Image.Image) -> Image.Image:
    """Snap a soft mask to hard black/white and drop single-pixel speckle."""
    hard = mask.point(lambda v: 255 if v >= _OUTLINE_INK_THRESHOLD else 0)
    return hard.filter(ImageFilter.MedianFilter(size=3))


def stylize_to_transparent_pipboy_png(raw_bytes: bytes) -> bytes:
    """Turn a raw FLUX render into a transparent Pip-Boy RGBA PNG.

    The pipeline mirrors the shipped ``_preview_pipboy.html`` artwork:

    1. dark background pixels are keyed out to full transparency (``alpha=0``);
    2. every silhouette is dilated by :data:`_OUTLINE_STROKE_PX` px and painted
       with the neon-emerald :data:`OUTLINE_RGB` (``#34d399``);
    3. the outline's interior is filled with the obsidian
       :data:`SILHOUETTE_RGB` (``#05080f``) silhouette colour;
    4. an :data:`_OUTLINE_BLUR` Gaussian pass rounds the stroke corners.

    Returns the encoded PNG bytes of the square :data:`_COVER_SIZE` cover whose
    ``alpha`` is ``0`` on the background and ``255`` on the artwork. Raises
    ``UnidentifiedImageError``/``OSError`` when ``raw_bytes`` cannot be decoded
    (callers swallow that gracefully).
    """
    canvas = _prepare_canvas(raw_bytes)
    rgb = canvas.convert("RGB")
    ink = _artwork_mask(rgb)

    # Emerald comic outline: the ink dilated by the stroke width, over the
    # original ink so the stroke never eats into the silhouette.
    outline_alpha = _round_mask(ink, _OUTLINE_STROKE_PX)
    outline_alpha = ImageChops.lighter(outline_alpha, ink)
    outline_alpha = outline_alpha.filter(ImageFilter.GaussianBlur(_OUTLINE_BLUR)).point(
        lambda v: 255 if v >= _OUTLINE_INK_THRESHOLD else 0
    )

    # Obsidian silhouette interior: the ink with the emerald stroke removed.
    fill_alpha = ink.filter(ImageFilter.MinFilter(size=2 * _OUTLINE_STROKE_PX + 1))

    out = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    out.paste(Image.new("RGBA", canvas.size, (*OUTLINE_RGB, 255)), (0, 0), outline_alpha)
    out.paste(Image.new("RGBA", canvas.size, (*SILHOUETTE_RGB, 255)), (0, 0), fill_alpha)

    # Final key: everything that is not artwork becomes fully transparent
    # (``alpha=0``) and the remaining artwork alpha is hard 0/255, so the PNG
    # composites cleanly on any page background.
    keep = ImageChops.lighter(outline_alpha, fill_alpha).point(
        lambda v: 255 if v >= _OUTLINE_INK_THRESHOLD else 0
    )
    out.putalpha(keep)

    metadata = PngInfo()
    metadata.add_text("Software", f"Hugging Face {HF_COVER_MODEL} + Pillow Pip-Boy stylizer")
    metadata.add_text("Style", "transparent #05080f silhouette with #34d399 comic outline")
    buffer = io.BytesIO()
    out.save(buffer, format="PNG", optimize=True, pnginfo=metadata)
    return buffer.getvalue()


# --- daily quota ------------------------------------------------------------
def _quota_path(out_dir: Path) -> Path:
    """Return the JSON quota ledger path for ``out_dir``."""
    return Path(out_dir) / QUOTA_FILE_NAME


def _read_quota(out_dir: Path, today: str) -> int:
    """Return how many generations were spent on the UTC ``today`` date.

    A missing, unreadable or stale ledger (another day) counts as ``0`` so a
    fresh day always starts with the full allowance.
    """
    try:
        payload = json.loads(_quota_path(out_dir).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(payload, dict) or str(payload.get("date")) != today:
        return 0
    try:
        return max(0, int(payload.get("count", 0)))
    except (TypeError, ValueError):
        return 0


def _write_quota(out_dir: Path, today: str, count: int) -> None:
    """Persist the quota ledger for ``today`` (best effort, never raises)."""
    ledger = {"date": today, "count": max(0, int(count))}
    try:
        _quota_path(out_dir).write_text(json.dumps(ledger), encoding="utf-8")
    except OSError as exc:  # pragma: no cover - read-only volume
        logger.warning("pipboy art: quota ledger not writable: {}", exc)


def quota_remaining(out_dir: Path, daily_limit: int = DEFAULT_DAILY_LIMIT) -> int:
    """Return how many covers may still be generated today (never negative)."""
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    return max(0, int(daily_limit) - _read_quota(out_dir, today))


# --- Hugging Face request ---------------------------------------------------
def _extract_image_payload(body: bytes, content_type: str) -> bytes | None:
    """Return raw image bytes from a Hugging Face body (image or base64 JSON).

    The router normally answers with ``image/png`` bytes, but some deployments
    wrap the result as ``[{"generated_image": "<base64>", ...}]`` or as a plain
    base64 string; both shapes are decoded so one quota unit is never wasted.
    """
    if body[:8] == b"\x89PNG\r\n\x1a\n" or content_type.startswith("image/"):
        return body
    try:
        payload: Any = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if isinstance(payload, dict):
        payload = payload.get("generated_image") or payload.get("image")
    if not isinstance(payload, str) or not payload:
        return None
    encoded = payload.split(",", 1)[-1] if payload.startswith("data:") else payload
    try:
        return base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        return None


def _error_detail(body: bytes) -> str:
    """Return a short, log-safe description of a failed HF response body."""
    text = " ".join(body.decode("utf-8", errors="replace").split())
    return text[:200]


async def _request_image(
    session: aiohttp.ClientSession, prompt: str, token: str
) -> bytes | None:
    """POST ``prompt`` to the FLUX router and return the raw image bytes.

    One extra attempt is made on the statuses in :data:`_RETRYABLE_STATUSES`
    (FLUX cold start / temporary overload, including the ``x-wait-for-model``
    estimate). Any other failure returns ``None`` so the caller conserves the
    daily quota.
    """
    payload = {"inputs": prompt}
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": _ACCEPT_HEADER,
        "Content-Type": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=_INFERENCE_TIMEOUT)
    for attempt in range(2):
        try:
            async with session.post(
                HF_COVER_URL, json=payload, headers=headers, timeout=timeout
            ) as response:
                body = await response.read()
                if response.status == 200:
                    return _extract_image_payload(
                        body, response.headers.get("Content-Type", "")
                    )
                logger.warning(
                    "pipboy art: HF inference returned {}: {}",
                    response.status,
                    _error_detail(body),
                )
                if response.status not in _RETRYABLE_STATUSES or attempt:
                    return None
        except (TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.warning("pipboy art: HF inference transport error: {}", exc)
            if attempt:
                return None
        if attempt == 0:
            await asyncio.sleep(_DEFAULT_RETRY_DELAY_SECONDS)
    return None


async def generate_hf_pipboy_cover(
    slug: str,
    scene_prompt: str,
    out_dir: Path,
    daily_limit: int = DEFAULT_DAILY_LIMIT,
) -> Path | None:
    """Generate and cache ``out_dir / f"{slug}.png"`` within the daily quota.

    Returns the cached PNG path (an existing cover is reused for free), or
    ``None`` when :envvar:`HF_TOKEN` is unset, the daily quota
    (:data:`DEFAULT_DAILY_LIMIT` covers per UTC day, tracked in
    :data:`QUOTA_FILE_NAME`) is exhausted, the request fails, or the payload is
    not a decodable image. Never raises.
    """
    out_dir = Path(out_dir)
    target = pipboy_cover_path(out_dir, slug)
    if target.exists():
        return target
    token = os.getenv(_TOKEN_ENV, "").strip()
    if not token:
        logger.info("pipboy art: {} is unset; skipping cover for {}", _TOKEN_ENV, slug)
        return None

    today = datetime.now(UTC).strftime("%Y-%m-%d")
    spend = _read_quota(out_dir, today)
    if spend >= int(daily_limit):
        logger.info("pipboy art: daily quota of {} covers exhausted", daily_limit)
        return None

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:  # pragma: no cover - read-only volume
        logger.warning("pipboy art: cover directory unavailable: {}", exc)
        return None

    async with aiohttp.ClientSession() as session:
        raw = await _request_image(session, build_scene_prompt(scene_prompt), token)
    # Every request that actually reached the model spends one quota unit, so a
    # failed render can never be retried past the daily cap by a restart loop.
    _write_quota(out_dir, today, spend + 1)
    if not raw:
        return None
    try:
        png = stylize_to_transparent_pipboy_png(raw)
    except (ValueError, OSError) as exc:
        logger.warning("pipboy art: cannot stylize cover for {}: {}", slug, exc)
        return None
    try:
        target.write_bytes(png)
    except OSError as exc:  # pragma: no cover - read-only volume
        logger.warning("pipboy art: cover file not writable: {}", exc)
        return None
    logger.info("pipboy art: cached cover {}", target.name)
    return target


async def generate_missing_covers(
    articles: list[dict[str, Any]],
    out_dir: Path,
    daily_limit: int = DEFAULT_DAILY_LIMIT,
    *,
    delay_seconds: float = 0.0,
) -> list[Path]:
    """Generate covers for ``articles`` that have none, never exceeding quota.

    Each article contributes its ``slug`` plus a scene hint (``image_prompt``,
    ``scene_prompt`` or the article ``title``). The gentle loop stops as soon as
    the daily quota runs out, so a large backlog is spread over several days.
    Returns the covers that were created.
    """
    created: list[Path] = []
    if not os.getenv(_TOKEN_ENV, "").strip():
        return created
    for article in articles:
        slug = sanitize_slug(str(article.get("slug") or ""))
        if not slug or pipboy_cover_path(out_dir, slug).exists():
            continue
        if quota_remaining(out_dir, daily_limit) <= 0:
            logger.info("pipboy art: quota reached; deferring remaining covers")
            break
        scene = str(
            article.get("image_prompt")
            or article.get("scene_prompt")
            or f"editorial illustration for the article '{article.get('title', '')}'"
        )
        if created and delay_seconds > 0:
            await asyncio.sleep(delay_seconds)
        path = await generate_hf_pipboy_cover(slug, scene, out_dir, daily_limit)
        if path is not None:
            created.append(path)
    return created

