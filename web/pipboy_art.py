"""Quota-guarded Pip-Boy cover art generator for the SEO/GEO news portal.

Every news article on ``botbybit.ru`` owns a bespoke cover illustration drawn in
the Fallout Pip-Boy / Vault-Boy stencil style:

* the raw Hugging Face render already paints the final comic line art — the
  friendly round-shelled crab mascot with thick glowing ``#34d399``
  neon-emerald outlines, ``#05080f`` silhouette fills and a pure ``#000000``
  black backdrop — straight from the prompt, so no edge detection, inversion or
  re-colouring ever touches the artwork;
* :func:`stylize_to_transparent_pipboy_png` only keys out the *outer* dark
  backdrop border: a gentle flood-fill seeded from the four corners turns the
  uniform near-black margin into ``alpha=0`` with a 1 px feathered edge, while
  every emerald line and dark interior fill rendered by FLUX stays intact;
* :func:`generate_hf_pipboy_cover` calls the Hugging Face Serverless Inference
  router (``HF_TOKEN``, ordered ``HF_IMAGE_MODEL`` → ``FLUX.1-dev`` → ``SDXL``
  candidates, advancing on ``410``/``404``) through a strict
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
# Hugging Face Serverless Inference router for text-to-image. The deprecated
# ``black-forest-labs/FLUX.1-schnell`` endpoint now answers ``410 Gone`` (and
# some mirrors ``404``), so the renderer walks an ordered list of active models
# and advances to the next one whenever a model is reported missing.
_HF_ROUTER_BASE: Final[str] = "https://router.huggingface.co/hf-inference/models"

# Ordered fallback chain. :envvar:`HF_IMAGE_MODEL` (when set) is tried first so
# operators can pin or experiment without a code change; the two active
# ``hf-inference`` models then act as production fallbacks.
_DEFAULT_HF_IMAGE_MODELS: Final[tuple[str, ...]] = (
    "black-forest-labs/FLUX.1-dev",
    "stabilityai/stable-diffusion-xl-base-1.0",
)


def _hf_image_models() -> tuple[str, ...]:
    """Return the ordered image-model candidates for this process.

    :envvar:`HF_IMAGE_MODEL` overrides the default chain when it is set to a
    non-empty value; the active ``hf-inference`` models are always appended as
    fallbacks (deduplicated, order preserved) so a misconfigured override can
    never leave the renderer without a working model.
    """
    override = os.getenv("HF_IMAGE_MODEL", "").strip()
    candidates: list[str] = [override] if override else []
    candidates.extend(_DEFAULT_HF_IMAGE_MODELS)
    ordered: list[str] = []
    for model in candidates:
        if model not in ordered:
            ordered.append(model)
    return tuple(ordered)


# The primary model (kept for the PNG ``Software`` metadata and callers that
# reference it directly); it mirrors the first candidate in the chain.
HF_COVER_MODEL: Final[str] = _DEFAULT_HF_IMAGE_MODELS[0]


def _hf_cover_url(model: str) -> str:
    """Return the Serverless Inference router URL for ``model``."""
    return f"{_HF_ROUTER_BASE}/{model}"

# Character/style contract: the HF image model renders the finished comic line
# art itself (our friendly round-shelled crab mascot — bare crab, no clothes, no
# jumpsuit, no humans), so the post-processor never has to invent edges. The
# scene description from the article is appended AFTER this block.
PIPBOY_PROMPT_PREFIX: Final[str] = (
    "Fallout 3 Pip-Boy monochrome retro comic line art illustration of a "
    "friendly round-shelled crab mascot with big eyes on short stalks, wide "
    "smile, two large raised curved pincer claws, and three segmented legs per "
    "side (bare crab anatomy, no clothes, no jumpsuit, no humans), solid "
    "#05080f silhouette fill, thick glowing #34d399 neon-emerald comic "
    "outlines on pure solid #000000 black background, flat 2D vector stencil "
    "style, zero 3D, zero text. Scene: "
)

# Working resolution of the post-processor (covers are square thumbnails).
_COVER_SIZE: Final[tuple[int, int]] = (1024, 1024)

# Crop that removes the outer margin before the square fit.
_CROP_INSET_PX: Final[int] = 2

# Gentle outer-backdrop key: a pixel belongs to the backdrop flood-fill when its
# plain RGB sum is below this threshold (uniform near-black ``#05080f`` /
# ``#000000`` margin). The emerald ``#34d399`` outlines sum to 496 and every
# dark interior fill is enclosed by those outlines, so neither is ever touched.
_BACKDROP_SUM_MAX: Final[int] = 35
# Rows/columns that are almost entirely backdrop are treated as transparent so
# a faint FLUX vignette or JPEG halo on the very edge never survives the key.
_EDGE_BACKDROP_RATIO: Final[float] = 0.95

# 1 px feathered edge on the keyed backdrop (soft comic JPEG artefacts).
_FEATHER_RADIUS: Final[float] = 1.0
# Extra 8-connected diagonals for a robust corner flood-fill: real backdrop is
# legitimately continuous through diagonals, so it must not be blocked by them.
_DIAGONAL_PX: Final[tuple[tuple[int, int], ...]] = ((1, 1), (1, -1), (-1, 1), (-1, -1))

# --- Quota / request policy --------------------------------------------------
DEFAULT_DAILY_LIMIT: Final[int] = 15
QUOTA_FILE_NAME: Final[str] = ".daily_quota.json"
_TOKEN_ENV: Final[str] = "HF_TOKEN"
_INFERENCE_TIMEOUT: Final[float] = 90.0
_ACCEPT_HEADER: Final[str] = "image/png"
# Errors worth one extra attempt (model cold start / transient overload).
_RETRYABLE_STATUSES: Final[frozenset[int]] = frozenset({429, 503})
# Statuses that mean "this model is unavailable": ``410`` is the deprecated
# ``FLUX.1-schnell`` endpoint and ``404`` signals an unknown/removed repo. Both
# advance the walk to the next candidate model instead of giving up.
_MODEL_MISSING_STATUSES: Final[frozenset[int]] = frozenset({404, 410})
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
    """Return the FLUX prompt: the crab-mascot style contract plus the scene.

    The prefix pins the friendly round-shelled crab mascot, its neon-emerald
    comic line art and the pure-black backdrop so
    :func:`stylize_to_transparent_pipboy_png` only has to key out the outer
    background — FLUX renders the finished artwork itself.
    """
    scene = " ".join((scene_prompt or "").split())
    fallback = "the friendly crab mascot raising its pincer claws over a candlestick chart"
    return f"{PIPBOY_PROMPT_PREFIX}{scene or fallback}."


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


def _backdrop_mask(rgb: Image.Image) -> Image.Image:
    """Return an ``L`` mask marking backdrop *candidates* (``255``).

    A pixel is a backdrop candidate when its plain ``R + G + B`` sum is below
    :data:`_BACKDROP_SUM_MAX` — far darker than the ``#34d399`` emerald outlines
    (sum 496) and darker than any lit interior fill. The three bands are added
    with a saturating ``ImageChops.add`` so the sum simply clamps at ``255``.
    No blur or median pass is applied: the threshold is exact, so a thin emerald
    line is never eroded and isolated singular pixels cannot open a false
    channel through the mask.
    """
    red, green, blue = rgb.split()
    summed = ImageChops.add(ImageChops.add(red, green), blue)
    return summed.point(lambda v: 255 if v < _BACKDROP_SUM_MAX else 0)


def _corner_flood_fill(backdrop: Image.Image) -> Image.Image:
    """Return the backdrop pixels connected to any frame corner (``255``).

    ``backdrop`` is a black/white ``L`` mask (``255`` = backdrop candidate). An
    iterative 8-connected fill seeded from the four corners keeps only the
    *outer* margin, so a dark interior fill enclosed by the emerald outlines is
    never selected and therefore never erased.
    """
    width, height = backdrop.size
    pixels = backdrop.load()
    reachable = Image.new("L", (width, height), 0)
    reach = reachable.load()
    stack: list[tuple[int, int]] = []

    def push(x: int, y: int) -> None:
        if pixels[x, y] == 255 and not reach[x, y]:
            reach[x, y] = 255
            stack.append((x, y))

    push(0, 0)
    push(width - 1, 0)
    push(0, height - 1)
    push(width - 1, height - 1)
    neighbours = ((1, 0), (-1, 0), (0, 1), (0, -1), *_DIAGONAL_PX)
    while stack:
        x, y = stack.pop()
        for dx, dy in neighbours:
            nx, ny = x + dx, y + dy
            if 0 <= nx < width and 0 <= ny < height:
                push(nx, ny)
    return reachable


def _edge_backdrop(reach: Image.Image) -> Image.Image:
    """Return the near-solid backdrop rows/columns of the keyed border (``255``).

    A faint FLUX vignette can leave a slightly brighter halo on the outermost
    row/column; when such an edge is at least :data:`_EDGE_BACKDROP_RATIO` keyed
    backdrop it is promoted to transparent so the cover has no stray opaque rim.
    """
    width, height = reach.size
    pixels = reach.load()
    promoted = Image.new("L", (width, height), 0)
    prom = promoted.load()

    solid_rows = [
        y for y in range(height)
        if sum(1 for x in range(width) if pixels[x, y] == 255) / width >= _EDGE_BACKDROP_RATIO
    ]
    solid_cols = [
        x for x in range(width)
        if sum(1 for y in range(height) if pixels[x, y] == 255) / height >= _EDGE_BACKDROP_RATIO
    ]
    for y in solid_rows:
        for x in range(width):
            if pixels[x, y] == 255:
                prom[x, y] = 255
    for x in solid_cols:
        for y in range(height):
            if pixels[x, y] == 255:
                prom[x, y] = 255
    return promoted


def stylize_to_transparent_pipboy_png(raw_bytes: bytes) -> bytes:
    """Key out only the *outer* backdrop of a finished FLUX render.

    The HF image model already returns the final Pip-Boy comic line art of the
    crab mascot (thick ``#34d399`` emerald outlines, ``#05080f`` silhouette
    fills, pure ``#000000`` backdrop), so this pass is deliberately non-destructive:

    1. the render is fitted onto the square :data:`_COVER_SIZE` canvas;
    2. :func:`_backdrop_mask` marks the uniform near-black margin
       (``R + G + B < 35``) and :func:`_corner_flood_fill` keeps only the part of
       it connected to the frame corners — that is the outer border;
    3. near-solid backdrop edges are promoted (:func:`_edge_backdrop`), the
       border is softened by a 1 px feather and becomes ``alpha=0``.

    No edge detection, inversion or re-colouring is ever applied: every emerald
    line and dark interior fill rendered by FLUX survives untouched. Returns the
    encoded PNG bytes of the square cover. Raises
    ``UnidentifiedImageError``/``OSError`` when ``raw_bytes`` cannot be decoded
    (callers swallow that gracefully).
    """
    canvas = _prepare_canvas(raw_bytes)
    rgb = canvas.convert("RGB")

    outer = _corner_flood_fill(_backdrop_mask(rgb))
    outer = _edge_backdrop(outer)
    # 1 px feathered halo so the keyed border blends softly into the page.
    outer = outer.filter(ImageFilter.GaussianBlur(_FEATHER_RADIUS))
    alpha = Image.eval(outer, lambda v: 255 - v)

    out = canvas.copy()
    out.putalpha(alpha)

    metadata = PngInfo()
    metadata.add_text("Software", f"Hugging Face {HF_COVER_MODEL} + Pillow backdrop keyer")
    metadata.add_text("Style", "FLUX crab mascot line art, outer backdrop keyed to alpha=0")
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


async def _post_image(
    session: aiohttp.ClientSession,
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str],
    timeout: aiohttp.ClientTimeout,
) -> tuple[bytes | None, int]:
    """POST ``payload`` to ``url``; return ``(image_bytes, status)``.

    One extra attempt is made on the statuses in :data:`_RETRYABLE_STATUSES`
    (model cold start / temporary overload, including the ``x-wait-for-model``
    estimate). ``image_bytes`` is ``None`` on any failure; the caller inspects
    ``status`` to decide between advancing to the next model and giving up.
    """
    for attempt in range(2):
        try:
            async with session.post(
                url, json=payload, headers=headers, timeout=timeout
            ) as response:
                body = await response.read()
                if response.status == 200:
                    return _extract_image_payload(
                        body, response.headers.get("Content-Type", "")
                    ), response.status
                logger.warning(
                    "pipboy art: HF inference returned {}: {}",
                    response.status,
                    _error_detail(body),
                )
                if response.status not in _RETRYABLE_STATUSES or attempt:
                    return None, response.status
        except (TimeoutError, aiohttp.ClientError, OSError) as exc:
            logger.warning("pipboy art: HF inference transport error: {}", exc)
            if attempt:
                return None, 0
        if attempt == 0:
            await asyncio.sleep(_DEFAULT_RETRY_DELAY_SECONDS)
    return None, 0


async def _request_image(
    session: aiohttp.ClientSession, prompt: str, token: str
) -> bytes | None:
    """POST ``prompt`` to the HF router and return the raw image bytes.

    Walks the ordered candidates from :func:`_hf_image_models` (``HF_IMAGE_MODEL``
    first when set, then ``FLUX.1-dev`` / ``SDXL``) and advances to the next model
    whenever the server reports it missing (:data:`_MODEL_MISSING_STATUSES`, i.e.
    the deprecated ``FLUX.1-schnell`` ``410`` or an unknown-repo ``404``). Any
    other failure returns ``None`` so the caller conserves the daily quota.
    """
    payload = {"inputs": prompt}
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": _ACCEPT_HEADER,
        "Content-Type": "application/json",
    }
    timeout = aiohttp.ClientTimeout(total=_INFERENCE_TIMEOUT)
    models = _hf_image_models()
    for index, model in enumerate(models):
        raw, status = await _post_image(
            session, _hf_cover_url(model), payload, headers, timeout
        )
        if raw is not None:
            return raw
        if status in _MODEL_MISSING_STATUSES and index < len(models) - 1:
            logger.warning(
                "pipboy art: model {} unavailable (HTTP {}); trying next candidate",
                model,
                status,
            )
            continue
        return None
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

    The daily counter is incremented in :data:`QUOTA_FILE_NAME` only *after* the
    stylized PNG is written to disk, so a failed or unauthorized request
    (``401``/``403``/``429``/``5xx``/transport error) never consumes a unit.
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
    # The daily quota is consumed ONLY once the cover is fully produced and
    # persisted: a ``401``/``403``/``429``/``5xx`` response, a transport error or
    # an undecodable payload must never burn a unit, so a transient Hugging Face
    # outage can be retried for free.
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
    # Charge the ledger last: the counter now tracks *successful* covers only.
    _write_quota(out_dir, today, spend + 1)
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

