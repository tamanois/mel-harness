"""Image preparation for vision inputs.

Every source — local path, HTTP(S) URL or ``data:`` URL — is decoded, EXIF-corrected,
scaled down to ``max_side`` and re-encoded as a ``data:`` URL. Providers therefore
never fetch remote resources themselves, and callers cannot accidentally ship a
multi-megapixel photo (or a raw URL that a CDN may block).
"""

from __future__ import annotations

import base64
import binascii
import io
import logging
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from core.errors import LLMImageError

logger = logging.getLogger(__name__)

DEFAULT_MAX_SIDE = 1568
DEFAULT_JPEG_QUALITY = 85
DEFAULT_DOWNLOAD_TIMEOUT = 20
DEFAULT_MAX_DOWNLOAD_BYTES = 20 * 1024 * 1024

# Browser-like UA plus the metadata real browsers send; many CDNs reject
# unknown clients with 403 before serving the image.
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

_DOWNLOAD_HEADERS = {
    "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
}

_CHUNK_SIZE = 64 * 1024


def is_http_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def is_data_url(source: str) -> bool:
    return source.startswith("data:")


def prepare_image(
    source: str | Path,
    *,
    max_side: int = DEFAULT_MAX_SIDE,
    quality: int = DEFAULT_JPEG_QUALITY,
    timeout: int = DEFAULT_DOWNLOAD_TIMEOUT,
    max_download_bytes: int = DEFAULT_MAX_DOWNLOAD_BYTES,
    user_agent: str = DEFAULT_USER_AGENT,
) -> str:
    """Return ``source`` as a resized ``data:`` URL.

    Raises :class:`models.errors.LLMImageError` for unreadable sources,
    non-image payloads and oversized downloads.
    """
    label = _source_label(source)
    started = time.perf_counter()
    raw = _load_bytes(
        source,
        timeout=timeout,
        max_download_bytes=max_download_bytes,
        user_agent=user_agent,
    )

    try:
        from PIL import Image, ImageOps
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        logger.error("pillow missing while preparing image source=%s", label)
        raise LLMImageError(
            "Pillow is required for image inputs; run pip install -r requirements.txt",
            original=exc,
        ) from exc

    try:
        with Image.open(io.BytesIO(raw)) as image:
            image.seek(0)  # first frame of animated formats
            logger.debug(
                "image opened source=%s format=%s mode=%s size=%dx%d",
                label,
                image.format,
                image.mode,
                image.size[0],
                image.size[1],
            )
            transposed = ImageOps.exif_transpose(image)
            source_size = transposed.size
            resized = max(source_size) > max_side
            if resized:
                transposed.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            output_size = transposed.size
            payload, mime = _encode(transposed, quality)
    except LLMImageError:
        raise
    except Exception as exc:  # noqa: BLE001 - decode failures become LLMImageError
        logger.warning("image failed source=%s: %s: %s", label, type(exc).__name__, exc)
        raise LLMImageError(
            f"cannot process image {label}: {type(exc).__name__}: {exc}", original=exc
        ) from exc

    logger.info(
        "image prepared source=%s source_size=%dx%d output_size=%dx%d resized=%s "
        "mime=%s raw_bytes=%d encoded_bytes=%d duration_ms=%.0f",
        label,
        source_size[0],
        source_size[1],
        output_size[0],
        output_size[1],
        resized,
        mime,
        len(raw),
        len(payload),
        (time.perf_counter() - started) * 1000,
    )
    return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"


def image_part(source: str | Path, **options: Any) -> dict[str, Any]:
    """OpenAI-compatible content part for ``source``."""
    return {"type": "image_url", "image_url": {"url": prepare_image(source, **options)}}


def _load_bytes(
    source: str | Path,
    *,
    timeout: int,
    max_download_bytes: int,
    user_agent: str,
) -> bytes:
    if isinstance(source, Path):
        return _read_file(source)
    if is_data_url(source):
        return _decode_data_url(source)
    if is_http_url(source):
        return _download(
            source,
            timeout=timeout,
            max_download_bytes=max_download_bytes,
            user_agent=user_agent,
        )
    return _read_file(Path(source).expanduser())


def _read_file(path: Path) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        logger.warning("image read failed path=%s: %s", path, exc)
        raise LLMImageError(f"cannot read image file {path}: {exc}", original=exc) from exc
    logger.debug("image file read path=%s bytes=%d", path, len(data))
    return data


def _decode_data_url(source: str) -> bytes:
    header, _, payload = source.partition(",")
    if not payload or not header.lower().startswith("data:image/") or ";base64" not in header.lower():
        logger.warning("image data URL rejected: expected data:image/<type>;base64,<payload>")
        raise LLMImageError("unsupported data URL: expected data:image/<type>;base64,<payload>")
    try:
        data = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError) as exc:
        logger.warning("image data URL decode failed: %s: %s", type(exc).__name__, exc)
        raise LLMImageError("invalid base64 payload in data URL", original=exc) from exc
    logger.debug("image data URL decoded chars=%d bytes=%d", len(payload), len(data))
    return data


def _download(url: str, *, timeout: int, max_download_bytes: int, user_agent: str) -> bytes:
    parsed = urlparse(url)
    headers = {"User-Agent": user_agent, **_DOWNLOAD_HEADERS}
    if parsed.scheme and parsed.netloc:
        headers["Referer"] = f"{parsed.scheme}://{parsed.netloc}/"
    request = Request(url, headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_download_bytes:
                    logger.warning(
                        "image download too large url=%s bytes>%d",
                        url,
                        max_download_bytes,
                    )
                    raise LLMImageError(
                        f"image {url} exceeds max_download_bytes={max_download_bytes}"
                    )
                chunks.append(chunk)
            logger.debug("image downloaded url=%s bytes=%d timeout=%ss", url, total, timeout)
            return b"".join(chunks)
    except LLMImageError:
        raise
    except Exception as exc:  # noqa: BLE001 - network/HTTP failures become LLMImageError
        logger.warning("image download failed url=%s: %s: %s", url, type(exc).__name__, exc)
        raise LLMImageError(
            f"cannot download image {url}: {type(exc).__name__}: {exc}", original=exc
        ) from exc


def _encode(image: Any, quality: int) -> tuple[bytes, str]:
    buffer = io.BytesIO()
    has_alpha = image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info)
    if has_alpha:
        image.convert("RGBA").save(buffer, format="PNG", optimize=True)
        return buffer.getvalue(), "image/png"
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True, progressive=True)
    return buffer.getvalue(), "image/jpeg"


def _source_label(source: str | Path) -> str:
    if isinstance(source, Path):
        return str(source)
    if is_data_url(source):
        return f"data URL ({len(source)} chars)"
    return source
