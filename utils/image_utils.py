"""Image & Ollama utilities: EXIF, resize, Base64, chat API, JSON parsing."""

from __future__ import annotations

import base64
import io
import json
import logging
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import imagehash
import numpy as np
import requests
from PIL import Image, ExifTags

import config

logger = logging.getLogger(__name__)

_EXIF_TAGS = {v: k for k, v in ExifTags.TAGS.items()}
_DATETIME_TAG = _EXIF_TAGS.get("DateTimeOriginal") or _EXIF_TAGS.get("DateTime")
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{[\s\S]*\}")


# ===========================================================================
# Image I/O
# ===========================================================================

def load_image_bgr(path: Path) -> Optional[np.ndarray]:
    """Load an image as a BGR numpy array via OpenCV. Returns None on failure."""
    image = cv2.imread(str(path))
    if image is None:
        logger.warning("Failed to load image: %s", path)
    return image


def load_image_rgb(path: Path) -> Optional[Image.Image]:
    """Load an image as a PIL RGB Image. Returns None on failure."""
    try:
        with Image.open(path) as img:
            return img.convert("RGB")
    except OSError as exc:
        logger.warning("Failed to open image %s: %s", path, exc)
        return None


def extract_exif_timestamp(path: Path) -> Optional[str]:
    """
    Extract DateTimeOriginal (or DateTime) as an ISO-8601 string.
    Returns None when EXIF is absent or unparsable.
    """
    try:
        with Image.open(path) as img:
            # getexif() exists for every format; _getexif() is missing on
            # BMP/TIFF. DateTimeOriginal lives in the Exif sub-IFD (0x8769).
            base = img.getexif()
            exif = {**base, **base.get_ifd(0x8769)}
            if not exif:
                return None

            raw = None
            if _DATETIME_TAG is not None:
                raw = exif.get(_DATETIME_TAG)

            if raw is None:
                for tag_id, value in exif.items():
                    name = ExifTags.TAGS.get(tag_id, "")
                    if name in ("DateTimeOriginal", "DateTime"):
                        raw = value
                        break

            if not raw or not isinstance(raw, str):
                return None

            dt = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
            return dt.isoformat()
    except (OSError, ValueError, TypeError, SyntaxError) as exc:
        logger.debug("EXIF timestamp unavailable for %s: %s", path, exc)
        return None


def timestamp_to_epoch(timestamp: Optional[str], fallback: float = 0.0) -> float:
    """Convert an ISO-8601 timestamp string to Unix epoch seconds."""
    if not timestamp:
        return fallback
    try:
        return datetime.fromisoformat(timestamp).timestamp()
    except ValueError:
        return fallback


def compute_phash(path: Path) -> Optional[str]:
    """Compute a perceptual hash hex string for the image at *path*."""
    img = load_image_rgb(path)
    if img is None:
        return None
    return str(imagehash.phash(img))


def phash_distance(hash_a: str, hash_b: str) -> int:
    """Hamming distance between two perceptual-hash hex strings."""
    return imagehash.hex_to_hash(hash_a) - imagehash.hex_to_hash(hash_b)


def resize_for_vlm(
    path: Path,
    max_edge: int = config.VLM_MAX_EDGE,
) -> Optional[bytes]:
    """
    Downscale so the longest edge is at most *max_edge*, encode as JPEG bytes.
    Returns None on failure.
    """
    img = load_image_rgb(path)
    if img is None:
        return None

    width, height = img.size
    longest = max(width, height)
    if longest > max_edge:
        scale = max_edge / longest
        new_size = (int(width * scale), int(height * scale))
        img = img.resize(new_size, Image.Resampling.LANCZOS)

    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def image_to_base64(
    path: Path,
    max_edge: int = config.VLM_MAX_EDGE,
) -> Optional[str]:
    """Resize for VLM context and return a base64-encoded JPEG string."""
    jpeg_bytes = resize_for_vlm(path, max_edge=max_edge)
    if jpeg_bytes is None:
        return None
    return base64.b64encode(jpeg_bytes).decode("utf-8")


def discover_images(input_dir: Path) -> list[Path]:
    """Recursively collect supported image paths under *input_dir*, sorted by name."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    images: list[Path] = []
    for path in sorted(input_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in config.SUPPORTED_EXTENSIONS:
            images.append(path)

    logger.info("Discovered %d image(s) in %s", len(images), input_dir)
    return images


# ===========================================================================
# Ollama chat + JSON parsing
# ===========================================================================

def parse_json_response(content: str) -> dict[str, Any]:
    """
    Extract a JSON object from an LLM/VLM response.
    Handles raw JSON, markdown fences, and single-quoted keys.
    """
    text = (content or "").strip()
    if not text:
        raise ValueError("Empty model response")

    candidates: list[str] = [text]

    fence = _JSON_BLOCK_RE.search(text)
    if fence:
        candidates.insert(0, fence.group(1).strip())

    obj_match = _JSON_OBJECT_RE.search(text)
    if obj_match:
        candidates.append(obj_match.group(0))

    last_error: Optional[Exception] = None
    for candidate in candidates:
        normalised = candidate
        if "'" in normalised and '"' not in normalised:
            normalised = normalised.replace("'", '"')
        # Common VLM quirk: bare null already valid; true/false already valid
        try:
            parsed = json.loads(normalised)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError as exc:
            last_error = exc
            continue

    raise ValueError(f"Could not parse JSON from model response: {last_error}")


class OllamaClient:
    """Thin HTTP client for the local Ollama /api/chat endpoint."""

    def __init__(
        self,
        endpoint: str = config.OLLAMA_CHAT_ENDPOINT,
        model: str = config.OLLAMA_MODEL,
        timeout: int = config.OLLAMA_TIMEOUT_SECONDS,
        temperature: float = config.OLLAMA_TEMPERATURE,
        num_ctx: int = config.OLLAMA_NUM_CTX,
    ) -> None:
        self.endpoint = endpoint
        self.model = model
        self.timeout = timeout
        self.temperature = temperature
        self.num_ctx = num_ctx

    def chat(
        self,
        prompt: str,
        image_b64: Optional[str] = None,
        force_json: bool = True,
    ) -> str:
        """
        Send a chat request. When *image_b64* is provided the call is multimodal;
        otherwise it is text-only.
        """
        message: dict[str, Any] = {"role": "user", "content": prompt}
        if image_b64:
            message["images"] = [image_b64]

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [message],
            "stream": False,
            "options": {
                "temperature": self.temperature,
                # Ollama silently truncates any prompt longer than num_ctx.
                # The model default (often 4096) is too small for the Director's
                # multi-candidate JSON payload, so set it explicitly.
                "num_ctx": self.num_ctx,
            },
        }
        if force_json:
            payload["format"] = "json"

        mode = "VLM" if image_b64 else "LLM"
        logger.debug(
            "Ollama %s call model=%s endpoint=%s",
            mode,
            self.model,
            self.endpoint,
        )

        response = requests.post(self.endpoint, json=payload, timeout=self.timeout)
        response.raise_for_status()
        body = response.json()

        message_out = body.get("message") or {}
        content = message_out.get("content", "")
        if not content and "response" in body:
            content = body["response"]
        return content

    def chat_json(
        self,
        prompt: str,
        image_b64: Optional[str] = None,
    ) -> dict[str, Any]:
        """Call Ollama and parse the assistant content as a JSON object."""
        content = self.chat(prompt, image_b64=image_b64, force_json=True)
        return parse_json_response(content)


class GeminiClient:
    """Google Gemini client exposing the same ``chat_json`` interface as
    :class:`OllamaClient`, so the text-only Director can run on a stronger
    cloud model without any other code changes.

    Only text prompts are supported (the Director never sends images); passing
    ``image_b64`` raises, to catch accidental multimodal use.
    """

    def __init__(
        self,
        model: str = config.DIRECTOR_GEMINI_MODEL,
        api_key: Optional[str] = None,
        timeout: int = config.GEMINI_TIMEOUT_SECONDS,
        temperature: float = config.GEMINI_TEMPERATURE,
    ) -> None:
        key = api_key or config.GEMINI_API_KEY
        if not key:
            raise ValueError(
                "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. Export it in "
                "your environment before running the Director on Gemini."
            )
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "google-genai is required for the Gemini Director. "
                "Install via: pip install google-genai"
            ) from exc

        self._genai = genai
        self._client = genai.Client(api_key=key)
        self.model = model
        self.timeout = timeout
        self.temperature = temperature

    def chat(self, prompt: str, image_b64: Optional[str] = None) -> str:
        if image_b64 is not None:
            raise ValueError("GeminiClient is text-only; image_b64 is unsupported.")

        logger.debug("Gemini LLM call model=%s", self.model)
        response = self._client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "temperature": self.temperature,
                "response_mime_type": "application/json",
                "http_options": {"timeout": self.timeout * 1000},
            },
        )
        return response.text or ""

    def chat_json(
        self,
        prompt: str,
        image_b64: Optional[str] = None,
    ) -> dict[str, Any]:
        """Call Gemini and parse the response text as a JSON object."""
        content = self.chat(prompt, image_b64=image_b64)
        return parse_json_response(content)
