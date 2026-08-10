"""Agent 2 – The Critic: VLM human-subject and aesthetic evaluation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field, ValidationError, field_validator

import config
from utils.image_utils import OllamaClient, image_to_base64

logger = logging.getLogger(__name__)


class PhotoCritique(BaseModel):
    """Validated VLM output from the Critic."""

    eyes_closed_detected: bool = False
    face_smile_score: float = Field(default=0.0, ge=0.0, le=1.0)
    gaze_camera_score: float = Field(default=0.0, ge=0.0, le=1.0)
    aesthetic_score: float = Field(default=0.0, ge=0.0, le=1.0)
    photo_critique: str = Field(default="Evaluation unavailable.")

    @field_validator("eyes_closed_detected", mode="before")
    @classmethod
    def _coerce_bool(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes"}
        return False

    @field_validator(
        "face_smile_score",
        "gaze_camera_score",
        "aesthetic_score",
        mode="before",
    )
    @classmethod
    def _coerce_score(cls, value: Any) -> float:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return 0.0
        return max(0.0, min(1.0, score))

    @field_validator("photo_critique", mode="before")
    @classmethod
    def _coerce_critique(cls, value: Any) -> str:
        if not value:
            return "Evaluation unavailable."
        return str(value).strip()


class CriticAgent:
    """
    Vision-language Critic.

    Scores expression, gaze, and aesthetics given Detective scene context.
    """

    def __init__(
        self,
        ollama: Optional[OllamaClient] = None,
        max_edge: int = config.VLM_MAX_EDGE,
    ) -> None:
        self.ollama = ollama or OllamaClient()
        self.max_edge = max_edge

    @staticmethod
    def _build_prompt(metadata: dict[str, Any]) -> str:
        scene = metadata.get("scene") or {}
        scene_description = scene.get("scene_description") or "unknown scene"
        faces = metadata.get("faces_present") or []
        faces_present = ", ".join(faces) if faces else "none detected"
        return config.CRITIC_PROMPT_TEMPLATE.format(
            scene_description=scene_description,
            faces_present=faces_present,
        )

    def evaluate(self, path: Path, metadata: dict[str, Any]) -> dict[str, Any]:
        """Evaluate a single image; returns a PhotoCritique dict."""
        image_b64 = image_to_base64(path, max_edge=self.max_edge)
        if image_b64 is None:
            logger.error("Critic: could not encode image %s", path)
            return PhotoCritique().model_dump()

        prompt = self._build_prompt(metadata)
        try:
            raw = self.ollama.chat_json(prompt, image_b64=image_b64)
            critique = PhotoCritique.model_validate(raw)
            logger.debug(
                "Critic %s: aesthetic=%.2f smile=%.2f gaze=%.2f eyes_closed=%s",
                path.name,
                critique.aesthetic_score,
                critique.face_smile_score,
                critique.gaze_camera_score,
                critique.eyes_closed_detected,
            )
            return critique.model_dump()
        except (ValidationError, ValueError) as exc:
            logger.error("Critic parse/validation failed for %s: %s", path.name, exc)
            result = PhotoCritique().model_dump()
            result["error"] = f"parse_failed: {exc}"
            return result
        except Exception as exc:
            logger.error("Critic Ollama request failed for %s: %s", path.name, exc)
            result = PhotoCritique().model_dump()
            result["error"] = f"ollama_request_failed: {exc}"
            return result

    def process(self, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enrich each Detective record with a ``critique`` key."""
        logger.info("Critic: evaluating %d image(s)", len(records))

        for idx, record in enumerate(records, start=1):
            path = Path(record["path"])
            logger.info("Critic [%d/%d] %s", idx, len(records), path.name)
            record["critique"] = self.evaluate(path, record)

        logger.info("Critic complete")
        return records
