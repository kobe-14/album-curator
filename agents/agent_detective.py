"""Agent 1 – The Detective: InsightFace re-ID + VLM scene & context analysis."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Optional

import numpy as np
from pydantic import BaseModel, Field, ValidationError, field_validator

import config
from utils.image_utils import (
    OllamaClient,
    extract_exif_timestamp,
    image_to_base64,
    load_image_bgr,
)

logger = logging.getLogger(__name__)


class SceneAnalysis(BaseModel):
    """Validated VLM output from the Detective."""

    scene_description: str = Field(default="Scene analysis unavailable.")
    activity_tags: list[str] = Field(default_factory=list)
    contains_text_or_signs: Optional[str] = None

    @field_validator("activity_tags", mode="before")
    @classmethod
    def _coerce_tags(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return [str(t) for t in value]
        return []

    @field_validator("contains_text_or_signs", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> Optional[str]:
        if value is None or value == "null":
            return None
        text = str(value).strip()
        return text or None

    @field_validator("scene_description", mode="before")
    @classmethod
    def _coerce_description(cls, value: Any) -> str:
        if not value:
            return "Scene analysis unavailable."
        return str(value).strip()


class DetectiveAgent:
    """
    Vision-language Detective.

    Locally extracts EXIF timestamps and clusters faces via InsightFace,
    then asks qwen2.5vl:7b for scene context JSON.
    """

    def __init__(
        self,
        ollama: Optional[OllamaClient] = None,
        model_name: str = config.INSIGHTFACE_MODEL,
        providers: Optional[list[str]] = None,
        det_size: tuple[int, int] = config.INSIGHTFACE_DET_SIZE,
        face_similarity_threshold: float = config.FACE_SIMILARITY_THRESHOLD,
        max_edge: int = config.VLM_MAX_EDGE,
    ) -> None:
        self.ollama = ollama or OllamaClient()
        self.model_name = model_name
        self.providers = providers or list(config.INSIGHTFACE_PROVIDERS)
        self.det_size = det_size
        self.face_similarity_threshold = face_similarity_threshold
        self.max_edge = max_edge
        self._face_app = None
        self._subject_centroids: list[np.ndarray] = []
        self.couple_subject_tags: set[str] = set()

    def _ensure_face_app(self) -> Any:
        if self._face_app is not None:
            return self._face_app

        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise ImportError(
                "insightface is required. Install via: pip install insightface onnxruntime"
            ) from exc

        logger.info(
            "Initialising InsightFace model=%s providers=%s",
            self.model_name,
            self.providers,
        )
        app = FaceAnalysis(name=self.model_name, providers=self.providers)
        app.prepare(ctx_id=0, det_size=self.det_size)
        self._face_app = app
        return app

    def _assign_subject(self, embedding: np.ndarray) -> str:
        emb = embedding.astype(np.float64)
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm

        best_idx = -1
        best_sim = -1.0
        for idx, centroid in enumerate(self._subject_centroids):
            sim = float(np.dot(emb, centroid))
            if sim > best_sim:
                best_sim = sim
                best_idx = idx

        if best_idx >= 0 and best_sim >= self.face_similarity_threshold:
            updated = 0.7 * self._subject_centroids[best_idx] + 0.3 * emb
            updated_norm = np.linalg.norm(updated)
            if updated_norm > 0:
                updated = updated / updated_norm
            self._subject_centroids[best_idx] = updated
            return f"Subject_{best_idx}"

        new_idx = len(self._subject_centroids)
        self._subject_centroids.append(emb)
        return f"Subject_{new_idx}"

    def _detect_faces(self, path: Path) -> list[dict[str, Any]]:
        image = load_image_bgr(path)
        if image is None:
            return []

        app = self._ensure_face_app()
        faces = app.get(image)
        results: list[dict[str, Any]] = []

        for face in faces:
            embedding = getattr(face, "embedding", None)
            if embedding is None:
                continue

            bbox = face.bbox.astype(float).tolist() if hasattr(face, "bbox") else []
            det_score = float(getattr(face, "det_score", 0.0))
            subject = self._assign_subject(np.asarray(embedding))

            results.append(
                {
                    "subject_tag": subject,
                    "bbox": bbox,
                    "det_score": round(det_score, 4),
                }
            )

        return results

    def register_seeds(self, seed_paths: list[Path]) -> set[str]:
        """Register the couple from seed image(s) before processing the album.

        Faces detected in the seeds are assigned subject tags first (so they
        get the earliest, stable ``Subject_N`` ids), and those tags are recorded
        as the couple. Every subsequent album face is matched against the same
        centroids, so a couple member is re-identified by their tag.
        """
        self.couple_subject_tags = set()
        for path in seed_paths:
            faces = self._detect_faces(path)
            tags = [f["subject_tag"] for f in faces]
            if not tags:
                logger.warning("Seed image had no detectable face: %s", path.name)
                continue
            self.couple_subject_tags.update(tags)
            logger.info("Seed %s -> couple subject(s): %s", path.name, tags)

        if len(self.couple_subject_tags) < 2:
            logger.warning(
                "Fewer than 2 couple faces registered from %d seed image(s) "
                "(got %s); couple-only filtering will be inactive.",
                len(seed_paths),
                sorted(self.couple_subject_tags) or "none",
            )
            self.couple_subject_tags = set()
        else:
            logger.info(
                "Registered couple subject tags: %s",
                sorted(self.couple_subject_tags),
            )
        return self.couple_subject_tags

    def _is_couple_only(self, faces_present: list[str], face_count: int) -> bool:
        """True when every detected face belongs to the seed couple.

        Covers the couple together and a solo portrait of either partner.
        Photos with any non-couple (guest) face, or with no faces, are False.
        """
        if len(self.couple_subject_tags) < 2 or face_count < 1 or not faces_present:
            return False
        return set(faces_present) <= self.couple_subject_tags

    @staticmethod
    def _build_prompt(faces_present: list[str]) -> str:
        faces = ", ".join(faces_present) if faces_present else "none detected"
        return config.DETECTIVE_PROMPT_TEMPLATE.format(faces_present=faces)

    def _analyze_scene(self, path: Path, faces_present: list[str]) -> SceneAnalysis:
        image_b64 = image_to_base64(path, max_edge=self.max_edge)
        if image_b64 is None:
            logger.error("Detective: could not encode image %s", path)
            return SceneAnalysis()

        prompt = self._build_prompt(faces_present)
        try:
            raw = self.ollama.chat_json(prompt, image_b64=image_b64)
            return SceneAnalysis.model_validate(raw)
        except (ValidationError, ValueError, OSError) as exc:
            logger.error("Detective VLM failed for %s: %s", path.name, exc)
            return SceneAnalysis(scene_description=f"VLM analysis failed: {exc}")
        except Exception as exc:
            logger.error("Detective VLM request failed for %s: %s", path.name, exc)
            return SceneAnalysis(scene_description=f"VLM analysis failed: {exc}")

    def analyze_image(self, path: Path) -> dict[str, Any]:
        """Analyse a single image: EXIF + faces + VLM scene JSON."""
        logger.debug("Detective analysing %s", path.name)

        timestamp = extract_exif_timestamp(path)
        faces = self._detect_faces(path)
        faces_present = [f["subject_tag"] for f in faces]
        scene = self._analyze_scene(path, faces_present)

        return {
            "path": str(path.resolve()),
            "filename": path.name,
            "timestamp": timestamp,
            "faces": faces,
            "faces_present": faces_present,
            "face_count": len(faces),
            "scene": scene.model_dump(),
        }

    def process(
        self,
        image_paths: list[Path],
        seed_paths: Optional[list[Path]] = None,
    ) -> list[dict[str, Any]]:
        """Run Detective over the full album; subject tags stay album-stable.

        When *seed_paths* are given, the couple is registered first so their
        faces receive stable subject tags, and each record is flagged
        ``is_couple_only`` when every detected face belongs to that couple
        (together or solo), with no guests.
        """
        self._subject_centroids = []
        self.couple_subject_tags = set()

        if seed_paths:
            logger.info("Detective: registering couple from %d seed(s)", len(seed_paths))
            self.register_seeds(seed_paths)

        logger.info("Detective: processing %d image(s)", len(image_paths))

        records: list[dict[str, Any]] = []
        for idx, path in enumerate(image_paths, start=1):
            logger.info("Detective [%d/%d] %s", idx, len(image_paths), path.name)
            try:
                record = self.analyze_image(path)
            except Exception:
                logger.exception("Detective failed on %s", path)
                record = {
                    "path": str(path.resolve()),
                    "filename": path.name,
                    "timestamp": None,
                    "faces": [],
                    "faces_present": [],
                    "face_count": 0,
                    "scene": SceneAnalysis().model_dump(),
                    "error": "analysis_failed",
                }
            record["is_couple_only"] = self._is_couple_only(
                record.get("faces_present", []),
                int(record.get("face_count") or 0),
            )
            records.append(record)

        couple_only = sum(1 for r in records if r.get("is_couple_only"))
        logger.info(
            "Detective complete: %d subject(s) identified; %d couple-only photo(s) "
            "flagged",
            len(self._subject_centroids),
            couple_only,
        )
        return records
