"""Face index: per-photo InsightFace embeddings, stored incrementally on disk.

Detection only (no Ollama / VLM), so it is fast. The index keeps raw
L2-normalised embeddings rather than ``Subject_N`` labels, so later steps
(find, curate) can query it without re-reading any photo.

On-disk layout (``<output>/index/``):
  faces.npy   float32 (num_faces, 512), rows L2-normalised
  index.json  metadata; ``faces`` is aligned row-for-row with faces.npy
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

import config
from utils.image_utils import extract_exif_timestamp, load_image_bgr

logger = logging.getLogger(__name__)

INDEX_VERSION = 1
EMBEDDING_DIM = 512
FACES_FILENAME = "faces.npy"
META_FILENAME = "index.json"


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


class ImageLoadError(RuntimeError):
    """A photo could not be read, so its faces are unknown (not zero)."""


class FaceModelError(RuntimeError):
    """InsightFace could not be initialised; no photo can be processed."""


@dataclass
class UpdateStats:
    added: int = 0
    changed: int = 0
    removed: int = 0
    unchanged: int = 0
    failed: int = 0

    @property
    def processed(self) -> int:
        return self.added + self.changed


@dataclass
class _Entry:
    """One photo plus its faces (embeddings aligned with ``faces`` metadata)."""

    photo: dict[str, Any]
    embeddings: np.ndarray  # (k, 512) float32
    faces: list[dict[str, Any]] = field(default_factory=list)  # bbox, det_score


class FaceIndex:
    """In-memory view of the index; load/save to a directory."""

    def __init__(
        self,
        model: str,
        det_size: tuple[int, int],
        photos: Optional[list[dict[str, Any]]] = None,
        faces: Optional[list[dict[str, Any]]] = None,
        embeddings: Optional[np.ndarray] = None,
    ) -> None:
        self._rows_by_path: Optional[dict[str, list[int]]] = None
        self.model = model
        self.det_size = tuple(det_size)
        self.photos = photos or []
        self.faces = faces or []
        self.embeddings = (
            embeddings
            if embeddings is not None
            else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        )

    # -- persistence -------------------------------------------------------

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        faces_path = directory / FACES_FILENAME
        meta_path = directory / META_FILENAME
        faces_tmp = directory / (FACES_FILENAME + ".tmp")
        meta_tmp = directory / (META_FILENAME + ".tmp")

        with faces_tmp.open("wb") as fh:
            np.save(fh, self.embeddings.astype(np.float32, copy=False))
        meta = {
            "version": INDEX_VERSION,
            "model": self.model,
            "det_size": list(self.det_size),
            "num_faces": len(self.faces),
            "photos": self.photos,
            "faces": self.faces,
        }
        with meta_tmp.open("w", encoding="utf-8") as fh:
            json.dump(meta, fh)

        os.replace(faces_tmp, faces_path)
        os.replace(meta_tmp, meta_path)

    @classmethod
    def load(cls, directory: Path) -> Optional["FaceIndex"]:
        """Load an index, or return None if absent/corrupt/incompatible."""
        faces_path = directory / FACES_FILENAME
        meta_path = directory / META_FILENAME
        if not (faces_path.is_file() and meta_path.is_file()):
            return None
        try:
            with meta_path.open("r", encoding="utf-8") as fh:
                meta = json.load(fh)
            embeddings = np.load(faces_path)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read existing index (%s); rebuilding.", exc)
            return None

        faces = meta.get("faces", [])
        if (
            meta.get("version") != INDEX_VERSION
            or embeddings.ndim != 2
            or embeddings.shape[0] != len(faces)
            or meta.get("num_faces") != len(faces)
        ):
            logger.warning("Existing index is inconsistent or old; rebuilding.")
            return None

        return cls(
            model=meta.get("model", ""),
            det_size=tuple(meta.get("det_size", ())),
            photos=meta.get("photos", []),
            faces=faces,
            embeddings=embeddings,
        )

    # -- queries -----------------------------------------------------------

    def faces_for(self, path: Path) -> Optional[list[tuple[np.ndarray, list[float], float]]]:
        """``(embedding, bbox, det_score)`` per face of an indexed photo, else None."""
        if self._rows_by_path is None:
            rows_by_photo: dict[int, list[int]] = {}
            for row, face in enumerate(self.faces):
                rows_by_photo.setdefault(face["photo_index"], []).append(row)
            self._rows_by_path = {
                photo["path"]: rows_by_photo.get(idx, [])
                for idx, photo in enumerate(self.photos)
            }
        rows = self._rows_by_path.get(str(Path(path).resolve()))
        if rows is None:
            return None
        return [
            (self.embeddings[r], self.faces[r]["bbox"], self.faces[r]["det_score"])
            for r in rows
        ]

    # -- helpers -----------------------------------------------------------

    def _entries(self) -> dict[str, _Entry]:
        """Group faces back per photo, keyed by photo path."""
        by_photo: dict[int, list[int]] = {}
        for row, face in enumerate(self.faces):
            by_photo.setdefault(face["photo_index"], []).append(row)
        entries: dict[str, _Entry] = {}
        for idx, photo in enumerate(self.photos):
            rows = by_photo.get(idx, [])
            entries[photo["path"]] = _Entry(
                photo=photo,
                embeddings=self.embeddings[rows],
                faces=[
                    {"bbox": self.faces[r]["bbox"], "det_score": self.faces[r]["det_score"]}
                    for r in rows
                ],
            )
        return entries

    @classmethod
    def _from_entries(
        cls, model: str, det_size: tuple[int, int], entries: list[_Entry]
    ) -> "FaceIndex":
        photos: list[dict[str, Any]] = []
        faces: list[dict[str, Any]] = []
        chunks: list[np.ndarray] = []
        for entry in entries:
            photo_index = len(photos)
            photo = dict(entry.photo)
            photo["face_count"] = len(entry.faces)
            photos.append(photo)
            for face in entry.faces:
                faces.append(
                    {
                        "photo_index": photo_index,
                        "bbox": face["bbox"],
                        "det_score": face["det_score"],
                    }
                )
            if len(entry.faces):
                chunks.append(entry.embeddings)
        embeddings = (
            np.vstack(chunks).astype(np.float32)
            if chunks
            else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        )
        return cls(model, det_size, photos, faces, embeddings)


class FaceIndexer:
    """Builds and incrementally updates a :class:`FaceIndex`."""

    def __init__(
        self,
        model_name: str = config.INSIGHTFACE_MODEL,
        providers: Optional[list[str]] = None,
        det_size: tuple[int, int] = config.INSIGHTFACE_DET_SIZE,
        checkpoint_every: int = config.INDEX_CHECKPOINT_EVERY,
    ) -> None:
        self.model_name = model_name
        self.providers = providers or list(config.INSIGHTFACE_PROVIDERS)
        self.det_size = tuple(det_size)
        self.checkpoint_every = checkpoint_every
        self._face_app = None

    def _ensure_face_app(self) -> Any:
        if self._face_app is not None:
            return self._face_app
        try:
            from insightface.app import FaceAnalysis
        except ImportError as exc:
            raise FaceModelError(
                "insightface is required. Install via: pip install insightface onnxruntime"
            ) from exc
        logger.info(
            "Initialising InsightFace model=%s providers=%s",
            self.model_name,
            self.providers,
        )
        try:
            app = FaceAnalysis(name=self.model_name, providers=self.providers)
            app.prepare(ctx_id=0, det_size=self.det_size)
        except Exception as exc:
            raise FaceModelError(f"Could not initialise InsightFace: {exc}") from exc
        self._face_app = app
        return app

    def detect(self, path: Path) -> list[tuple[np.ndarray, list[float], float]]:
        """Return ``(normalised_embedding, bbox, det_score)`` for each face.

        Raises :class:`ImageLoadError` for an unreadable image. Overridden in tests.
        """
        image = load_image_bgr(path)
        if image is None:
            raise ImageLoadError(f"Could not read image: {path}")
        results = []
        for face in self._ensure_face_app().get(image):
            embedding = getattr(face, "embedding", None)
            if embedding is None:
                continue
            bbox = face.bbox.astype(float).tolist() if hasattr(face, "bbox") else []
            det_score = round(float(getattr(face, "det_score", 0.0)), 4)
            results.append((_normalise(np.asarray(embedding)), bbox, det_score))
        return results

    def _process(self, path: Path, mtime: float, size: int) -> _Entry:
        found = self.detect(path)
        photo = {
            "path": str(path),
            "mtime": mtime,
            "size": size,
            "timestamp": extract_exif_timestamp(path),
            "face_count": len(found),
        }
        embeddings = (
            np.vstack([f[0] for f in found]).astype(np.float32)
            if found
            else np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
        )
        faces = [{"bbox": f[1], "det_score": f[2]} for f in found]
        return _Entry(photo=photo, embeddings=embeddings, faces=faces)

    def update(
        self, image_paths: list[Path], index_dir: Path
    ) -> tuple[FaceIndex, UpdateStats]:
        """Bring the on-disk index in line with ``image_paths`` and save it.

        A photo that fails is logged and left out, so the next run retries it.
        """
        stats = UpdateStats()
        existing = FaceIndex.load(index_dir)
        if existing is not None and (
            existing.model != self.model_name or existing.det_size != self.det_size
        ):
            logger.info(
                "Index built with model=%s det_size=%s; now %s %s -> full rebuild.",
                existing.model,
                existing.det_size,
                self.model_name,
                self.det_size,
            )
            existing = None
        old = existing._entries() if existing else {}

        current: dict[str, Path] = {str(p.resolve()): p.resolve() for p in image_paths}
        stats.removed = sum(1 for key in old if key not in current)

        done: dict[str, _Entry] = {}
        todo: list[tuple[str, Path, float, int, bool]] = []
        for key, path in current.items():
            try:
                st = path.stat()
            except OSError as exc:
                logger.warning("Skipping %s: %s", path.name, exc)
                stats.failed += 1
                continue
            prev = old.get(key)
            if (
                prev is not None
                and prev.photo.get("mtime") == st.st_mtime
                and prev.photo.get("size") == st.st_size
            ):
                done[key] = prev
                stats.unchanged += 1
            else:
                todo.append((key, path, st.st_mtime, st.st_size, prev is not None))

        logger.info(
            "Index: %d unchanged, %d to process, %d removed",
            stats.unchanged,
            len(todo),
            stats.removed,
        )

        def snapshot() -> FaceIndex:
            ordered = [done[k] for k in current if k in done]
            return FaceIndex._from_entries(self.model_name, self.det_size, ordered)

        for n, (key, path, mtime, size, was_indexed) in enumerate(todo, start=1):
            try:
                done[key] = self._process(path, mtime, size)
            except FaceModelError:
                raise
            except Exception as exc:
                logger.warning("[%d/%d] %s: skipped (%s)", n, len(todo), path.name, exc)
                stats.failed += 1
                continue
            if was_indexed:
                stats.changed += 1
            else:
                stats.added += 1
            logger.info(
                "[%d/%d] %s: %d face(s)",
                n,
                len(todo),
                path.name,
                done[key].photo["face_count"],
            )
            if self.checkpoint_every and n % self.checkpoint_every == 0 and n < len(todo):
                snapshot().save(index_dir)

        if stats.failed:
            logger.warning(
                "%d photo(s) could not be processed and are not in the index; "
                "they will be retried next run.",
                stats.failed,
            )

        index = snapshot()
        if todo or stats.removed or existing is None:
            index.save(index_dir)
        return index, stats
