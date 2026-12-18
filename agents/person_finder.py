"""Find every photo of a person, given solo reference photos.

Queries the face index (see :mod:`agents.face_indexer`) with the mean embedding
of the reference faces. Photos are copied (never moved) into two bands:
``matches/`` (>= strong threshold) and ``review/`` (weak <= score < strong).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

import config
from agents.face_indexer import FaceIndex, FaceIndexer, FaceModelError

logger = logging.getLogger(__name__)

STRONG = "strong"
WEAK = "weak"
# A reference this far below the mean of the references is probably another person.
REFERENCE_CONSISTENCY_MIN = 0.40


class ReferenceError(RuntimeError):
    """No usable reference face was supplied."""


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 0 else vec


def load_reference(indexer: FaceIndexer, path: Path) -> Optional[np.ndarray]:
    """Embedding of the single face in ``path``; None (with a warning) if unusable."""
    try:
        faces = indexer.detect(path)
    except FaceModelError:
        raise
    except Exception as exc:
        logger.warning("Reference %s: %s; skipping.", path.name, exc)
        return None
    if not faces:
        logger.warning("Reference %s: no face found; skipping.", path.name)
        return None
    if len(faces) > 1:
        logger.warning(
            "Reference %s: %d faces found; references must be solo; skipping.",
            path.name,
            len(faces),
        )
        return None
    return faces[0][0]


def build_query(embeddings: list[np.ndarray], names: list[str]) -> np.ndarray:
    """Mean of the reference embeddings, re-normalised."""
    if not embeddings:
        raise ReferenceError(
            "No usable reference photo (need clear, solo photos with exactly one face)."
        )
    matrix = np.vstack(embeddings).astype(np.float32)
    query = _normalise(matrix.mean(axis=0))
    if len(embeddings) > 1:
        for name, sim in zip(names, matrix @ query):
            if sim < REFERENCE_CONSISTENCY_MIN:
                logger.warning(
                    "Reference %s is dissimilar to the others (%.2f); "
                    "is it the same person?",
                    name,
                    sim,
                )
    return query


def classify(score: float, strong: float, weak: float) -> Optional[str]:
    if score >= strong:
        return STRONG
    if score >= weak:
        return WEAK
    return None


@dataclass
class PhotoMatch:
    path: str
    score: float
    band: str
    bbox: list[float]


def score_photos(
    index: FaceIndex,
    query: np.ndarray,
    strong: float = config.FIND_STRONG_THRESHOLD,
    weak: float = config.FIND_WEAK_THRESHOLD,
    min_det_score: float = config.FIND_MIN_DET_SCORE,
    min_face_px: float = config.FIND_MIN_FACE_PX,
) -> list[PhotoMatch]:
    """Best qualifying face per photo; returns photos at or above ``weak``, best first."""
    if len(index.faces) == 0:
        return []
    sims = index.embeddings @ query
    best: dict[int, tuple[float, int]] = {}
    for row, face in enumerate(index.faces):
        bbox = face.get("bbox") or []
        if len(bbox) < 4:
            continue
        short_side = min(bbox[2] - bbox[0], bbox[3] - bbox[1])
        if face.get("det_score", 0.0) < min_det_score or short_side < min_face_px:
            continue
        score = float(sims[row])
        photo_index = face["photo_index"]
        if photo_index not in best or score > best[photo_index][0]:
            best[photo_index] = (score, row)

    matches = []
    for photo_index, (score, row) in best.items():
        band = classify(score, strong, weak)
        if band:
            matches.append(
                PhotoMatch(
                    path=index.photos[photo_index]["path"],
                    score=round(score, 4),
                    band=band,
                    bbox=index.faces[row]["bbox"],
                )
            )
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches


def safe_name(name: str) -> str:
    cleaned = re.sub(r"[^\w\-. ]+", "_", name).strip(" .")
    return cleaned or "person"


_GENERIC_FOLDERS = {
    "pictures", "images", "photos", "downloads", "desktop", "documents",
    "camera", "screenshots", "references", "refs", "temp", "tmp", "",
}
MAX_DEFAULT_NAME = 30


def default_name(reference_paths: list[Path]) -> str:
    """Folder name when ``--name`` is omitted.

    Prefer the folder holding the references (people usually keep them in a
    folder named after the person) when they all share one and it isn't a
    generic name like Pictures/Downloads; else the first file's name, shortened.
    """
    parents = {p.parent for p in reference_paths}
    if len(parents) == 1:
        folder = next(iter(parents)).name
        if folder.strip().lower() not in _GENERIC_FOLDERS:
            return safe_name(folder)[:MAX_DEFAULT_NAME]
    return safe_name(reference_paths[0].stem)[:MAX_DEFAULT_NAME].rstrip(" ._-") or "person"


def copy_matches(matches: list[PhotoMatch], person_dir: Path) -> dict[str, str]:
    """Copy photos into ``matches/`` and ``review/``; return path -> copied file name.

    Stale copies from an earlier run are removed first. Name clashes (same file
    name in different source folders) get a numeric suffix.
    """
    copied: dict[str, str] = {}
    for sub, band in (("matches", STRONG), ("review", WEAK)):
        target = person_dir / sub
        if target.is_dir():
            for old in target.iterdir():
                if old.is_file():
                    old.unlink()
        selected = [m for m in matches if m.band == band]
        if selected:
            target.mkdir(parents=True, exist_ok=True)
        for m in selected:
            src = Path(m.path)
            dest = target / src.name
            n = 1
            while dest.exists():
                dest = target / f"{src.stem}_{n}{src.suffix}"
                n += 1
            shutil.copy2(src, dest)
            copied[m.path] = str(dest.relative_to(person_dir))
    return copied


def write_matches_json(
    person_dir: Path,
    name: str,
    matches: list[PhotoMatch],
    copied: dict[str, str],
    references: list[str],
    strong: float,
    weak: float,
) -> Path:
    person_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "person": name,
        "references": references,
        "thresholds": {"strong": strong, "weak": weak},
        "min_det_score": config.FIND_MIN_DET_SCORE,
        "min_face_px": config.FIND_MIN_FACE_PX,
        "counts": {
            "matches": sum(1 for m in matches if m.band == STRONG),
            "review": sum(1 for m in matches if m.band == WEAK),
        },
        "photos": [
            {
                "path": m.path,
                "filename": Path(m.path).name,
                "score": m.score,
                "band": m.band,
                "bbox": m.bbox,
                "copied_to": copied.get(m.path),
            }
            for m in matches
        ],
    }
    out = person_dir / config.MATCHES_FILENAME
    with out.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    return out


def reference_query(
    indexer: FaceIndexer, reference_paths: list[Path]
) -> tuple[np.ndarray, list[str]]:
    """Query vector from the usable references, plus the names of those used."""
    embeddings, used = [], []
    for ref in reference_paths:
        emb = load_reference(indexer, ref)
        if emb is not None:
            embeddings.append(emb)
            used.append(ref.name)
    return build_query(embeddings, used), used


def find_person(
    index: FaceIndex,
    indexer: FaceIndexer,
    reference_paths: list[Path],
    output_dir: Path,
    name: str,
    strong: float = config.FIND_STRONG_THRESHOLD,
    weak: float = config.FIND_WEAK_THRESHOLD,
    allowed_paths: Optional[set[str]] = None,
    subdir: Optional[str] = None,
) -> tuple[list[PhotoMatch], Path]:
    """Run a find against an up-to-date index; returns (matches, result_dir).

    ``allowed_paths`` limits the results to those photos (the index itself is
    untouched). ``subdir`` writes into ``people/<name>/<subdir>/``, so a
    restricted run does not overwrite a full one.
    """
    if weak > strong:
        raise ValueError(f"weak threshold ({weak}) must not exceed strong ({strong}).")
    query, used = reference_query(indexer, reference_paths)

    matches = score_photos(index, query, strong=strong, weak=weak)
    if allowed_paths is not None:
        matches = [m for m in matches if m.path in allowed_paths]
    person_dir = output_dir / config.PEOPLE_SUBDIR / safe_name(name)
    if subdir:
        person_dir = person_dir / subdir
    copied = copy_matches(matches, person_dir)
    write_matches_json(person_dir, name, matches, copied, used, strong, weak)
    return matches, person_dir
