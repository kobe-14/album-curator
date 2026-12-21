"""Incremental face-index logic, with a stubbed detector (no model needed)."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.face_indexer import FaceIndex, FaceIndexer  # noqa: E402


class StubIndexer(FaceIndexer):
    def __init__(self, faces_by_name, **kw):
        super().__init__(**kw)
        self.faces_by_name = faces_by_name
        self.calls = []

    def detect(self, path):
        self.calls.append(path.name)
        out = []
        for seed in self.faces_by_name.get(path.name, []):
            vec = np.random.default_rng(seed).normal(size=512).astype(np.float32)
            out.append((vec / np.linalg.norm(vec), [0.0, 0.0, 10.0, 10.0], 0.9))
        return out


def _photos(tmp_path, names):
    paths = []
    for name in names:
        p = tmp_path / "photos" / name
        p.parent.mkdir(exist_ok=True)
        if not p.exists():
            p.write_bytes(name.encode())
        paths.append(p)
    return paths


def test_incremental(tmp_path):
    idx_dir = tmp_path / "index"
    faces = {"a.jpg": [1, 2], "b.jpg": [3], "c.jpg": [], "d.jpg": [4]}
    paths = _photos(tmp_path, ["a.jpg", "b.jpg", "c.jpg"])

    ix = StubIndexer(faces)
    index, stats = ix.update(paths, idx_dir)
    assert stats.added == 3 and len(index.faces) == 3
    assert index.embeddings.shape == (3, 512)
    assert [p["face_count"] for p in index.photos] == [2, 1, 0]
    assert np.allclose(np.linalg.norm(index.embeddings, axis=1), 1.0, atol=1e-5)

    # Re-run: nothing re-read.
    ix = StubIndexer(faces)
    _, stats = ix.update(paths, idx_dir)
    assert ix.calls == [] and stats.unchanged == 3

    # New photo: only it is processed; old rows survive.
    paths = _photos(tmp_path, ["a.jpg", "b.jpg", "c.jpg", "d.jpg"])
    ix = StubIndexer(faces)
    index, stats = ix.update(paths, idx_dir)
    assert ix.calls == ["d.jpg"] and stats.added == 1
    assert len(index.faces) == 4

    # Changed mtime: only that one is reprocessed.
    os.utime(paths[1], (1, 1))
    ix = StubIndexer(faces)
    _, stats = ix.update(paths, idx_dir)
    assert ix.calls == ["b.jpg"] and stats.changed == 1

    # Removed photo is dropped and photo_index renumbered.
    ix = StubIndexer(faces)
    index, stats = ix.update(paths[1:], idx_dir)
    assert stats.removed == 1 and ix.calls == []
    assert [f["photo_index"] for f in index.faces] == [0, 2]

    # Persisted copy matches.
    loaded = FaceIndex.load(idx_dir)
    assert loaded is not None and len(loaded.faces) == len(index.faces)


def test_model_change_rebuilds(tmp_path):
    idx_dir = tmp_path / "index"
    paths = _photos(tmp_path, ["a.jpg"])
    StubIndexer({"a.jpg": [1]}).update(paths, idx_dir)
    ix = StubIndexer({"a.jpg": [1]}, model_name="other_model")
    _, stats = ix.update(paths, idx_dir)
    assert ix.calls == ["a.jpg"] and stats.added == 1
