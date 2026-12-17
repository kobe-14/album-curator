"""Find-person logic with a stubbed detector and synthetic embeddings."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.face_indexer import FaceIndex  # noqa: E402
from agents.person_finder import (  # noqa: E402
    ReferenceError,
    build_query,
    classify,
    find_person,
    score_photos,
)

BIG = [0.0, 0.0, 100.0, 100.0]


def unit(seed):
    v = np.random.default_rng(seed).normal(size=512).astype(np.float32)
    return v / np.linalg.norm(v)


def blend(base, other, w):
    """Unit vector with cosine ~w to ``base`` (other ~orthogonal)."""
    v = w * base + np.sqrt(1 - w * w) * other
    return (v / np.linalg.norm(v)).astype(np.float32)


class StubIndexer:
    def __init__(self, faces_by_name):
        self.faces_by_name = faces_by_name

    def detect(self, path):
        return [(e, BIG, 0.9) for e in self.faces_by_name.get(path.name, [])]


def make_index(photo_faces):
    """photo_faces: list of (path, [(embedding, bbox, det_score), ...])."""
    photos, faces, embs = [], [], []
    for i, (path, found) in enumerate(photo_faces):
        photos.append({"path": str(path), "face_count": len(found)})
        for emb, bbox, det in found:
            faces.append({"photo_index": i, "bbox": bbox, "det_score": det})
            embs.append(emb)
    arr = np.vstack(embs) if embs else np.zeros((0, 512), np.float32)
    return FaceIndex("m", (640, 640), photos, faces, arr)


def test_classify_boundaries():
    assert classify(0.50, 0.50, 0.38) == "strong"
    assert classify(0.499, 0.50, 0.38) == "weak"
    assert classify(0.38, 0.50, 0.38) == "weak"
    assert classify(0.379, 0.50, 0.38) is None


def test_reference_rules(tmp_path):
    from agents.person_finder import load_reference

    ix = StubIndexer({"one.jpg": [unit(1)], "two.jpg": [unit(1), unit(2)], "none.jpg": []})
    assert load_reference(ix, Path("one.jpg")) is not None
    assert load_reference(ix, Path("two.jpg")) is None
    assert load_reference(ix, Path("none.jpg")) is None
    with pytest.raises(ReferenceError):
        build_query([], [])


def test_query_is_normalised_mean():
    q = build_query([unit(1), unit(2)], ["a", "b"])
    assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-5


def test_best_face_and_filters(tmp_path):
    me, other = unit(1), unit(2)
    index = make_index(
        [
            (tmp_path / "solo.jpg", [(me, BIG, 0.9)]),
            # group: best face counts, even with a stranger present
            (tmp_path / "group.jpg", [(unit(3), BIG, 0.9), (blend(me, other, 0.45), BIG, 0.9)]),
            (tmp_path / "tiny.jpg", [(me, [0, 0, 20, 20], 0.9)]),
            (tmp_path / "lowdet.jpg", [(me, BIG, 0.3)]),
            (tmp_path / "stranger.jpg", [(unit(9), BIG, 0.9)]),
            (tmp_path / "empty.jpg", []),
        ]
    )
    got = {Path(m.path).name: m for m in score_photos(index, me)}
    assert set(got) == {"solo.jpg", "group.jpg"}
    assert got["solo.jpg"].band == "strong"
    assert got["group.jpg"].band == "weak"
    assert list(got) == ["solo.jpg", "group.jpg"]  # best first


def test_find_copies_not_moves_and_cleans(tmp_path):
    me, other = unit(1), unit(2)
    src = tmp_path / "photos"
    (src / "sub").mkdir(parents=True)
    a, b, c = src / "a.jpg", src / "sub" / "a.jpg", src / "c.jpg"
    for p in (a, b, c):
        p.write_bytes(p.name.encode())
    index = make_index(
        [
            (a, [(me, BIG, 0.9)]),
            (b, [(me, BIG, 0.9)]),  # same file name, other folder
            (c, [(blend(me, other, 0.45), BIG, 0.9)]),
        ]
    )
    ix = StubIndexer({"ref.jpg": [me]})
    out = tmp_path / "out"
    matches, person_dir = find_person(index, ix, [Path("ref.jpg")], out, "Alice")

    assert len(matches) == 3
    assert a.exists() and b.exists() and c.exists()  # copied, not moved
    assert sorted(p.name for p in (person_dir / "matches").iterdir()) == ["a.jpg", "a_1.jpg"]
    assert [p.name for p in (person_dir / "review").iterdir()] == ["c.jpg"]
    data = json.loads((person_dir / "matches.json").read_text(encoding="utf-8"))
    assert data["counts"] == {"matches": 2, "review": 1}
    assert data["references"] == ["ref.jpg"]

    # Re-run with a stricter strong threshold: stale copies are cleared.
    find_person(index, ix, [Path("ref.jpg")], out, "Alice", strong=2.0, weak=1.5)
    assert list((person_dir / "matches").iterdir()) == []
    assert list((person_dir / "review").iterdir()) == []


def test_default_name():
    from agents.person_finder import default_name

    assert default_name([Path("/x/Nayana/a.png"), Path("/x/Nayana/b.jpg")]) == "Nayana"
    # generic parent -> shortened file stem
    long = Path("/x/Pictures/original_56f0d46c-6373-4324-9385-46f60ad36c6f_Screenshot.png")
    name = default_name([long])
    assert len(name) <= 30 and name.startswith("original_56f0d46c")
    # refs in different folders -> first file stem
    assert default_name([Path("/a/me.jpg"), Path("/b/me2.jpg")]) == "me"
