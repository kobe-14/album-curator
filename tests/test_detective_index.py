"""Detective reads faces from the index and matches live detection (stubbed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from agents.agent_detective import DetectiveAgent  # noqa: E402
from test_face_index import StubIndexer, _photos  # noqa: E402

FACES = {"a.jpg": [1, 2], "b.jpg": [2, 3], "c.jpg": [], "d.jpg": [1]}


def _detective(indexer, index):
    d = DetectiveAgent(ollama=object(), face_index=index, indexer=indexer)
    d._analyze_scene = lambda path, faces_present: __import__(
        "agents.agent_detective", fromlist=["SceneAnalysis"]
    ).SceneAnalysis()
    return d


def test_index_matches_live_and_skips_detection(tmp_path):
    paths = [p.resolve() for p in _photos(tmp_path, list(FACES))]

    live = _detective(StubIndexer(FACES), None).process(paths)

    indexer = StubIndexer(FACES)
    index, _ = indexer.update(paths, tmp_path / "index")
    indexer.calls.clear()
    indexed = _detective(indexer, index).process(paths)

    assert indexer.calls == []  # nothing re-detected
    for a, b in zip(live, indexed):
        assert a["faces_present"] == b["faces_present"]
        assert a["face_count"] == b["face_count"]


def test_fallback_for_unindexed_photo(tmp_path):
    paths = [p.resolve() for p in _photos(tmp_path, list(FACES))]
    indexer = StubIndexer(FACES)
    index, _ = indexer.update(paths[:2], tmp_path / "index")
    indexer.calls.clear()
    recs = _detective(indexer, index).process(paths)
    assert indexer.calls == ["c.jpg", "d.jpg"]
    assert [r["face_count"] for r in recs] == [2, 2, 0, 1]
