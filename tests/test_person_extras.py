"""curate --person and find --curated-only, with no detector or VLM."""

import json
from pathlib import Path

import pytest

from test_person_finder import BIG, StubIndexer, blend, make_index, unit

import main
from agents.person_finder import find_person


@pytest.fixture
def album(tmp_path):
    """Photos a (strong), b (strong), c (review), d (stranger)."""
    me, other = unit(1), unit(2)
    src = tmp_path / "photos"
    src.mkdir()
    paths = [(src / f"{n}.jpg").resolve() for n in "abcd"]
    for p in paths:
        p.write_bytes(p.name.encode())
    faces = [me, me, blend(me, other, 0.45), unit(9)]
    index = make_index([(p, [(e, BIG, 0.9)]) for p, e in zip(paths, faces)])
    return paths, index, StubIndexer({"ref.jpg": [me]})


def test_select_person_photos(album):
    paths, index, ix = album
    ref = [Path("ref.jpg")]
    strong = main.select_person_photos(paths, index, ix, ref, include_review=False)
    assert strong == paths[:2]
    both = main.select_person_photos(paths, index, ix, ref, include_review=True)
    assert both == paths[:3]
    assert len(index.photos) == 4  # the index is not filtered


def test_select_stops_when_nothing_usable(album):
    paths, index, _ = album
    with pytest.raises(SystemExit) as no_face:
        main.select_person_photos(paths, index, StubIndexer({}), [Path("ref.jpg")], False)
    assert no_face.value.code == 2
    stranger = StubIndexer({"ref.jpg": [unit(50)]})
    with pytest.raises(SystemExit) as no_match:
        main.select_person_photos(paths, index, stranger, [Path("ref.jpg")], False)
    assert no_match.value.code == 1


def test_curated_only_keeps_full_result(album, tmp_path):
    paths, index, ix = album
    report = tmp_path / "curation_report.json"
    report.write_text(
        json.dumps(
            {
                "photos": [
                    {"path": str(paths[0]), "decision": "pick"},
                    {"path": str(paths[1]), "decision": "discard"},
                    {"path": str(paths[3]), "decision": "pick"},
                ]
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "out"
    ref = [Path("ref.jpg")]
    _, full = find_person(index, ix, ref, out, "Alice")
    picked = main.load_picked_paths(report)
    matches, restricted = find_person(
        index, ix, ref, out, "Alice", allowed_paths=picked, subdir="from_curated"
    )
    assert [m.path for m in matches] == [str(paths[0])]
    assert restricted == full / "from_curated"
    assert len(list((full / "matches").iterdir())) == 2


@pytest.mark.parametrize(
    "extra",
    [
        ["--person", "r.jpg", "--no-index"],
        ["--person", "r.jpg", "--from-report", "x.json"],
        ["--name", "Alice"],
        ["--include-review"],
    ],
)
def test_rejected_flags(extra):
    with pytest.raises(SystemExit) as exc:
        main.parse_args(["-i", "in", "-o", "out", *extra])
    assert exc.value.code == 2
