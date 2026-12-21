"""One bad photo must not crash a run or be cached as having no faces."""

import pytest
from PIL import Image

from test_detective_index import _detective
from test_face_index import StubIndexer, _photos

from agents.face_indexer import FaceIndexer, FaceModelError, ImageLoadError
from agents.person_finder import load_reference
from utils.image_utils import extract_exif_timestamp


class FailingIndexer(StubIndexer):
    def __init__(self, faces_by_name, errors):
        super().__init__(faces_by_name)
        self.errors = errors

    def detect(self, path):
        if path.name in self.errors:
            raise self.errors[path.name]
        return super().detect(path)


@pytest.mark.parametrize("ext", ["bmp", "tif", "png", "jpg"])
def test_timestamp_without_exif(tmp_path, ext):
    path = tmp_path / f"x.{ext}"
    Image.new("RGB", (8, 8)).save(path)
    assert extract_exif_timestamp(path) is None


@pytest.mark.parametrize(
    "ext, tags",
    [
        ("jpg", {0x8769: {36867: "2026:08:21 10:41:50"}}),  # DateTimeOriginal
        ("tif", {306: "2026:08:21 10:41:50"}),  # DateTime
    ],
)
def test_timestamp_from_exif(tmp_path, ext, tags):
    path = tmp_path / f"x.{ext}"
    exif = Image.Exif()
    for tag, value in tags.items():
        exif[tag] = value
    Image.new("RGB", (8, 8)).save(path, exif=exif)
    assert extract_exif_timestamp(path) == "2026-08-21T10:41:50"


def test_unreadable_image_raises(tmp_path):
    path = tmp_path / "broken.jpg"
    path.write_bytes(b"not an image")
    with pytest.raises(ImageLoadError):
        FaceIndexer().detect(path)


def test_failed_photo_is_skipped_then_retried(tmp_path):
    paths = _photos(tmp_path, ["a.jpg", "b.jpg", "c.jpg"])
    faces = {"a.jpg": [1], "b.jpg": [2], "c.jpg": [3]}
    bad = FailingIndexer(faces, {"b.jpg": ImageLoadError("locked")})
    index, stats = bad.update(paths, tmp_path / "index")
    assert stats.failed == 1 and stats.added == 2
    assert index.faces_for(paths[1]) is None

    good = StubIndexer(faces)
    index, stats = good.update(paths, tmp_path / "index")
    assert good.calls == ["b.jpg"] and len(index.faces) == 3


def test_model_failure_still_aborts(tmp_path):
    paths = _photos(tmp_path, ["a.jpg"])
    bad = FailingIndexer({}, {"a.jpg": FaceModelError("no model")})
    with pytest.raises(FaceModelError):
        bad.update(paths, tmp_path / "index")


def test_detective_and_reference_tolerate_bad_photos(tmp_path):
    paths = [p.resolve() for p in _photos(tmp_path, ["a.jpg", "b.jpg"])]
    bad = FailingIndexer(
        {}, {"a.jpg": ImageLoadError("unreadable"), "b.jpg": ValueError("boom")}
    )
    records = _detective(bad, None).process(paths)
    assert "error" not in records[0] and records[0]["face_count"] == 0
    assert records[1]["error"] == "analysis_failed"
    assert load_reference(bad, paths[0]) is None
