from dataclasses import replace
from pathlib import Path

import pytest

from after_a.manifest import Point, read_manifest, write_manifest

POINT = Point(
    id="rec03-0-004120",
    source="recorded",
    conversation="rec03",
    speaker="p03",
    audio="data/raw/recorded/rec03_partner.wav",
    channel=0,
    start_s=34.02,
    t_end_s=41.2,
    gap_s=0.84,
    auto_label=0,
    human_label=None,
    split="test",
)


def test_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "manifests" / "a.jsonl"
    write_manifest(path, [POINT])
    assert read_manifest(path) == [POINT]


@pytest.mark.parametrize(
    "change",
    [
        {"source": "youtube"},
        {"split": "validation"},
        {"auto_label": 2},
        {"start_s": 50.0},
        {"gap_s": None},
        {"source": "synthetic"},
    ],
)
def test_bad_point_is_rejected(tmp_path: Path, change: dict) -> None:
    with pytest.raises(ValueError, match="rec03"):
        write_manifest(tmp_path / "a.jsonl", [replace(POINT, **change)])


def test_duplicate_id_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="trùng"):
        write_manifest(tmp_path / "a.jsonl", [POINT, POINT])
