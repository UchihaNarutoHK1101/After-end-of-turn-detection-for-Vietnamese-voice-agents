"""Manifest JSONL: mỗi dòng là một điểm quyết định."""

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from pathlib import Path

SOURCES = {"datahive", "recorded", "synthetic"}
SPLITS = {"train", "test"}


@dataclass(frozen=True)
class Point:
    id: str
    source: str
    conversation: str
    speaker: str
    audio: str
    channel: int
    start_s: float
    t_end_s: float
    gap_s: float | None
    auto_label: int | None
    human_label: int | None
    split: str


def check(points: Iterable[Point]) -> None:
    """Báo ValueError ở dòng sai đầu tiên."""
    points = list(points)
    repeated = [i for i, n in Counter(p.id for p in points).items() if n > 1]
    if repeated:
        raise ValueError(f"id bị trùng: {repeated[:3]}")
    for p in points:
        problems = {
            "source": p.source not in SOURCES,
            "split": p.split not in SPLITS,
            "nhãn": any(v not in (0, 1, None) for v in (p.auto_label, p.human_label)),
            "thời gian": not 0 <= p.start_s < p.t_end_s,
            "gap_s": (p.gap_s is None) != (p.source == "synthetic")
            or (p.gap_s is not None and p.gap_s < 0),
        }
        wrong = [name for name, bad in problems.items() if bad]
        if wrong:
            raise ValueError(f"{p.id}: sai {', '.join(wrong)}")


def write_manifest(path: str | Path, points: list[Point]) -> None:
    check(points)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(asdict(p), ensure_ascii=False) + "\n" for p in points)
    path.write_text("".join(lines), encoding="utf-8")


def read_manifest(path: str | Path) -> list[Point]:
    names = {f.name for f in fields(Point)}
    points = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        row = json.loads(line)
        if row.keys() != names:
            raise ValueError(f"dòng {number}: sai tên cột {sorted(row.keys() ^ names)}")
        points.append(Point(**row))
    check(points)
    return points
