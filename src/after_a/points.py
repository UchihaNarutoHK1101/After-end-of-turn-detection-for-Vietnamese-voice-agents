"""Đoạn nói của hai kênh -> điểm quyết định kèm nhãn tự động.

uv run python -m after_a.points data/raw/datahive data/manifests/datahive.jsonl

Nhãn tự động chỉ dựa vào ai nói tiếp theo, chưa có người nghe lại.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

from after_a.audio import SAMPLE_RATE, SILENCE_S, WINDOW_S, read_audio
from after_a.manifest import Point, write_manifest
from after_a.vad import Segment, speech_probabilities, speech_segments

MIN_TURN_SPEECH_S = 1.0  # lượt có ít tiếng nói hơn mức này thì bỏ
MIN_REPLY_S = 1.0  # bên kia nói ngắn hơn mức này chỉ là tiếng đệm ("ừ", "dạ")
REPLY_MERGE_GAP_S = 0.5
MAX_GAP_S = 10.0
LEAD_IN_S = 0.2


class Decision(NamedTuple):
    start_s: float
    t_end_s: float
    gap_s: float
    label: int


def turn_start_index(own: list[Segment], other: list[Segment], i: int) -> int:
    """Lùi từ đoạn i về đoạn đầu lượt: dừng khi bên kia đã nói ít nhất 1 giây ở giữa."""
    while i > 0 and not any(
        end - start >= MIN_REPLY_S and start < own[i][0] and end > own[i - 1][1]
        for start, end in other
    ):
        i -= 1
    return i


def reply_end(replies: list[Segment]) -> float:
    """Điểm kết thúc câu đáp, sau khi nối các đoạn cách nhau dưới 0,5 giây."""
    end = replies[0][1]
    for next_start, next_end in replies[1:]:
        if next_start - end >= REPLY_MERGE_GAP_S:
            break
        end = next_end
    return end


def decide(own: list[Segment], other: list[Segment], i: int, duration_s: float) -> Decision | str:
    """Điểm quyết định ở cuối đoạn own[i], hoặc lý do bỏ qua."""
    t_end = own[i][1]
    if any(start < t_end < end for start, end in other):
        return "overlap"

    first = turn_start_index(own, other, i)
    if sum(end - start for start, end in own[first : i + 1]) < MIN_TURN_SPEECH_S:
        return "short_turn"

    own_next = own[i + 1][0] if i + 1 < len(own) else duration_s
    replies = [s for s in other if s[0] >= t_end]
    reply_start = replies[0][0] if replies else duration_s
    if own_next < reply_start:
        label, gap = 0, own_next - t_end
    else:
        reply_length = reply_end(replies) - reply_start if replies else 0.0
        if reply_length < MIN_REPLY_S or own_next < reply_start + MIN_REPLY_S:
            return "backchannel_or_contested"
        label, gap = 1, reply_start - t_end
    if gap > MAX_GAP_S:
        return "gap_too_long"

    start = max(own[first][0] - LEAD_IN_S, t_end + SILENCE_S - WINDOW_S, 0.0)
    return Decision(start, t_end, gap, label)


def decision_points(
    own: list[Segment], other: list[Segment], duration_s: float
) -> tuple[list[Decision], Counter[str]]:
    points: list[Decision] = []
    skipped: Counter[str] = Counter()
    for i in range(len(own)):
        result = decide(own, other, i, duration_s)
        if isinstance(result, str):
            skipped[result] += 1
        else:
            points.append(result)
    return points, skipped


def conversation_points(
    path: Path, vad_model: str, source: str, split: str
) -> tuple[list[Point], Counter[str]]:
    audio = read_audio(path)
    probabilities = speech_probabilities(audio, vad_model)
    segments = [speech_segments(probabilities[:, k]) for k in (0, 1)]
    points: list[Point] = []
    skipped: Counter[str] = Counter()
    for k in (0, 1):
        found, dropped = decision_points(segments[k], segments[1 - k], len(audio) / SAMPLE_RATE)
        skipped += dropped
        points += [
            Point(
                id=f"{path.stem}-{k}-{round(d.t_end_s * 100):06d}",
                source=source,
                conversation=path.stem,
                speaker="unknown",
                audio=path.as_posix(),
                channel=k,
                start_s=d.start_s,
                t_end_s=d.t_end_s,
                gap_s=d.gap_s,
                auto_label=d.label,
                human_label=None,
                split=split,
            )
            for d in found
        ]
    return points, skipped


def main() -> None:
    parser = argparse.ArgumentParser(description="Tạo manifest từ thư mục hội thoại hai kênh")
    parser.add_argument("audio_dir", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--vad", default="models/silero_vad.onnx")
    parser.add_argument("--source", default="datahive")
    parser.add_argument("--split", default="train")
    args = parser.parse_args()

    files = sorted(p for p in args.audio_dir.iterdir() if p.suffix in {".mp3", ".wav"})
    if not files:
        parser.error(f"không có file .mp3 hay .wav trong {args.audio_dir}")
    work = partial(conversation_points, vad_model=args.vad, source=args.source, split=args.split)
    points: list[Point] = []
    skipped: Counter[str] = Counter()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for found, dropped in pool.map(work, files):
            points += found
            skipped += dropped
    write_manifest(args.manifest, points)
    done = sum(p.auto_label == 1 for p in points)
    print(f"{len(points)} điểm: {done} nhãn 1, {len(points) - done} nhãn 0")
    print("bỏ qua:", dict(skipped))


if __name__ == "__main__":
    main()
