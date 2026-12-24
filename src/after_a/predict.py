"""Chạy một model ONNX trên manifest, ghi mỗi điểm một xác suất.

uv run python -m after_a.predict models/smart-turn-v3.2-gpu.onnx \
    data/manifests/datahive.jsonl runs/baseline/smart_turn.jsonl
"""

import argparse
import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from pathlib import Path

import numpy as np
import onnxruntime as ort

from after_a.audio import decision_window, log_mel, read_audio
from after_a.manifest import Point, read_manifest

THREADS = 4


def predict(model_path: str | Path, points: list[Point]) -> Iterator[tuple[str, float]]:
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), options)

    with ThreadPoolExecutor(THREADS) as pool:
        for path, group in groupby(points, key=lambda p: p.audio):
            batch = list(group)
            samples = read_audio(path)

            def probability(point: Point, samples: np.ndarray = samples) -> float:
                window = decision_window(samples[:, point.channel], point.start_s, point.t_end_s)
                output = session.run(None, {"input_features": log_mel(window)[None]})[0]
                return float(np.ravel(output)[0])

            yield from zip([p.id for p in batch], pool.map(probability, batch), strict=True)


def read_predictions(path: str | Path, points: list[Point]) -> np.ndarray:
    """Xác suất theo đúng thứ tự của points."""
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r["p"] for r in rows}
    missing = [p.id for p in points if p.id not in by_id]
    if missing:
        raise ValueError(f"thiếu dự đoán cho {len(missing)} điểm, ví dụ {missing[0]}")
    return np.array([by_id[p.id] for p in points])


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy model ONNX trên manifest")
    parser.add_argument("model", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for point_id, p in predict(args.model, read_manifest(args.manifest)):
            f.write(json.dumps({"id": point_id, "p": p}) + "\n")


if __name__ == "__main__":
    main()
