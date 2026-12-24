"""Đo timeout và Smart Turn trên nhãn tự động, ghi báo cáo vào reports/.

uv run python -m after_a.baseline data/manifests/datahive.jsonl runs/baseline/smart_turn.jsonl
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

from after_a.manifest import read_manifest
from after_a.metrics import Operating, Tradeoff, auc, group_weights, interval
from after_a.policy import NEVER
from after_a.predict import read_predictions

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MAX_CUTS = (0.1, 0.2)


def spread(values: tuple[float, float], digits: int = 2) -> str:
    return f"[{values[0]:.{digits}f}, {values[1]:.{digits}f}]"


def describe(point: Operating) -> str:
    theta = "" if point.theta == NEVER else f"theta = {point.theta:.3f}, "
    return f"{theta}T = {point.timeout_s:.2f} s"


def plot(path: Path, timeout: Tradeoff, smart: Tradeoff) -> None:
    levels = np.linspace(0.01, 0.6, 120)
    figure, axes = plt.subplots(figsize=(7, 4.5), layout="constrained")
    axes.plot(levels * 100, timeout.curve(levels), color="#8a8a8a", lw=2, label="Timeout")
    axes.plot(levels * 100, smart.curve(levels), color="#1f5fbf", lw=2, label="Smart Turn v3.2")
    for cut in MAX_CUTS:
        axes.axvline(cut * 100, color="#cccccc", lw=1, ls=":", zorder=0)
    axes.set(
        xlabel="Tỉ lệ cắt lời tối đa (%)",
        ylabel="Thời gian chờ trung bình (giây)",
        title="Càng thấp càng tốt (nhãn tự động, DataHive)",
        xlim=(0, 60),
        ylim=(0, None),
    )
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(frameon=False)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="Báo cáo baseline trên nhãn tự động")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, default=Path("reports"))
    args = parser.parse_args()

    points = read_manifest(args.manifest)
    p = read_predictions(args.predictions, points)
    y = np.array([q.auto_label for q in points])
    gap = np.array([q.gap_s for q in points])
    conversation = np.array([q.conversation for q in points])
    names = np.unique(conversation)

    timeout = Tradeoff(y, np.zeros(len(y)), gap, conversation)
    # p = 0 ở mọi điểm; bỏ theta = 0 (luôn trả lời ngay) để chỉ còn timeout thuần
    timeout.thetas, timeout.cuts, timeout.fast = (
        timeout.thetas[1:],
        timeout.cuts[:, 1:],
        timeout.fast[:, 1:],
    )
    smart = Tradeoff(y, p, gap, conversation)
    weights = group_weights(len(names))
    index = np.searchsorted(names, conversation)

    aucs = [auc(y, p, w[index]) for w in weights]
    result = {
        "points": len(y),
        "label_1": int(y.sum()),
        "label_0": int((y == 0).sum()),
        "auc": auc(y, p),
        "auc_ci": interval(aucs),
        "auc_by_conversation": {
            str(n): auc(y[conversation == n], p[conversation == n]) for n in names
        },
        "operating": {},
    }
    rows = []
    for cut in MAX_CUTS:
        a, b = timeout.best(cut), smart.best(cut)
        boot = np.array([(timeout.best(cut, w).wait_s, smart.best(cut, w).wait_s) for w in weights])
        saved = interval(boot[:, 0] - boot[:, 1])
        verdict = "chưa kết luận được" if saved[0] <= 0 <= saved[1] else "CI không chứa 0"
        result["operating"][f"{cut:.0%}"] = {
            "timeout_wait_s": a.wait_s,
            "timeout_ci": interval(boot[:, 0]),
            "smart_turn_wait_s": b.wait_s,
            "smart_turn_ci": interval(boot[:, 1]),
            "saved_s": a.wait_s - b.wait_s,
            "saved_ci": saved,
        }
        rows.append(
            f"| {cut:.0%} | {a.wait_s:.2f} s {spread(interval(boot[:, 0]))} "
            f"| {b.wait_s:.2f} s {spread(interval(boot[:, 1]))} "
            f"| {a.wait_s - b.wait_s:+.2f} s {spread(saved)}, {verdict} "
            f"| {describe(a)}; {describe(b)} |"
        )

    args.out.mkdir(parents=True, exist_ok=True)
    plot(args.out / "baseline_auto.png", timeout, smart)
    (args.out / "baseline_auto.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    per_conversation = "\n".join(
        f"| {n} | {np.sum(conversation == n)} | {v:.3f} |"
        for n, v in result["auc_by_conversation"].items()
    )
    table = "\n".join(rows)
    report = f"""# Baseline trên nhãn tự động

File này do `after_a.baseline` sinh ra, đừng sửa tay.

**Nhãn ở đây là nhãn tự động**, suy ra từ việc ai nói tiếp theo, chưa có người nghe lại.
Ngưỡng được chọn trên chính dữ liệu này nên thời gian chờ là con số lạc quan.

- Dữ liệu: DataHive, {len(names)} cuộc, {len(y)} điểm quyết định
  ({result["label_1"]} nhãn 1 "xong", {result["label_0"]} nhãn 0 "chưa").
- AUC của Smart Turn v3.2: **{result["auc"]:.3f}**, CI 95% {spread(result["auc_ci"], 3)}.
  0,5 là đoán mò, 1,0 là phân biệt hoàn hảo.

## Thời gian chờ ngắn nhất theo mức cắt lời cho phép

| Cắt lời tối đa | Timeout | Smart Turn v3.2 | Smart Turn nhanh hơn | Cấu hình |
| --- | --- | --- | --- | --- |
{table}

CI 95% trong ngoặc vuông: bootstrap theo cuộc, {len(weights)} lần, mỗi lần chọn lại ngưỡng.
Smart Turn được phép chọn cả cấu hình "không bao giờ nói sớm", tức là timeout thuần, nên cột
"nhanh hơn" không thể âm. CI chạm 0 nghĩa là chưa thấy lợi ích rõ ràng.

![Đường đánh đổi](baseline_auto.png)

## AUC từng cuộc

| Cuộc | Số điểm | AUC |
| --- | --- | --- |
{per_conversation}
"""
    (args.out / "baseline_auto.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
