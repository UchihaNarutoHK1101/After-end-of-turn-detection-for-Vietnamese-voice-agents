"""python cham.py nhan_ban.csv nhan_nguoi_2.csv   (cần numpy, scikit-learn)"""
import csv, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import cohen_kappa_score, roc_auc_score

def read(p):
    return {int(r["id"]): r["label"] for r in csv.DictReader(open(p, encoding="utf-8"))}

key = {int(r["id"]): r for r in csv.DictReader(open(Path(__file__).with_name("dap_an_KHONG_MO_TRUOC.csv"), encoding="utf-8"))}
a = read(sys.argv[1])
rng = np.random.default_rng(0)
verdict = {}

def level(x, go, stop, higher=True):
    if higher:
        return "TIẾP TỤC" if x >= go else "DỪNG" if x < stop else "Ở GIỮA"
    return "TIẾP TỤC" if x <= go else "DỪNG" if x >= stop else "Ở GIỮA"

if len(sys.argv) > 2:
    b = read(sys.argv[2])
    ids = sorted(set(a) & set(b))
    x, y = np.array([a[i] for i in ids]), np.array([b[i] for i in ids])
    k = cohen_kappa_score(x, y)
    bs = []
    for _ in range(1000):
        j = rng.integers(0, len(ids), len(ids))
        if len(set(x[j]) | set(y[j])) > 1:
            bs.append(cohen_kappa_score(x[j], y[j]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    verdict["Kappa"] = level(k, 0.70, 0.60)
    print(f"Kappa (3 lựa chọn, {len(ids)} mẫu chung): {k:.3f}, CI [{lo:.2f}, {hi:.2f}]")
else:
    print("Chưa có người gán thứ hai nên chưa tính kappa.")

ids = [i for i in sorted(a) if a[i] in ("0", "1")]
y = np.array([int(a[i]) for i in ids])
print(f"Mẫu có nhãn rõ: {len(ids)}/{len(a)}; xong {y.sum()}, chưa {(y == 0).sum()}")
if len(set(y)) < 2:
    sys.exit("Cần có cả hai loại nhãn để tính AUC.")
col = lambda c: np.array([float(key[i][c]) for i in ids])
st, head, conv, auto = col("smart_turn_v32_gpu"), col("head_loco"), col("conversation"), col("auto_label")
A, B = roc_auc_score(y, st), roc_auc_score(y, head)
d, da = [], []
for _ in range(2000):
    j = rng.integers(0, len(ids), len(ids))
    if len(set(y[j])) == 2:
        p, q = roc_auc_score(y[j], st[j]), roc_auc_score(y[j], head[j])
        da.append(p); d.append(q - p)
wins = total = 0
for c in sorted(set(conv)):
    m = conv == c
    if len(set(y[m])) == 2:
        total += 1
        wins += roc_auc_score(y[m], head[m]) > roc_auc_score(y[m], st[m])
print(f"Nhãn tự động khớp nhãn tay: xong {np.mean(auto[y == 1] == 1):.0%}, chưa {np.mean(auto[y == 0] == 0):.0%}")
print(f"AUC Smart Turn v3.2: {A:.3f}, CI [{np.percentile(da, 2.5):.2f}, {np.percentile(da, 97.5):.2f}]")
print(f"AUC sau khi train lớp cuối: {B:.3f}, tăng {B - A:+.3f}, CI [{np.percentile(d, 2.5):+.2f}, {np.percentile(d, 97.5):+.2f}], tốt hơn ở {wins}/{total} cuộc")
verdict["AUC Smart Turn"] = level(A, 0.85, 0.90, higher=False)
lo, hi = np.percentile(d, [2.5, 97.5])
# 200 mẫu quá ít để đo mức tăng nhỏ, nên chỉ kết luận khi CI nằm hẳn một phía.
verdict["Mức tăng"] = "TIẾP TỤC" if lo > 0 else "DỪNG" if hi < 0.02 else "CHƯA ĐỦ DỮ LIỆU (không tính vào quyết định)"
print("\n" + "\n".join(f"{k}: {v}" for k, v in verdict.items()))
print("Ngưỡng số người đồng ý gọi thu âm (từ 6 người) bạn tự kiểm tra.")
