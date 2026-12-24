"""Tải model và hội thoại DataHive (khoảng 230 MB), khóa đúng phiên bản.

uv run python -m after_a.fetch
"""

import hashlib
import shutil
import urllib.request
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

SILERO_COMMIT = "446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4"
SILERO_URL = (
    f"https://raw.githubusercontent.com/snakers4/silero-vad/{SILERO_COMMIT}"
    "/src/silero_vad/data/silero_vad.onnx"
)
# Bản Silero khác cho số điểm quyết định khác, nên phải khóa.
SHA256 = {
    "silero_vad.onnx": "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31",
    "smart-turn-v3.2-gpu.onnx": "ab8dc64b88713f90b571c15b714bd1330e6c883cad8763dacf65c9376dc539be",
}
SMART_TURN_REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
DATAHIVE_REVISION = "e10225cd4a5f84f5ad433d35e36627ffbce28bd0"


def main() -> None:
    models, audio = Path("models"), Path("data/raw/datahive")
    models.mkdir(parents=True, exist_ok=True)
    audio.mkdir(parents=True, exist_ok=True)

    urllib.request.urlretrieve(SILERO_URL, models / "silero_vad.onnx")
    hf_hub_download(
        "pipecat-ai/smart-turn-v3",
        "smart-turn-v3.2-gpu.onnx",
        revision=SMART_TURN_REVISION,
        local_dir=models,
    )
    for name, expected in SHA256.items():
        if hashlib.sha256((models / name).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"{name}: sai SHA-256")

    snapshot = snapshot_download(
        "datahiveai/vietnamese-conversations-sample",
        repo_type="dataset",
        revision=DATAHIVE_REVISION,
        allow_patterns="preview/*.mp3",
    )
    for source in sorted(Path(snapshot, "preview").glob("*.mp3")):
        shutil.copy(source, audio / source.name)
    print(f"xong: {len(list(audio.glob('*.mp3')))} cuộc hội thoại trong {audio}")


if __name__ == "__main__":
    main()
