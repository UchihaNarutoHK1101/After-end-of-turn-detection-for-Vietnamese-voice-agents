"""Chuyển trọng số ONNX fp32 của Smart Turn v3.2 sang EotModel (PyTorch).

uv run python -m after_a.port_smart_turn models/smart-turn-v3.2-gpu.onnx models/smart_turn_v32.pt
"""

import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from transformers import WhisperConfig

from after_a.model import N_FRAMES, EotModel


def load_state(path: str) -> dict[str, torch.Tensor]:
    graph = onnx.load(path).graph
    weights = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
    state = {k.removeprefix("inner."): v for k, v in weights.items() if k.startswith("inner.")}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    layer = 0
    for node in graph.node:
        if node.op_type != "MatMul" or node.input[1] not in weights:
            continue
        matrix = weights[node.input[1]].T
        bias = [
            i
            for n in consumers.get(node.output[0], [])
            if n.op_type == "Add"
            for i in n.input
            if i.startswith("inner.") and i.endswith(".bias")
        ]
        if bias:
            state[bias[0].removeprefix("inner.").removesuffix("bias") + "weight"] = matrix
            if bias[0].endswith("fc2.bias"):
                layer += 1
        elif matrix.shape == (1, 256):
            state["pool_attention.2.weight"] = matrix
        else:  # k_proj là lớp duy nhất không có bias
            state[f"encoder.layers.{layer}.self_attn.k_proj.weight"] = matrix
    return {k: torch.tensor(np.array(v)) for k, v in state.items()}


def main(src: str, dst: str) -> None:
    model = EotModel(WhisperConfig.from_pretrained("openai/whisper-tiny"))
    missing, unexpected = model.load_state_dict(load_state(src), strict=False)
    print("missing", missing, "unexpected", unexpected)
    model.eval()
    x = np.random.default_rng(0).normal(size=(4, 80, N_FRAMES)).astype(np.float32)
    want = ort.InferenceSession(src).run(None, {"input_features": x})[0].ravel()
    with torch.no_grad():
        got = torch.sigmoid(model(torch.tensor(x))).numpy()
    gap = float(np.abs(want - got).max())
    print("max |onnx - torch| =", gap)
    if unexpected or gap > 1e-3:
        sys.exit("Trọng số chuyển sang không khớp.")
    torch.save(model.state_dict(), dst)


if __name__ == "__main__":
    main(*sys.argv[1:])
