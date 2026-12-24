import pytest
from transformers import WhisperConfig

from after_a.model import EotModel

# Kích thước của openai/whisper-tiny, ghi thẳng ra để test không cần mạng.
TINY = {
    "d_model": 384,
    "encoder_layers": 4,
    "encoder_attention_heads": 6,
    "encoder_ffn_dim": 1536,
    "num_mel_bins": 80,
}


@pytest.mark.parametrize(
    ("encoder_layers", "expected"), [(0, 214_402), (2, 3_763_330), (-1, 7_846_786)]
)
def test_set_trainable_parameter_count(encoder_layers: int, expected: int) -> None:
    model = EotModel(WhisperConfig(**TINY))
    model.set_trainable(encoder_layers)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == expected
