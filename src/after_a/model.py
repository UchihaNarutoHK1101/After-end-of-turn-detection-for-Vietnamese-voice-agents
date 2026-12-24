"""Bộ phân loại end-of-turn: encoder Whisper + attention pooling + MLP.

Kiến trúc theo SmartTurnV3Model trong https://github.com/pipecat-ai/smart-turn (BSD-2-Clause).
Khác bản gốc: forward trả về logit, không phải xác suất.
"""

import torch
from torch import nn
from transformers import WhisperConfig, WhisperModel
from transformers.models.whisper.modeling_whisper import WhisperEncoder

N_FRAMES = 800  # 8 giây mel, bước 10 ms
N_POSITIONS = N_FRAMES // 2


class EotModel(nn.Module):
    def __init__(self, config: WhisperConfig):
        super().__init__()
        config.max_source_positions = N_POSITIONS
        self.encoder = WhisperEncoder(config)
        d = config.d_model
        self.pool_attention = nn.Sequential(nn.Linear(d, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = nn.Sequential(
            nn.Linear(d, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    @classmethod
    def from_whisper(cls, name: str) -> "EotModel":
        """Encoder lấy từ checkpoint Whisper/PhoWhisper, head khởi tạo mới."""
        source = WhisperModel.from_pretrained(name)
        state = source.encoder.state_dict()
        state["embed_positions.weight"] = state["embed_positions.weight"][:N_POSITIONS].clone()
        model = cls(source.config)
        model.encoder.load_state_dict(state)
        return model

    def set_trainable(self, encoder_layers: int) -> None:
        """0 = chỉ head; n = thêm n layer cuối; -1 = toàn bộ encoder."""
        for p in self.parameters():
            p.requires_grad = True
        if encoder_layers == -1:
            self.encoder.embed_positions.weight.requires_grad = False
            return
        for p in self.encoder.parameters():
            p.requires_grad = False
        if encoder_layers > 0:
            for module in [*self.encoder.layers[-encoder_layers:], self.encoder.layer_norm]:
                for p in module.parameters():
                    p.requires_grad = True

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        h = self.encoder(input_features).last_hidden_state
        w = torch.softmax(self.pool_attention(h), dim=1)
        return self.classifier((h * w).sum(dim=1)).squeeze(-1)
