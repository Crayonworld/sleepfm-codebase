from typing import Sequence

import torch
from torch import nn

try:
    from ..config import MODALITY_TYPES
except ImportError:  # Support direct imports when sleepfm is on sys.path.
    try:
        from config import MODALITY_TYPES
    except ImportError:
        MODALITY_TYPES = ["respiratory", "sleep_stages", "ekg"]


class GatedFusionHead(nn.Module):
    def __init__(
        self,
        input_dim=512,
        projection_dim=256,
        hidden_dim=128,
        num_classes=2,
        dropout=0.2,
        modality_names=("respiratory", "sleep_stages", "ekg"),
    ):
        super().__init__()
        if len(modality_names) == 0:
            raise ValueError("modality_names must contain at least one modality.")

        self.input_dim = input_dim
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.modality_names = tuple(modality_names)

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, projection_dim),
                    nn.LayerNorm(projection_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in self.modality_names
            ]
        )
        self.gate = nn.Linear(projection_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, *modalities):
        if modalities:
            x = torch.stack((x, *modalities), dim=1)
        elif isinstance(x, Sequence) and not torch.is_tensor(x):
            x = torch.stack(tuple(x), dim=1)

        if x.ndim != 3:
            raise ValueError(
                f"Expected input shape [B, {len(self.modality_names)}, {self.input_dim}], got {tuple(x.shape)}."
            )
        if x.shape[1] != len(self.modality_names):
            raise ValueError(
                f"Expected {len(self.modality_names)} modalities, got {x.shape[1]}."
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(f"Expected input_dim {self.input_dim}, got {x.shape[2]}.")

        projected = [
            projection(x[:, modality_idx, :])
            for modality_idx, projection in enumerate(self.projections)
        ]
        z = torch.stack(projected, dim=1)
        gate_logits = self.gate(z)
        modality_weights = torch.softmax(gate_logits, dim=1).squeeze(-1)
        fused = torch.sum(z * modality_weights.unsqueeze(-1), dim=1)
        logits = self.classifier(fused)
        return logits, modality_weights


class MLPGatedFusionHead(GatedFusionHead):
    def __init__(
        self,
        input_dim=512,
        projection_dim=256,
        hidden_dim=128,
        gate_hidden_dim=64,
        gate_mlp_layers=2,
        num_classes=2,
        dropout=0.2,
        modality_names=("respiratory", "sleep_stages", "ekg"),
    ):
        super().__init__(
            input_dim=input_dim,
            projection_dim=projection_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            dropout=dropout,
            modality_names=modality_names,
        )
        if gate_mlp_layers <= 0:
            raise ValueError("gate_mlp_layers must be positive.")

        self.gate_hidden_dim = gate_hidden_dim
        self.gate_mlp_layers = gate_mlp_layers

        gate_layers = []
        in_dim = projection_dim
        for _ in range(gate_mlp_layers):
            gate_layers.extend(
                [
                    nn.Linear(in_dim, gate_hidden_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ]
            )
            in_dim = gate_hidden_dim
        gate_layers.append(nn.Linear(in_dim, 1))
        self.gate = nn.Sequential(*gate_layers)


class ModalityTransformerFusion(nn.Module):
    def __init__(
        self,
        input_dim=512,
        projection_dim=256,
        hidden_dim=128,
        num_classes=2,
        dropout=0.2,
        modality_names=tuple(MODALITY_TYPES),
        num_heads=4,
        num_transformer_layers=1,
        transformer_ff_dim=512,
    ):
        super().__init__()
        if len(modality_names) == 0:
            raise ValueError("modality_names must contain at least one modality.")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive.")
        if projection_dim % num_heads != 0:
            raise ValueError(
                f"projection_dim {projection_dim} must be divisible by num_heads {num_heads}."
            )
        if num_transformer_layers <= 0:
            raise ValueError("num_transformer_layers must be positive.")

        self.input_dim = input_dim
        self.projection_dim = projection_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.modality_names = tuple(modality_names)
        self.num_heads = num_heads
        self.num_transformer_layers = num_transformer_layers
        self.transformer_ff_dim = transformer_ff_dim

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(input_dim, projection_dim),
                    nn.LayerNorm(projection_dim),
                    nn.GELU(),
                    nn.Dropout(dropout),
                )
                for _ in self.modality_names
            ]
        )
        self.modality_type_embedding = nn.Parameter(
            torch.empty(len(self.modality_names), projection_dim)
        )
        self.cls_token = nn.Parameter(torch.empty(1, 1, projection_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=projection_dim,
            nhead=num_heads,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_transformer_layers,
        )
        self.classifier = nn.Sequential(
            nn.Linear(projection_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.attention_pool = nn.Linear(projection_dim, 1)

        nn.init.trunc_normal_(self.modality_type_embedding, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x, *modalities):
        if modalities:
            x = torch.stack((x, *modalities), dim=1)
        elif isinstance(x, Sequence) and not torch.is_tensor(x):
            x = torch.stack(tuple(x), dim=1)

        if x.ndim != 3:
            raise ValueError(
                f"Expected input shape [B, {len(self.modality_names)}, {self.input_dim}], got {tuple(x.shape)}."
            )
        if x.shape[1] != len(self.modality_names):
            raise ValueError(
                f"Expected {len(self.modality_names)} modalities, got {x.shape[1]}."
            )
        if x.shape[2] != self.input_dim:
            raise ValueError(f"Expected input_dim {self.input_dim}, got {x.shape[2]}.")

        projected = [
            projection(x[:, modality_idx, :])
            for modality_idx, projection in enumerate(self.projections)
        ]
        z = torch.stack(projected, dim=1)
        z = z + self.modality_type_embedding.unsqueeze(0)
        cls = self.cls_token.expand(z.shape[0], -1, -1)
        tokens = torch.cat([cls, z], dim=1)
        transformer_output = self.transformer(tokens)

        fused = transformer_output[:, 0, :]
        logits = self.classifier(fused)

        attention_scores = self.attention_pool(transformer_output[:, 1:, :])
        modality_weights = torch.softmax(attention_scores.squeeze(-1), dim=1)
        return logits, modality_weights
