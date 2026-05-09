import torch.nn as nn
from torchvision import models
from .base import BaseClassifier
from .modern_cnns import safe_load_weights


class HybridCNNTransformerClassifier(BaseClassifier):
    def __init__(self, num_classes: int, cnn_backbone='resnet18',
                 transformer_dim=512, num_heads=8, num_layers=2):
        super().__init__(num_classes)

        if cnn_backbone == 'resnet18':
            self.cnn = safe_load_weights(
                models.resnet18,
                models.ResNet18_Weights.IMAGENET1K_V1,
                "ResNet18"
            )
            self.cnn.fc = nn.Identity()
            cnn_out_dim = 512
        else:
            raise ValueError(f"Unsupported backbone: {cnn_backbone}")

        self.proj = nn.Linear(cnn_out_dim, transformer_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=transformer_dim,
            nhead=num_heads,
            dim_feedforward=transformer_dim * 4,
            dropout=0.1,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.classifier = nn.Sequential(
            nn.LayerNorm(transformer_dim),
            nn.Linear(transformer_dim, num_classes)
        )

    def forward(self, x):
        cnn_feat = self.cnn(x)
        feat = self.proj(cnn_feat).unsqueeze(1)
        encoded = self.transformer(feat)
        out = encoded.squeeze(1)
        return self.classifier(out)
