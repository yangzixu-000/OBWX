import torch.nn as nn
from torchvision import models
from .base import BaseClassifier


class ViTClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)

        for param in list(self.vit.parameters())[:-30]:
            param.requires_grad = False

        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.vit(x)


class SwinTransformerClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.swin = models.swin_t(weights=models.Swin_T_Weights.IMAGENET1K_V1)

        for param in list(self.swin.parameters())[:-25]:
            param.requires_grad = False

        in_features = self.swin.head.in_features
        self.swin.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.swin(x)
