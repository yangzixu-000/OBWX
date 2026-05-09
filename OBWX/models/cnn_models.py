import torch.nn as nn
from torchvision import models
from .base import BaseClassifier


class ResNet18Classifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class EfficientNetB3Classifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = models.efficientnet_b3(weights=models.EfficientNet_B3_Weights.IMAGENET1K_V1)

        for i, param in enumerate(self.backbone.parameters()):
            if i < 100:
                param.requires_grad = False

        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, 1024),
            nn.BatchNorm1d(1024),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.2, inplace=True),
            nn.Linear(1024, 512),
            nn.BatchNorm1d(512),
            nn.SiLU(inplace=True),
            nn.Dropout(p=0.1, inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class DenseNet121Classifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.base = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
        self.features = self.base.features

        self.attention = nn.Sequential(
            nn.Conv2d(1024, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 256, kernel_size=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 1, kernel_size=1),
            nn.Sigmoid()
        )

        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.4),
            nn.Linear(1024, 1024),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(1024),
            nn.Dropout(0.2),
            nn.Linear(1024, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        features = self.features(x)
        attn = self.attention(features)
        weighted_features = features * attn
        return self.classifier(weighted_features)
