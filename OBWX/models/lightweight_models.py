import torch.nn as nn
from torchvision import models
from .base import BaseClassifier
from .modern_cnns import safe_load_weights, replace_last_linear


class MobileNetV3LargeClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = safe_load_weights(
            models.mobilenet_v3_large,
            models.MobileNet_V3_Large_Weights.IMAGENET1K_V1,
            "MobileNetV3-Large"
        )
        replace_last_linear(self.backbone, num_classes)

    def forward(self, x):
        return self.backbone(x)


class ShuffleNetV2Classifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = safe_load_weights(
            models.shufflenet_v2_x1_0,
            models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
            "ShuffleNetV2"
        )
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)