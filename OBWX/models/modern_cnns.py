import torch.nn as nn
from torchvision import models
from .base import BaseClassifier


def safe_load_weights(model_builder, weight_enum, model_name):
    try:
        return model_builder(weights=weight_enum)
    except Exception as e:
        print(f"Warning: {model_name} weights not available, using random init")
        return model_builder(weights=None)


def replace_last_linear(model, num_classes):
    last_linear_name = None
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            last_linear_name = name

    if last_linear_name is None:
        raise ValueError("No Linear layer found")

    in_features = getattr(model, last_linear_name.split('.')[-1]).in_features

    parent = model
    for part in last_linear_name.split('.')[:-1]:
        parent = getattr(parent, part)

    setattr(parent, last_linear_name.split('.')[-1], nn.Linear(in_features, num_classes))


class ConvNeXtTinyClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = safe_load_weights(
            models.convnext_tiny,
            models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
            "ConvNeXt-Tiny"
        )
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class MaxViTClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = safe_load_weights(
            models.maxvit_t,
            models.MaxVit_T_Weights.IMAGENET1K_V1,
            "MaxViT-T"
        )
        replace_last_linear(self.backbone, num_classes)

    def forward(self, x):
        return self.backbone(x)


class RegNetY4GFClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        try:
            self.backbone = safe_load_weights(
                models.regnet_y_4gf,
                models.RegNet_Y_4GF_Weights.IMAGENET1K_V1,
                "RegNetY-4GF"
            )
        except AttributeError:
            self.backbone = safe_load_weights(
                models.regnet_y_400mf,
                models.RegNet_Y_400MF_Weights.IMAGENET1K_V1,
                "RegNetY-400MF"
            )
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class EfficientNetV2SClassifier(BaseClassifier):
    def __init__(self, num_classes: int):
        super().__init__(num_classes)
        self.backbone = safe_load_weights(
            models.efficientnet_v2_s,
            models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
            "EfficientNetV2-S"
        )
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)
