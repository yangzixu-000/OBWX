import logging
import torch
import torch.nn as nn
from torchvision import models
from .base import BaseClassifier
from .cnn_models import (
    safe_load_weights,
    apply_freeze_by_modules,
    get_freeze_patterns,
    MLPHead,
    init_weights
)

logger = logging.getLogger(__name__)

def _get_mlp_config(config: dict, default_hidden=None, default_dropout=None, default_activation='gelu'):

    if default_hidden is None:
        default_hidden = [1024, 512]
    if default_dropout is None:
        default_dropout = [0.3, 0.2]
    return (
        config.get('hidden_dims', default_hidden),
        config.get('dropout_rates', default_dropout),
        config.get('activation', default_activation)
    )

def get_transformer_freeze_patterns(model_name: str, freeze_strategy: str = 'frozen'):

    name_map = {
        'ViT-B/16': 'ViT',
        'Swin Transformer': 'Swin Transformer',
    }
    normalized_name = name_map.get(model_name, model_name)
    return get_freeze_patterns(normalized_name, freeze_strategy)

def _handle_freeze(backbone, model_name: str, freeze_strategy: str, logger_obj):

    if freeze_strategy in ['frozen', 'partial']:
        freeze_patterns, unfreeze_patterns = get_transformer_freeze_patterns(model_name, freeze_strategy)
        frozen_count, trainable_count = apply_freeze_by_modules(backbone, freeze_patterns, unfreeze_patterns)
        logger_obj.info(
            f"  {model_name} | freeze={freeze_strategy} | "
            f"frozen={frozen_count} | trainable={trainable_count}"
        )
        return frozen_count, trainable_count
    elif freeze_strategy == 'full':
        logger_obj.info(f"  {model_name} | freeze=full (no freezing)")
        return 0, sum(p.numel() for p in backbone.parameters())
    else:
        logger_obj.warning(f"  Unknown freeze_strategy '{freeze_strategy}', using full as fallback")
        return 0, sum(p.numel() for p in backbone.parameters())

class ViTClassifier(BaseClassifier):

    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}

        freeze_strategy = config.get("freeze_strategy", "frozen")
        hidden_dims, dropout_rates, activation = _get_mlp_config(
            config, [1024, 512], [0.3, 0.2], 'gelu'
        )
        self.lr_scale_backbone = config.get("lr_scale_backbone", 0.1)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)

        self.backbone = safe_load_weights(
            models.vit_b_16,
            models.ViT_B_16_Weights.IMAGENET1K_V1,
            "ViT-B/16"
        )

        _handle_freeze(self.backbone, 'ViT-B/16', freeze_strategy, logger)

        in_features = self.backbone.heads.head.in_features
        self.backbone.heads.head = MLPHead(
            in_features, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation
        )
        self.backbone.heads.head.apply(init_weights)

        self._has_forward_features = hasattr(self.backbone, 'forward_features')

        logger.info(
            f"ViT-B/16 | freeze={freeze_strategy} | "
            f"has_forward_features={self._has_forward_features} | "
            f"lr_scale_backbone={self.lr_scale_backbone}"
        )

    def forward(self, x):
        return self.backbone(x)

    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):

        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head

        backbone_params, head_params = [], []
        for name, param in self.backbone.named_parameters():

            if "heads" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        cnt_backbone = sum(p.numel() for p in backbone_params)
        cnt_head = sum(p.numel() for p in head_params)
        logger.info(
            f"ViT-B/16 param groups: backbone={cnt_backbone:,}(lr_scale={lr_scale_backbone}), "
            f"head={cnt_head:,}(lr_scale={lr_scale_head})"
        )

        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head}
        ]

    def get_features(self, x):

        if self._has_forward_features:
            return self.backbone.forward_features(x)
        else:

            x = self.backbone._process_input(x)
            x = self.backbone.encoder(x)
            return x

class SwinTransformerClassifier(BaseClassifier):

    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}

        freeze_strategy = config.get("freeze_strategy", "frozen")
        hidden_dims, dropout_rates, activation = _get_mlp_config(
            config, [1024, 512], [0.3, 0.2], 'gelu'
        )
        self.lr_scale_backbone = config.get("lr_scale_backbone", 0.1)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)

        self.backbone = safe_load_weights(
            models.swin_t,
            models.Swin_T_Weights.IMAGENET1K_V1,
            "Swin Transformer"
        )

        _handle_freeze(self.backbone, 'Swin Transformer', freeze_strategy, logger)

        in_features = self.backbone.head.in_features
        self.backbone.head = MLPHead(
            in_features, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation
        )
        self.backbone.head.apply(init_weights)

        self._has_features = hasattr(self.backbone, 'features')

        logger.info(
            f"Swin Transformer | freeze={freeze_strategy} | "
            f"has_features={self._has_features} | "
            f"lr_scale_backbone={self.lr_scale_backbone}"
        )

    def forward(self, x):
        return self.backbone(x)

    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):

        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head

        backbone_params, head_params = [], []
        for name, param in self.backbone.named_parameters():

            if "head" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)

        cnt_backbone = sum(p.numel() for p in backbone_params)
        cnt_head = sum(p.numel() for p in head_params)
        logger.info(
            f"Swin Transformer param groups: backbone={cnt_backbone:,}(lr_scale={lr_scale_backbone}), "
            f"head={cnt_head:,}(lr_scale={lr_scale_head})"
        )

        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head}
        ]

    def get_features(self, x):

        if self._has_features:
            return self.backbone.features(x)
        else:

            raise RuntimeError(
                "Swin Transformer get_features requires torchvision >= 0.13. "
                "Current version does not have 'features' attribute."
            )
