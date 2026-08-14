"""
现代 CNN 模型（ConvNeXt-Tiny, EfficientNetV2-S, MaxViT-T, RegNetY-4GF）

所有模型统一规范：
    - 支持 config 配置
    - 使用统一冻结工具 (apply_freeze_by_modules)
    - 使用统一 MLPHead 分类头
    - 支持分层学习率 (get_param_groups)
    - 支持特征提取 (get_features)
    - 完整的文档注释
    - 统一的日志输出
"""

import logging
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


def get_model_name_for_freeze(model_name: str) -> str:
    """
    获取冻结规则所需的模型名称映射
    
    统一管理 modern_cnns 中模型的冻结名称映射
    """
    name_map = {
        'ConvNeXt-Tiny': 'ConvNeXtTiny',
        'EfficientNetV2-S': 'EfficientNetV2S',
        'MaxViT-T': 'MaxViT',
        'RegNetY-4GF': 'RegNetY',
        'RegNetY-400MF': 'RegNetY',  # 400MF 与 4GF 共用一套冻结规则
    }
    return name_map.get(model_name, model_name)


# ============================================================
# ConvNeXt-Tiny
# ============================================================
class ConvNeXtTinyClassifier(BaseClassifier):
    """
    ConvNeXt-Tiny 分类器
    
    默认输入尺寸：224×224
    输出通道：768
    特征图尺寸：7×7
    参数量：~28.6M
    
    get_features() 返回:
        torch.Tensor: shape (B, 768, 7, 7) 4D 特征图
    
    冻结策略：
        - frozen: 冻结 backbone 除 classifier 外的所有层
        - partial: 解冻最后 2 个 stage
        - full: 全量训练
    """
    
    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}
        
        # ===== 配置参数 =====
        freeze_strategy = config.get("freeze_strategy", "frozen")
        hidden_dims = config.get("hidden_dims", [512, 256])
        dropout_rates = config.get("dropout_rates", [0.2, 0.1])
        activation = config.get("activation", "gelu")
        self.lr_scale_backbone = config.get("lr_scale_backbone", 0.1)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)
        
        # ===== 安全加载预训练权重 =====
        self.backbone = safe_load_weights(
            models.convnext_tiny,
            models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1,
            "ConvNeXt-Tiny"
        )
        
        # ===== 统一冻结逻辑 =====
        model_key = get_model_name_for_freeze('ConvNeXt-Tiny')
        if freeze_strategy in ['frozen', 'partial']:
            freeze_patterns, unfreeze_patterns = get_freeze_patterns(model_key, freeze_strategy)
            frozen_count, trainable_count = apply_freeze_by_modules(
                self.backbone, freeze_patterns, unfreeze_patterns
            )
            logger.info(
                f"📸 ConvNeXt-Tiny | freeze={freeze_strategy} | "
                f"frozen={frozen_count} | trainable={trainable_count}"
            )
        elif freeze_strategy == 'full':
            logger.info(f"📸 ConvNeXt-Tiny | freeze=full")
        else:
            logger.warning(f"Unknown freeze_strategy '{freeze_strategy}', using full")
        
        # ===== 替换分类头 =====
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = MLPHead(
            in_features, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation
        )
        # 权重初始化
        self.backbone.classifier[2].apply(init_weights)
    
    def forward(self, x):
        return self.backbone(x)
    
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):
        """
        获取分层学习率参数组
        注意：不过滤 requires_grad=False 的参数，确保优化器始终持有所有参数
        """
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head
        
        backbone_params, head_params = [], []
        for name, param in self.backbone.named_parameters():
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        
        # 统计日志
        cnt_backbone = sum(p.numel() for p in backbone_params)
        cnt_head = sum(p.numel() for p in head_params)
        logger.info(
            f"📊 ConvNeXt-Tiny param groups: backbone={cnt_backbone:,}(lr_scale={lr_scale_backbone}), "
            f"head={cnt_head:,}(lr_scale={lr_scale_head})"
        )
        
        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head}
        ]
    
    def get_features(self, x):
        """返回骨干 4D 特征图 (B, 768, 7, 7)"""
        return self.backbone.features(x)


# ============================================================
# EfficientNetV2-S
# ============================================================
class EfficientNetV2SClassifier(BaseClassifier):
    """
    EfficientNetV2-S 分类器
    
    默认输入尺寸：224×224
    输出通道：1280
    参数量：~21.5M
    
    get_features() 返回:
        torch.Tensor: shape (B, 1280, 7, 7) 4D 特征图
    
    冻结策略：
        - frozen: 冻结 backbone 前 80% 层
        - partial: 解冻后 50% 层
        - full: 全量训练
    """
    
    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}
        
        # ===== 配置参数 =====
        freeze_strategy = config.get("freeze_strategy", "frozen")
        hidden_dims = config.get("hidden_dims", [512, 256])
        dropout_rates = config.get("dropout_rates", [0.2, 0.1])
        activation = config.get("activation", "gelu")
        self.lr_scale_backbone = config.get("lr_scale_backbone", 0.1)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)
        
        # ===== 安全加载预训练权重 =====
        self.backbone = safe_load_weights(
            models.efficientnet_v2_s,
            models.EfficientNet_V2_S_Weights.IMAGENET1K_V1,
            "EfficientNetV2-S"
        )
        
        # ===== 统一冻结逻辑 =====
        model_key = get_model_name_for_freeze('EfficientNetV2-S')
        if freeze_strategy in ['frozen', 'partial']:
            freeze_patterns, unfreeze_patterns = get_freeze_patterns(model_key, freeze_strategy)
            frozen_count, trainable_count = apply_freeze_by_modules(
                self.backbone, freeze_patterns, unfreeze_patterns
            )
            logger.info(
                f"📸 EfficientNetV2-S | freeze={freeze_strategy} | "
                f"frozen={frozen_count} | trainable={trainable_count}"
            )
        elif freeze_strategy == 'full':
            logger.info(f"📸 EfficientNetV2-S | freeze=full")
        else:
            logger.warning(f"Unknown freeze_strategy '{freeze_strategy}', using full")
        
        # ===== 替换分类头 =====
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier[1] = MLPHead(
            in_features, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation
        )
        # 权重初始化
        self.backbone.classifier[1].apply(init_weights)
    
    def forward(self, x):
        return self.backbone(x)
    
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head
        
        backbone_params, head_params = [], []
        for name, param in self.backbone.named_parameters():
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        
        cnt_backbone = sum(p.numel() for p in backbone_params)
        cnt_head = sum(p.numel() for p in head_params)
        logger.info(
            f"📊 EfficientNetV2-S param groups: backbone={cnt_backbone:,}(lr_scale={lr_scale_backbone}), "
            f"head={cnt_head:,}(lr_scale={lr_scale_head})"
        )
        
        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head}
        ]
    
    def get_features(self, x):
        """返回骨干 4D 特征图 (B, 1280, 7, 7)"""
        return self.backbone.features(x)


# ============================================================
# MaxViT-T
# ============================================================
class MaxViTClassifier(BaseClassifier):
    """
    MaxViT-T 分类器
    
    默认输入尺寸：224×224
    输出通道：512
    参数量：~31.2M
    
    get_features() 返回:
        torch.Tensor: shape (B, 512, 7, 7) 4D 特征图
    
    冻结策略：
        - frozen: 冻结 backbone 除 classifier 外的所有层
        - full: 全量训练
    """
    
    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}
        
        # ===== 配置参数 =====
        freeze_strategy = config.get("freeze_strategy", "frozen")
        hidden_dims = config.get("hidden_dims", [512, 256])
        dropout_rates = config.get("dropout_rates", [0.2, 0.1])
        activation = config.get("activation", "gelu")
        self.lr_scale_backbone = config.get("lr_scale_backbone", 0.1)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)
        
        # ===== 安全加载预训练权重 =====
        self.backbone = safe_load_weights(
            models.maxvit_t,
            models.MaxVit_T_Weights.IMAGENET1K_V1,
            "MaxViT-T"
        )
        
        # ===== 统一冻结逻辑 =====
        model_key = get_model_name_for_freeze('MaxViT-T')
        if freeze_strategy in ['frozen', 'partial']:
            freeze_patterns, unfreeze_patterns = get_freeze_patterns(model_key, freeze_strategy)
            frozen_count, trainable_count = apply_freeze_by_modules(
                self.backbone, freeze_patterns, unfreeze_patterns
            )
            logger.info(
                f"📸 MaxViT-T | freeze={freeze_strategy} | "
                f"frozen={frozen_count} | trainable={trainable_count}"
            )
        elif freeze_strategy == 'full':
            logger.info(f"📸 MaxViT-T | freeze=full")
        else:
            logger.warning(f"Unknown freeze_strategy '{freeze_strategy}', using full")
        
        # ===== 替换分类头 =====
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = MLPHead(
            in_features, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation
        )
        # 权重初始化
        self.backbone.classifier.apply(init_weights)
    
    def forward(self, x):
        return self.backbone(x)
    
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head
        
        backbone_params, head_params = [], []
        for name, param in self.backbone.named_parameters():
            if "classifier" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        
        cnt_backbone = sum(p.numel() for p in backbone_params)
        cnt_head = sum(p.numel() for p in head_params)
        logger.info(
            f"📊 MaxViT-T param groups: backbone={cnt_backbone:,}(lr_scale={lr_scale_backbone}), "
            f"head={cnt_head:,}(lr_scale={lr_scale_head})"
        )
        
        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head}
        ]
    
    def get_features(self, x):
        """
        返回骨干 4D 特征图 (B, 512, 7, 7)
        
        torchvision maxvit_t 原生支持 .features 属性
        """
        return self.backbone.features(x)


# ============================================================
# RegNetY-4GF
# ============================================================
class RegNetY4GFClassifier(BaseClassifier):
    """
    RegNetY-4GF 分类器
    
    默认输入尺寸：224×224
    输出通道：1008（4GF）/ 368（400MF）
    参数量：~20.6M（4GF）/ ~4.3M（400MF）
    
    get_features() 返回:
        torch.Tensor: (B, 1008, 7, 7) 或 (B, 368, 7, 7) 4D 特征图
    
    注意：如果 RegNetY-4GF 不可用，会自动降级到 RegNetY-400MF
    降级时会打印警告日志
    
    冻结策略：
        - frozen: 冻结 backbone 除 fc 外的所有层
        - partial: 解冻后 2 个 stage
        - full: 全量训练
    """
    
    def __init__(self, num_classes: int, config: dict = None):
        super().__init__(num_classes)
        config = config or {}
        
        # ===== 配置参数 =====
        freeze_strategy = config.get("freeze_strategy", "frozen")
        hidden_dims = config.get("hidden_dims", [512, 256])
        dropout_rates = config.get("dropout_rates", [0.2, 0.1])
        activation = config.get("activation", "gelu")
        self.lr_scale_backbone = config.get("lr_scale_backbone", 0.1)
        self.lr_scale_head = config.get("lr_scale_head", 1.0)
        
        # ===== 安全加载预训练权重（带降级日志） =====
        try:
            self.backbone = safe_load_weights(
                models.regnet_y_4gf,
                models.RegNet_Y_4GF_Weights.IMAGENET1K_V1,
                "RegNetY-4GF"
            )
            self._actual_model_name = "RegNetY-4GF"
        except AttributeError:
            logger.warning(
                "⚠️ RegNetY-4GF not available (torchvision version may be too old). "
                "Falling back to RegNetY-400MF."
            )
            self.backbone = safe_load_weights(
                models.regnet_y_400mf,
                models.RegNet_Y_400MF_Weights.IMAGENET1K_V1,
                "RegNetY-400MF"
            )
            self._actual_model_name = "RegNetY-400MF"
        
        # ===== 统一冻结逻辑（根据实际模型名动态获取冻结 key） =====
        model_key = get_model_name_for_freeze(self._actual_model_name)
        if freeze_strategy in ['frozen', 'partial']:
            freeze_patterns, unfreeze_patterns = get_freeze_patterns(model_key, freeze_strategy)
            frozen_count, trainable_count = apply_freeze_by_modules(
                self.backbone, freeze_patterns, unfreeze_patterns
            )
            logger.info(
                f"📸 {self._actual_model_name} | freeze={freeze_strategy} | "
                f"frozen={frozen_count} | trainable={trainable_count}"
            )
        elif freeze_strategy == 'full':
            logger.info(f"📸 {self._actual_model_name} | freeze=full")
        else:
            logger.warning(f"Unknown freeze_strategy '{freeze_strategy}', using full")
        
        # ===== 替换分类头 =====
        in_features = self.backbone.fc.in_features
        self.backbone.fc = MLPHead(
            in_features, num_classes,
            hidden_dims=hidden_dims,
            dropout_rates=dropout_rates,
            activation=activation
        )
        # 权重初始化
        self.backbone.fc.apply(init_weights)
    
    def forward(self, x):
        return self.backbone(x)
    
    def get_param_groups(self, lr_scale_backbone=None, lr_scale_head=None):
        if lr_scale_backbone is None:
            lr_scale_backbone = self.lr_scale_backbone
        if lr_scale_head is None:
            lr_scale_head = self.lr_scale_head
        
        backbone_params, head_params = [], []
        for name, param in self.backbone.named_parameters():
            if "fc" in name:
                head_params.append(param)
            else:
                backbone_params.append(param)
        
        cnt_backbone = sum(p.numel() for p in backbone_params)
        cnt_head = sum(p.numel() for p in head_params)
        logger.info(
            f"📊 {self._actual_model_name} param groups: backbone={cnt_backbone:,}(lr_scale={lr_scale_backbone}), "
            f"head={cnt_head:,}(lr_scale={lr_scale_head})"
        )
        
        return [
            {"params": backbone_params, "lr_scale": lr_scale_backbone},
            {"params": head_params, "lr_scale": lr_scale_head}
        ]
    
    def get_features(self, x):
        """
        返回骨干 4D 特征图
        
        RegNet 的 trunk 输出特征图
        """
        # RegNet 结构: stem -> trunk (包含多个 stages)
        feat = self.backbone.stem(x)
        feat = self.backbone.trunk(feat)
        return feat