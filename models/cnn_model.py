import os
from typing import Dict, Optional

import torch
import torch.nn as nn
from torchvision import models


class CNNHybridDetector(nn.Module):
    """Hybrid deepfake detector: CNN image features + handcrafted frequency features."""

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        pretrained: bool = True,
        freq_dim: int = 16,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.freq_dim = freq_dim

        if backbone == "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            in_features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Identity()
            target_layer = self.backbone.features[-1]
        elif backbone == "resnet50":
            weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            self.backbone = models.resnet50(weights=weights)
            in_features = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
            target_layer = self.backbone.layer4[-1]
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.image_projection = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.fusion_head = nn.Sequential(
            nn.Linear(512 + freq_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 1),
        )

        self.target_layer = target_layer

    def forward(self, images: torch.Tensor, freq_features: torch.Tensor) -> torch.Tensor:
        image_features = self.backbone(images)
        image_features = self.image_projection(image_features)
        fused = torch.cat([image_features, freq_features], dim=1)
        logits = self.fusion_head(fused)
        return logits


class ModelManager:
    """Utility for consistent save/load in training, evaluation, and Flask inference."""

    DEFAULT_MODEL_NAME = "deepfake_cnn_hybrid.pt"

    @staticmethod
    def save_checkpoint(
        model: nn.Module,
        save_path: str,
        class_to_idx: Dict[str, int],
        backbone: str,
        freq_dim: int,
        epoch: int,
        val_f1: float,
    ) -> None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "class_to_idx": class_to_idx,
            "idx_to_class": {v: k for k, v in class_to_idx.items()},
            "backbone": backbone,
            "freq_dim": freq_dim,
            "epoch": epoch,
            "val_f1": val_f1,
        }
        torch.save(checkpoint, save_path)

    @staticmethod
    def load_checkpoint(
        model_path: str,
        device: Optional[torch.device] = None,
    ) -> tuple[nn.Module, dict]:
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model checkpoint not found at {model_path}. Train first with train.py."
            )

        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        checkpoint = torch.load(model_path, map_location=device)
        backbone = checkpoint.get("backbone", "efficientnet_b0")
        freq_dim = checkpoint.get("freq_dim", 16)

        model = CNNHybridDetector(backbone=backbone, pretrained=False, freq_dim=freq_dim)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()
        return model, checkpoint
