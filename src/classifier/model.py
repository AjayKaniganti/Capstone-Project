"""
src/classifier/model.py
=======================
EfficientNet-B0 species classifier (O2 reference).

Fine-tuning strategy:
  Phase 1 (epochs 0 → freeze_backbone_epochs): train classification head only
  Phase 2 (epochs freeze_backbone_epochs+): fine-tune full network at lower LR

Implements AC-4: frozen tool versions; model is EfficientNet-B0 as specified.
"""

import torch
import torch.nn as nn
from torchvision import models
from loguru import logger


class SpeciesClassifier(nn.Module):
    """
    EfficientNet-B0 fine-tuned for camera-trap species classification.

    Parameters
    ----------
    num_classes : int
        Number of species classes
    pretrained : bool
        Load ImageNet pre-trained weights
    dropout : float
        Dropout rate before final classifier
    """

    def __init__(
        self,
        num_classes: int,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.num_classes = num_classes

        # Load backbone
        weights = None
        if pretrained:
            try:
                weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
                self.backbone = models.efficientnet_b0(weights=weights)
            except Exception as e:
                logger.warning(f"Could not load pre-trained weights ({e}); initializing backbone randomly.")
                self.backbone = models.efficientnet_b0(weights=None)
        else:
            self.backbone = models.efficientnet_b0(weights=None)

        # Replace classifier head
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout, inplace=True),
            nn.Linear(in_features, num_classes),
        )

        logger.info(
            f"SpeciesClassifier: EfficientNet-B0, "
            f"{num_classes} classes, pretrained={pretrained}, dropout={dropout}"
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def freeze_backbone(self) -> None:
        """Phase 1: Freeze all layers except the classification head."""
        for name, param in self.backbone.named_parameters():
            if "classifier" not in name:
                param.requires_grad = False
        logger.info("Backbone FROZEN — training head only (Phase 1)")

    def unfreeze_backbone(self) -> None:
        """Phase 2: Unfreeze all layers for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        logger.info("Backbone UNFROZEN — full fine-tune (Phase 2)")

    def get_num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def load_checkpoint(path: str, num_classes: int) -> "SpeciesClassifier":
        """Load a saved checkpoint."""
        checkpoint = torch.load(path, map_location="cpu")
        model = SpeciesClassifier(num_classes=num_classes, pretrained=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"Checkpoint loaded from {path} (epoch {checkpoint.get('epoch', '?')})")
        return model


class ModelFactory:
    """Factory to create models by architecture name (for extensibility)."""

    REGISTRY = {
        "efficientnet_b0": SpeciesClassifier,
    }

    @classmethod
    def create(cls, architecture: str, num_classes: int, **kwargs) -> nn.Module:
        if architecture not in cls.REGISTRY:
            raise ValueError(
                f"Unknown architecture '{architecture}'. "
                f"Available: {list(cls.REGISTRY)}"
            )
        return cls.REGISTRY[architecture](num_classes=num_classes, **kwargs)
