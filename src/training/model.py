import logging
import torch
import torch.nn as nn
from torchvision import models

logger = logging.getLogger(__name__)


def build_efficientnet_b0(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """
    Builds an EfficientNet-B0 model with a custom 2-class classifier head.
    Explicitly logs whether pretrained ImageNet weights are loaded or uninitialized.
    """
    weights = None
    if pretrained:
        try:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            model = models.efficientnet_b0(weights=weights)
            logger.info("Successfully loaded torchvision EfficientNet-B0 pretrained ImageNet weights.")
        except Exception as e:
            logger.warning(
                "Failed to download/load pretrained ImageNet weights (%s). "
                "Falling back to randomly initialized weights. (Transfer learning inactive)",
                e
            )
            model = models.efficientnet_b0(weights=None)
    else:
        logger.info("Building EfficientNet-B0 with randomly initialized weights (pretrained=False).")
        model = models.efficientnet_b0(weights=None)

    # Replace classifier head: EfficientNet classifier is Sequential(Dropout, Linear(1280, 1000))
    in_features = model.classifier[1].in_features
    dropout_p = model.classifier[0].p
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_p, inplace=True),
        nn.Linear(in_features, num_classes)
    )

    return model

