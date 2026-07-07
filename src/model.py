"""Model definition: ResNet-18 adapted for 32x32 CIFAR inputs (3x3 stem, no early max-pool)."""

import torch.nn as nn
from torchvision.models import resnet18

from . import config


def build_model():
    model = resnet18(weights=None, num_classes=config.NUM_CLASSES)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model.to(config.DEVICE)
