"""The three arms of the comparison.

A  baseline_cnn      Pranav's 2023 internship CNN, ported from Keras, 64 px input
B  resnet18_scratch  ResNet-18 with random weights, 224 px
C  resnet18_imagenet the same network starting from ImageNet weights

B against A shows what a modern network and larger images add. C against B shows what
pretraining adds. Comparing only A with C would mix the two.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from lesionlab.config import CLASSES


@dataclass(frozen=True)
class Arm:
    name: str
    image_size: int
    title: str


ARMS: dict[str, Arm] = {
    "baseline_cnn": Arm("baseline_cnn", 64, "A: 2023 CNN"),
    "resnet18_scratch": Arm("resnet18_scratch", 224, "B: ResNet-18 from scratch"),
    "resnet18_imagenet": Arm("resnet18_imagenet", 224, "C: ResNet-18 pretrained"),
}


class BaselineCNN(nn.Module):
    """Same layers, sizes, dropout and initialisation as the 2023 Keras notebook.

    Two things differ: 7 outputs instead of 2, and logits instead of softmax (the loss applies it).
    """

    def __init__(self, n_classes: int = len(CLASSES)) -> None:
        super().__init__()

        def block(c_in: int, c_out: int, dropout: float) -> list[nn.Module]:
            layers: list[nn.Module] = [nn.Conv2d(c_in, c_out, 3), nn.ReLU(), nn.MaxPool2d(2)]
            return [*layers, nn.Dropout(dropout)] if dropout else layers

        self.features = nn.Sequential(
            nn.BatchNorm2d(3, eps=1e-3, momentum=0.01),  # Keras defaults
            *block(3, 32, 0),
            *block(32, 64, 0.3),
            *block(64, 128, 0.2),
            *block(128, 256, 0),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 2 * 2, 512),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(512, n_classes),
        )
        for m in self.modules():
            if isinstance(m, nn.Conv2d | nn.Linear):
                nn.init.xavier_uniform_(m.weight)  # Keras calls this glorot_uniform
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def build(arm: str, n_classes: int = len(CLASSES), download: bool = True) -> nn.Module:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; choose from {sorted(ARMS)}")
    if arm == "baseline_cnn":
        return BaselineCNN(n_classes)
    pretrained = arm == "resnet18_imagenet" and download
    net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


def last_conv(arm: str, net: nn.Module) -> nn.Module:
    """Layer used for Grad-CAM."""
    if arm == "baseline_cnn":
        return [m for m in net.modules() if isinstance(m, nn.Conv2d)][-1]
    return net.layer4[-1]
