
import torch
import torch.nn as nn
from torchvision import models


class ResNet50Encoder(nn.Module):

    def __init__(self, pretrained=True, freeze_backbone=True):
        super().__init__()

        weights = (
            models.ResNet50_Weights.DEFAULT
            if pretrained else None
        )

        self.backbone = models.resnet50(weights=weights)

        # Remove the final classification layer
        self.backbone.fc = nn.Identity()

        # Freeze pretrained parameters
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, images):

        features = self.backbone(images)

        return features
