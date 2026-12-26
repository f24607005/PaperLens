
import torch
import torch.nn as nn


class ConcatenationFusion(nn.Module):

    def __init__(self, image_dim=2048, text_dim=768):
        super().__init__()

        self.fusion_dim = image_dim + text_dim

        self.fusion_layer = nn.Sequential(
            nn.Linear(self.fusion_dim, 1024),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, image_features, text_features):

        combined_features = torch.cat(
            (image_features, text_features),
            dim=1
        )

        fused_features = self.fusion_layer(combined_features)

        return fused_features
