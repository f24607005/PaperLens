
import torch
import torch.nn as nn
from torchvision import models
from transformers import T5ForConditionalGeneration


class ResNet50SpatialEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        backbone = models.resnet50(weights=weights)

        self.backbone = nn.Sequential(*list(backbone.children())[:-2])

        for p in self.parameters():
            p.requires_grad = False

    def forward(self, images):
        with torch.no_grad():
            features = self.backbone(images)
        return features.flatten(2).transpose(1, 2)


class PaperLensT5Multimodal(nn.Module):
    def __init__(self, spatial_encoder, model_name="t5-small"):
        super().__init__()

        self.spatial_encoder = spatial_encoder
        self.t5 = T5ForConditionalGeneration.from_pretrained(model_name)

        # Freeze pretrained T5 for the initial experiment
        for p in self.t5.parameters():
            p.requires_grad = False

        # Only visual projection is trainable initially
        self.visual_projection = nn.Sequential(
            nn.Linear(2048, 512),
            nn.LayerNorm(512),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

    def forward(self, images, input_ids, attention_mask, labels=None):
        with torch.no_grad():
            visual_features = self.spatial_encoder(images)

        visual_tokens = self.visual_projection(visual_features)
        text_embeddings = self.t5.shared(input_ids)

        combined_embeddings = torch.cat(
            [visual_tokens, text_embeddings], dim=1
        )

        visual_mask = torch.ones(
            images.size(0),
            visual_tokens.size(1),
            dtype=attention_mask.dtype,
            device=attention_mask.device
        )

        combined_mask = torch.cat(
            [visual_mask, attention_mask], dim=1
        )

        return self.t5(
            inputs_embeds=combined_embeddings,
            attention_mask=combined_mask,
            labels=labels
        )
