
import torch
import torch.nn as nn

from src.models.image_encoder import ResNet50Encoder
from src.models.text_encoder import DistilBERTEncoder
from src.models.fusion_model import ConcatenationFusion
from src.models.prediction_head import AnswerGenerationHead


class PaperLensBaseline(nn.Module):

    def __init__(self, vocab_size=30522, pretrained=True):
        super().__init__()

        self.image_encoder = ResNet50Encoder(
            pretrained=pretrained,
            freeze_backbone=True
        )

        self.text_encoder = DistilBERTEncoder(
            freeze_backbone=True
        )

        self.fusion = ConcatenationFusion(
            image_dim=2048,
            text_dim=768
        )

        self.prediction_head = AnswerGenerationHead(
            vocab_size=vocab_size,
            feature_dim=1024
        )

    def forward(self, images, questions, answer_input_ids):

        image_features = self.image_encoder(images)

        text_features = self.text_encoder(questions)

        fused_features = self.fusion(
            image_features,
            text_features
        )

        logits = self.prediction_head(
            fused_features,
            answer_input_ids
        )

        return logits
