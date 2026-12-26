
import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class DistilBERTEncoder(nn.Module):

    def __init__(self, model_name="distilbert-base-uncased",
                 freeze_backbone=True):

        super().__init__()

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.backbone = AutoModel.from_pretrained(model_name)

        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

    def forward(self, texts):

        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt"
        )

        device = next(self.backbone.parameters()).device

        tokens = {
            key: value.to(device)
            for key, value in tokens.items()
        }

        outputs = self.backbone(**tokens)

        # Use the first token representation
        features = outputs.last_hidden_state[:, 0, :]

        return features
