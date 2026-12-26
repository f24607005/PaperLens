
import torch
import torch.nn as nn


class AnswerGenerationHead(nn.Module):

    def __init__(
        self,
        vocab_size=30522,
        embedding_dim=256,
        hidden_dim=512,
        feature_dim=1024,
        dropout=0.3
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embedding_dim,
            padding_idx=0
        )

        self.feature_projection = nn.Linear(
            feature_dim,
            hidden_dim
        )

        self.decoder = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.output_layer = nn.Linear(
            hidden_dim,
            vocab_size
        )

    def forward(self, fused_features, answer_input_ids):

        embedded = self.embedding(answer_input_ids)

        initial_hidden = torch.tanh(
            self.feature_projection(fused_features)
        ).unsqueeze(0)

        decoder_output, _ = self.decoder(
            embedded,
            initial_hidden
        )

        decoder_output = self.dropout(decoder_output)

        logits = self.output_layer(decoder_output)

        return logits
