from typing import Any

import torch
from torch import nn

from models import TransformerEncoderBlock


class TransformerEncoder(nn.Module):

    def __init__(
        self,
        hidden_layers_num: int,
        embedding_dim: int,
        intermediate_dim,
        attention_heads_num: int,
        dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
    ) -> None:
        super().__init__()

        if hidden_layers_num <= 0:
            raise ValueError("hidden_layers_num must be positive.")

        self.embedding_dim = embedding_dim
        self.hidden_layers_num = hidden_layers_num

        self.layers = nn.ModuleList(
            [
                TransformerEncoderBlock(
                    embedding_dim=embedding_dim,
                    intermediate_dim=intermediate_dim,
                    heads_num=attention_heads_num,
                    dropout_prob=dropout_prob,
                    layer_norm_eps=layer_norm_eps,
                )
                for _ in range(hidden_layers_num)
            ]
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape "
                "(batch_size, sequence_length, embedding_dim)."
            )

        batch_size, sequence_length, embedding_dim = hidden_states.shape

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                f"Expected embedding_dim={self.embedding_dim}, "
                f"but received {embedding_dim}."
            )

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "attention_mask must have shape " "(batch_size, sequence_length)."
                )

        all_attention_weights = []

        for layer in self.layers:
            hidden_states, attention_weights = layer(
                hidden_states,
                attention_mask=attention_mask,
            )

            all_attention_weights.append(attention_weights)

        return hidden_states, all_attention_weights
