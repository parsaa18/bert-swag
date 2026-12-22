import torch
from torch import nn
from models import FeedForward, MultiHeadAttention


class TransformerEncoderBlock(nn.Module):

    def __init__(
        self,
        embedding_dim: int,
        intermediate_dim: int,
        heads_num: int,
        dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
    ):

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

        if intermediate_dim <= 0:
            raise ValueError("intermediate_dim must be positive.")

        if heads_num <= 0:
            raise ValueError("heads_num must be positive.")

        if embedding_dim % heads_num != 0:
            raise ValueError("embedding_dim must be divisible by heads_num.")

        if not 0.0 <= dropout_prob <= 1.0:
            raise ValueError("dropout_prob must be between 0 and 1.")

        if layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be positive.")

        super().__init__()

        self.attention = MultiHeadAttention(embedding_dim, heads_num, dropout_prob)
        self.attention_dropout = nn.Dropout(p=dropout_prob)
        self.attention_layer_norm = nn.LayerNorm(embedding_dim, eps=layer_norm_eps)
        self.feed_forward = FeedForward(embedding_dim, intermediate_dim, dropout_prob)
        self.output_layer_norm = nn.LayerNorm(embedding_dim, eps=layer_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        attention_output, attention_weights = self.attention(
            hidden_states,
            attention_mask,
        )

        attention_output = self.attention_dropout(attention_output)

        hidden_states = self.attention_layer_norm(hidden_states + attention_output)

        feed_forward_output = self.feed_forward(hidden_states)

        hidden_states = self.output_layer_norm(hidden_states + feed_forward_output)

        return hidden_states, attention_weights
