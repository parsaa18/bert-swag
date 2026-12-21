import torch
from torch import nn


class FeedForward(nn.Module):

    def __init__(
        self, embedding_dim: int, intermediate_dim: int, dropout_prob: float = 0.2
    ):

        super().__init__()

        self.linear1 = nn.Linear(embedding_dim, intermediate_dim)
        self.activation = nn.GELU()
        self.linear2 = nn.Linear(intermediate_dim, embedding_dim)
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:

        hidden_states = self.linear1(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.linear2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        return hidden_states
