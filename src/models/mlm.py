import torch
from torch import nn


class MLMHead(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        vocab_size: int,
        layer_norm_eps: float = 1e-12,
    ):
        super().__init__()

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

        if vocab_size <= 0:
            raise ValueError("vocab_size must be positive.")

        self.embedding_dim = embedding_dim

        self.transform = nn.Linear(
            embedding_dim,
            embedding_dim,
        )

        self.activation = nn.GELU()

        self.layer_norm = nn.LayerNorm(
            embedding_dim,
            eps=layer_norm_eps,
        )

        self.decoder = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False,
        )

        self.bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape (batch_size, sequence_length, embedding_dim)."
            )

        if hidden_states.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"got {hidden_states.shape[-1]}."
            )

        hidden_states = self.transform(hidden_states)
        hidden_states = self.activation(hidden_states)
        hidden_states = self.layer_norm(hidden_states)

        logits = self.decoder(hidden_states) + self.bias

        return logits
