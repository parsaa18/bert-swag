import torch
from torch import nn


class WordEmbeddings(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        pad_token_id: int,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_token_id,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(input_ids)


class PositionEmbeddings(nn.Module):
    def __init__(
        self,
        max_position_embeddings: int,
        embedding_dim: int,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=max_position_embeddings,
            embedding_dim=embedding_dim,
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        batch_size, sequence_length = input_ids.shape

        if sequence_length > self.embedding.num_embeddings:
            raise ValueError(
                f"Sequence length ({sequence_length}) exceeds "
                f"maximum supported length "
                f"({self.embedding.num_embeddings})."
            )

        position_ids = torch.arange(
            sequence_length,
            device=input_ids.device,
        )

        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)

        return self.embedding(position_ids)
