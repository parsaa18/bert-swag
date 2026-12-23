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
        )  # instead of using one hot encoding matrix of each token with linear layer we use embedding layer which gives us a weight table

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


class TokenTypeEmbeddings(nn.Module):
    def __init__(
        self,
        type_vocab_size: int,
        embedding_dim: int,
    ):
        super().__init__()

        if type_vocab_size <= 0:
            raise ValueError("type_vocab_size must be positive.")

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

        self.embedding = nn.Embedding(
            num_embeddings=type_vocab_size,
            embedding_dim=embedding_dim,
        )

    def forward(
        self,
        token_type_ids: torch.Tensor,
    ) -> torch.Tensor:

        if token_type_ids.ndim != 2:
            raise ValueError(
                "token_type_ids must have shape " "(batch_size, sequence_length)."
            )

        if token_type_ids.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError("token_type_ids must contain integer IDs.")

        if token_type_ids.numel() > 0:
            if (
                token_type_ids.min() < 0
                or token_type_ids.max() >= self.embedding.num_embeddings
            ):
                raise ValueError("token_type_ids contain invalid IDs.")

        return self.embedding(token_type_ids)


class BertEmbedding(nn.Module):
    def __init__(
        self,
        vocab_size,
        embedding_dim,
        pad_token_id,
        max_position_embeddings,
        type_vocab_size: int = 2,
        dropout_prob: float = 0.2,
        layer_norm_eps: float = 1e-12,
    ):
        super().__init__()

        self.word_embedding = WordEmbeddings(vocab_size, embedding_dim, pad_token_id)

        self.position_embedding = PositionEmbeddings(
            max_position_embeddings, embedding_dim
        )
        self.token_type_embedding = TokenTypeEmbeddings(
            type_vocab_size,
            embedding_dim,
        )
        self.layer_norm = nn.LayerNorm(
            normalized_shape=embedding_dim, eps=layer_norm_eps
        )

        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
    ):

        if input_ids.ndim != 2:
            raise ValueError(
                f"input_ids must be a 2D tensor (batch_size, sequence_length), "
                f"but received shape {tuple(input_ids.shape)}"
            )
        if token_type_ids is None:
            token_type_ids = torch.zeros_like(input_ids)

        if token_type_ids.shape != input_ids.shape:
            raise ValueError("token_type_ids must have the same shape as input_ids.")

        word_embedding = self.word_embedding(input_ids)
        position_embedding = self.position_embedding(input_ids)
        token_type_embedding = self.token_type_embedding(token_type_ids)

        embeddings = word_embedding + position_embedding + token_type_embedding
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings
