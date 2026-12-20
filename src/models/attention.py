import math

import torch
from torch import nn


class SelfAttention(nn.Module):
    def __init__(self, embedding_dim: int, dropout_prob: float = 0.2):
        super().__init__()
        self.embedding_dim = embedding_dim

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(
        self, hidden_states: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape :"
                "(batch_size, sequence_length, embedding_dim)."
            )
        batch_size, sequence_length, embedding_dim = hidden_states.shape
        # shape is (batch_size, sequence_length, embed_dim)

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"got {embedding_dim}."
            )

        queries = self.query(hidden_states)
        keys = self.key(hidden_states)
        values = self.value(hidden_states)

        # shape of each is (batch_size, sequence_length, embed_dim) * (embed_dim,embed_dim) = (batch_size, sequence_length, embed_dim)

        scores = torch.matmul(
            queries, keys.transpose(-2, -1)
        )  # QK^T  ------ shape will be (batch_size ,sequence_length, sequence_length)
        scores = scores / math.sqrt(self.embedding_dim)  # QK^2 / sqrt(dk)

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "attention_mask must have shape " "(batch_size, sequence_length)."
                )

            mask = (
                attention_mask[:, None, :] == 0
            )  # shape => (batch_size , 1, sequence_length) to make it compatible for masking the scores
            scores = scores.masked_fill(
                mask,
                torch.finfo(scores.dtype).min,
            )

        attention_weights = torch.softmax(scores, dim=-1)
        attention_prob = self.dropout(attention_weights)
        context = torch.matmul(attention_prob, values)

        return context, attention_weights


class MultiHeadAttention(nn.Module):

    def __init__(self, embedding_dim: int, heads_num: int, dropout_prob: float = 0.1):
        super().__init__()

        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive.")

        if heads_num <= 0:
            raise ValueError("heads_num must be positive.")

        if embedding_dim % heads_num != 0:
            raise ValueError("embedding_dim must be divisible by heads_num.")

        self.embedding_dim = embedding_dim
        self.heads_num = heads_num
        self.head_dim = embedding_dim // heads_num

        self.query = nn.Linear(embedding_dim, embedding_dim)
        self.key = nn.Linear(embedding_dim, embedding_dim)
        self.value = nn.Linear(embedding_dim, embedding_dim)

        self.output_projection = nn.Linear(
            embedding_dim,
            embedding_dim,
        )
        self.dropout = nn.Dropout(p=dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        if hidden_states.ndim != 3:
            raise ValueError(
                "hidden_states must have shape :"
                "(batch_size, sequence_length, embedding_dim)."
            )
        batch_size, sequence_length, embedding_dim = hidden_states.shape

        if embedding_dim != self.embedding_dim:
            raise ValueError(
                f"Expected embedding dimension {self.embedding_dim}, "
                f"got {embedding_dim}."
            )

        queries = self.query(hidden_states)
        queries = queries.view(
            batch_size,
            sequence_length,
            self.heads_num,
            self.head_dim,
        )
        queries = queries.transpose(1, 2)
        keys = self.key(hidden_states)
        keys = keys.view(
            batch_size,
            sequence_length,
            self.heads_num,
            self.head_dim,
        )
        keys = keys.transpose(1, 2)
        values = self.value(hidden_states)
        values = values.view(
            batch_size,
            sequence_length,
            self.heads_num,
            self.head_dim,
        )
        values = values.transpose(1, 2)
        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, sequence_length):
                raise ValueError(
                    "attention_mask must have shape " "(batch_size, sequence_length)."
                )

            mask = attention_mask[:, None, None, :] == 0
            scores = scores.masked_fill(
                mask,
                torch.finfo(scores.dtype).min,
            )

        attention_weights = torch.softmax(scores, dim=-1)
        attention_prob = self.dropout(attention_weights)

        context = torch.matmul(attention_prob, values)

        context = context.transpose(1, 2)
        context = context.contiguous().view(
            batch_size,
            sequence_length,
            self.embedding_dim,
        )

        output = self.output_projection(context)

        return output, attention_weights
