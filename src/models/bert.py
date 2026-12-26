import torch
from torch import nn


from .embedding import BertEmbedding
from .encoder import TransformerEncoder
from .mlm import MLMHead


class BertModel(nn.Module):

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        max_position_embeddings: int,
        type_vocab_size: int,
        hidden_layers_num: int,
        attention_heads_num: int,
        intermediate_dim: int,
        pad_token_id: int = 0,
        transformer_dropout_prob: float = 0.1,
        embedding_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
    ):

        super().__init__()

        self.embedding = BertEmbedding(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            max_position_embeddings=max_position_embeddings,
            layer_norm_eps=layer_norm_eps,
            pad_token_id=pad_token_id,
            type_vocab_size=type_vocab_size,
            dropout_prob=embedding_dropout_prob,
        )

        self.encoder = TransformerEncoder(
            hidden_layers_num=hidden_layers_num,
            dropout_prob=transformer_dropout_prob,
            attention_heads_num=attention_heads_num,
            embedding_dim=embedding_dim,
            intermediate_dim=intermediate_dim,
            layer_norm_eps=layer_norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:

        hidden_states = self.embedding(input_ids, token_type_ids)
        hidden_states, all_attention_weights = self.encoder(
            hidden_states, attention_mask
        )
        return hidden_states, all_attention_weights


class BertForMaskedLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        pad_token_id: int,
        max_position_embeddings: int,
        intermediate_dim: int,
        attention_heads_num: int,
        hidden_layers_num: int,
        type_vocab_size: int = 2,
        transformer_dropout_prob: float = 0.1,
        embedding_dropout_prob: float = 0.1,
        layer_norm_eps: float = 1e-12,
    ):
        super().__init__()

        self.bert = BertModel(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            pad_token_id=pad_token_id,
            max_position_embeddings=max_position_embeddings,
            intermediate_dim=intermediate_dim,
            attention_heads_num=attention_heads_num,
            hidden_layers_num=hidden_layers_num,
            type_vocab_size=type_vocab_size,
            embedding_dropout_prob=embedding_dropout_prob,
            transformer_dropout_prob=transformer_dropout_prob,
            layer_norm_eps=layer_norm_eps,
        )

        self.mlm_head = MLMHead(
            embedding_dim=embedding_dim,
            vocab_size=vocab_size,
            layer_norm_eps=layer_norm_eps,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        token_type_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:

        hidden_states, all_attention_weights = self.bert(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )

        logits = self.mlm_head(hidden_states)

        return logits, all_attention_weights
