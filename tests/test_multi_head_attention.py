import pytest
import torch

from models import MultiHeadAttention


@pytest.fixture
def attention_model() -> MultiHeadAttention:
    return MultiHeadAttention(
        embedding_dim=8,
        heads_num=2,
        dropout_prob=0.0,
    )


def test_multi_head_attention_output_shapes(
    attention_model: MultiHeadAttention,
) -> None:
    batch_size = 2
    sequence_length = 5
    embedding_dim = 8
    head_nums = 2

    hidden_states = torch.randn(batch_size, sequence_length, embedding_dim)

    output, attention_weights = attention_model(hidden_states)

    assert output.shape == (batch_size, sequence_length, embedding_dim)
    assert attention_weights.shape == (
        batch_size,
        head_nums,
        sequence_length,
        sequence_length,
    )


def test_attention_probabilities_sum_to_one(
    attention_model: MultiHeadAttention,
) -> None:
    hidden_states = torch.randn(2, 5, 8)

    _, attention_weights = attention_model(hidden_states)

    row_sums = attention_weights.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums))


def test_padding_keys_receive_zero_attention(
    attention_model: MultiHeadAttention,
) -> None:
    hidden_states = torch.randn(2, 4, 8)
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ]
    )

    _, attention_weights = attention_model(
        hidden_states,
        attention_mask=attention_mask,
    )

    # Batch item 1 has padding keys at positions 2 and 3.
    padded_key_weights = attention_weights[1, :, :, 2:]
    torch.testing.assert_close(
        padded_key_weights,
        torch.zeros_like(padded_key_weights),
        atol=0.0,
        rtol=0.0,
    )

    # The remaining real keys still form a probability distribution.
    real_key_weights = attention_weights[1, :, :, :2]
    torch.testing.assert_close(
        real_key_weights.sum(dim=-1),
        torch.ones_like(real_key_weights.sum(dim=-1)),
    )


def test_gradients_flow_through_all_projection_layers(
    attention_model: MultiHeadAttention,
) -> None:
    hidden_states = torch.randn(2, 4, 8, requires_grad=True)

    context, _ = attention_model(hidden_states)
    loss = context.square().mean()
    loss.backward()

    assert hidden_states.grad is not None
    for name in ("query", "key", "value", "output_projection"):
        layer = getattr(attention_model, name)
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()


@pytest.mark.parametrize(
    "hidden_states",
    [
        torch.randn(4, 8),
        torch.randn(2, 4, 8, 1),
    ],
)
def test_rejects_invalid_hidden_state_rank(
    attention_model: MultiHeadAttention,
    hidden_states: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="hidden_states must have shape"):
        attention_model(hidden_states)


def test_rejects_wrong_embedding_dimension() -> None:
    model = MultiHeadAttention(embedding_dim=8, heads_num=2)
    hidden_states = torch.randn(2, 4, 16)

    with pytest.raises(ValueError, match="Expected embedding dimension"):
        model(hidden_states)


def test_rejects_invalid_attention_mask_shape(
    attention_model: MultiHeadAttention,
) -> None:
    hidden_states = torch.randn(2, 4, 8)
    wrong_mask = torch.ones(2, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask must have shape "):
        attention_model(hidden_states, attention_mask=wrong_mask)


@pytest.mark.parametrize(
    ("embedding_dim", "head_nums"),
    [
        (0, 2),
        (8, 0),
        (-8, 2),
        (8, -2),
        (7, 2),
    ],
)
def test_rejects_invalid_attention_dimensions(
    embedding_dim: int,
    head_nums: int,
) -> None:
    with pytest.raises(ValueError):
        MultiHeadAttention(
            embedding_dim=embedding_dim,
            heads_num=head_nums,
        )
