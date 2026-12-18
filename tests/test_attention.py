import pytest
import torch

from models import SelfAttention


@pytest.fixture
def attention_model() -> SelfAttention:
    return SelfAttention(
        embedding_dim=8,
        dropout_prob=0.0,
    )


def test_self_attention_output_shapes(attention_model: SelfAttention) -> None:
    batch_size = 2
    sequence_length = 5
    embedding_dim = 8

    hidden_states = torch.randn(batch_size, sequence_length, embedding_dim)

    context, attention_weights = attention_model(hidden_states)

    assert context.shape == (batch_size, sequence_length, embedding_dim)
    assert attention_weights.shape == (
        batch_size,
        sequence_length,
        sequence_length,
    )


def test_attention_probabilities_sum_to_one(
    attention_model: SelfAttention,
) -> None:
    hidden_states = torch.randn(2, 5, 8)

    _, attention_weights = attention_model(hidden_states)

    row_sums = attention_weights.sum(dim=-1)
    torch.testing.assert_close(
        row_sums,
        torch.ones_like(row_sums),
    )


def test_padding_keys_receive_zero_attention(
    attention_model: SelfAttention,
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

    padded_key_weights = attention_weights[1, :, 2:]

    torch.testing.assert_close(
        padded_key_weights,
        torch.zeros_like(padded_key_weights),
        atol=0.0,
        rtol=0.0,
    )

    torch.testing.assert_close(
        attention_weights[1, :, :2].sum(dim=-1),
        torch.ones(4),
    )


def test_gradients_flow_through_query_key_and_value(
    attention_model: SelfAttention,
) -> None:
    hidden_states = torch.randn(2, 4, 8, requires_grad=True)

    context, _ = attention_model(hidden_states)
    loss = context.square().mean()
    loss.backward()

    assert hidden_states.grad is not None
    assert attention_model.query.weight.grad is not None
    assert attention_model.key.weight.grad is not None
    assert attention_model.value.weight.grad is not None


@pytest.mark.parametrize(
    "hidden_states",
    [
        torch.randn(4, 8),
        torch.randn(2, 4, 8, 1),
    ],
)
def test_rejects_invalid_hidden_state_rank(
    attention_model: SelfAttention,
    hidden_states: torch.Tensor,
) -> None:
    with pytest.raises(
        ValueError,
        match="hidden_states must have shape",
    ):
        attention_model(hidden_states)


def test_rejects_wrong_embedding_dimension() -> None:
    model = SelfAttention(embedding_dim=8)
    hidden_states = torch.randn(2, 4, 16)

    with pytest.raises(ValueError, match="Expected embedding dimension"):
        model(hidden_states)


def test_rejects_invalid_attention_mask_shape(
    attention_model: SelfAttention,
) -> None:
    hidden_states = torch.randn(2, 4, 8)
    wrong_mask = torch.ones(2, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask must have shape"):
        attention_model(hidden_states, attention_mask=wrong_mask)
