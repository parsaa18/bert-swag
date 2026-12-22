import pytest
import torch

from models import TransformerEncoderBlock


@pytest.fixture
def transformer_block() -> TransformerEncoderBlock:
    return TransformerEncoderBlock(
        embedding_dim=8,
        intermediate_dim=32,
        heads_num=2,
        dropout_prob=0.0,
    )


def test_transformer_block_output_shapes(
    transformer_block: TransformerEncoderBlock,
) -> None:
    batch_size = 2
    sequence_length = 5
    embedding_dim = 8
    num_attention_heads = 2
    hidden_states = torch.randn(batch_size, sequence_length, embedding_dim)

    output, attention_weights = transformer_block(hidden_states)

    assert output.shape == (batch_size, sequence_length, embedding_dim)
    assert attention_weights.shape == (
        batch_size,
        num_attention_heads,
        sequence_length,
        sequence_length,
    )


@pytest.mark.parametrize(
    ("batch_size", "sequence_length"),
    [(1, 1), (2, 7), (4, 3)],
)
def test_supports_different_batch_and_sequence_sizes(
    transformer_block: TransformerEncoderBlock,
    batch_size: int,
    sequence_length: int,
) -> None:
    hidden_states = torch.randn(batch_size, sequence_length, 8)

    output, attention_weights = transformer_block(hidden_states)

    assert output.shape == (batch_size, sequence_length, 8)
    assert attention_weights.shape == (batch_size, 2, sequence_length, sequence_length)


def test_padding_keys_receive_zero_attention(
    transformer_block: TransformerEncoderBlock,
) -> None:
    hidden_states = torch.randn(2, 4, 8)
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1],
            [1, 1, 0, 0],
        ]
    )

    _, attention_weights = transformer_block(
        hidden_states,
        attention_mask=attention_mask,
    )

    padded_key_weights = attention_weights[1, :, :, 2:]
    torch.testing.assert_close(
        padded_key_weights,
        torch.zeros_like(padded_key_weights),
        atol=0.0,
        rtol=0.0,
    )


def test_attention_probabilities_sum_to_one(
    transformer_block: TransformerEncoderBlock,
) -> None:
    hidden_states = torch.randn(2, 5, 8)

    _, attention_weights = transformer_block(hidden_states)

    row_sums = attention_weights.sum(dim=-1)
    torch.testing.assert_close(row_sums, torch.ones_like(row_sums))


def test_gradients_flow_through_attention_and_feed_forward(
    transformer_block: TransformerEncoderBlock,
) -> None:
    hidden_states = torch.randn(2, 4, 8, requires_grad=True)

    output, _ = transformer_block(hidden_states)
    output.square().mean().backward()

    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()

    for layer_name in ("query", "key", "value", "output_projection"):
        layer = getattr(transformer_block.attention, layer_name)
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()

    for layer_name in ("linear1", "linear2"):
        layer = getattr(transformer_block.feed_forward, layer_name)
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()


@pytest.mark.parametrize(
    "hidden_states",
    [
        torch.randn(2, 8),
        torch.randn(2, 4, 8, 1),
    ],
)
def test_rejects_invalid_hidden_state_rank(
    transformer_block: TransformerEncoderBlock,
    hidden_states: torch.Tensor,
) -> None:
    with pytest.raises(ValueError, match="hidden_states must have shape"):
        transformer_block(hidden_states)


def test_rejects_wrong_embedding_dimension(
    transformer_block: TransformerEncoderBlock,
) -> None:
    hidden_states = torch.randn(2, 4, 16)

    with pytest.raises(ValueError, match="Expected embedding dimension"):
        transformer_block(hidden_states)


def test_rejects_invalid_attention_mask_shape(
    transformer_block: TransformerEncoderBlock,
) -> None:
    hidden_states = torch.randn(2, 4, 8)
    attention_mask = torch.ones(2, 3, dtype=torch.long)

    with pytest.raises(ValueError, match="attention_mask must have shape"):
        transformer_block(hidden_states, attention_mask=attention_mask)


def test_dropout_is_disabled_in_evaluation_mode() -> None:
    model = TransformerEncoderBlock(
        embedding_dim=8,
        intermediate_dim=32,
        heads_num=2,
        dropout_prob=0.5,
    )
    hidden_states = torch.randn(2, 4, 8)
    model.eval()

    first_output, first_weights = model(hidden_states)
    second_output, second_weights = model(hidden_states)

    torch.testing.assert_close(first_output, second_output)
    torch.testing.assert_close(first_weights, second_weights)


def test_dropout_is_active_in_training_mode() -> None:
    torch.manual_seed(42)
    model = TransformerEncoderBlock(
        embedding_dim=8,
        intermediate_dim=32,
        heads_num=2,
        dropout_prob=0.5,
    )
    hidden_states = torch.ones(2, 4, 8)
    model.train()

    first_output, _ = model(hidden_states)
    second_output, _ = model(hidden_states)

    assert not torch.equal(first_output, second_output)
