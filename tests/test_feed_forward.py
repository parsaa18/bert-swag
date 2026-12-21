import pytest
import torch

from models import FeedForward


@pytest.fixture
def feed_forward_model() -> FeedForward:
    return FeedForward(
        embedding_dim=8,
        intermediate_dim=32,
        dropout_prob=0.0,
    )


def test_feed_forward_output_shape(
    feed_forward_model: FeedForward,
) -> None:
    hidden_states = torch.randn(2, 5, 8)
    output = feed_forward_model(hidden_states)
    assert output.shape == (2, 5, 8)


@pytest.mark.parametrize(
    ("batch_size", "sequence_length"),
    [(1, 1), (2, 7), (4, 3)],
)
def test_feed_forward_supports_different_batch_and_sequence_sizes(
    feed_forward_model: FeedForward,
    batch_size: int,
    sequence_length: int,
) -> None:
    hidden_states = torch.randn(batch_size, sequence_length, 8)
    output = feed_forward_model(hidden_states)
    assert output.shape == (batch_size, sequence_length, 8)


def test_gradients_flow_through_both_linear_layers(
    feed_forward_model: FeedForward,
) -> None:
    hidden_states = torch.randn(2, 4, 8, requires_grad=True)
    output = feed_forward_model(hidden_states)
    output.square().mean().backward()

    assert hidden_states.grad is not None
    for layer_name in ("linear1", "linear2"):
        layer = getattr(feed_forward_model, layer_name)
        assert layer.weight.grad is not None
        assert torch.isfinite(layer.weight.grad).all()


def test_dropout_is_disabled_in_evaluation_mode() -> None:
    model = FeedForward(embedding_dim=8, intermediate_dim=32, dropout_prob=0.5)
    hidden_states = torch.randn(2, 4, 8)
    model.eval()

    first_output = model(hidden_states)
    second_output = model(hidden_states)
    torch.testing.assert_close(first_output, second_output)


def test_dropout_is_active_in_training_mode() -> None:
    torch.manual_seed(42)
    model = FeedForward(embedding_dim=8, intermediate_dim=32, dropout_prob=0.5)
    hidden_states = torch.ones(2, 4, 8)
    model.train()

    first_output = model(hidden_states)
    second_output = model(hidden_states)
    assert not torch.equal(first_output, second_output)
