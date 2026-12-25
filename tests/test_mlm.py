import pytest
import torch

from models import MLMHead


@pytest.fixture
def mlm_head():
    return MLMHead(
        embedding_dim=256,
        vocab_size=30000,
    )


def test_output_shape(mlm_head):
    hidden_states = torch.randn(3, 77, 256)

    logits = mlm_head(hidden_states)

    assert logits.shape == (3, 77, 30000)


def test_variable_sequence_length(mlm_head):
    hidden_states = torch.randn(2, 32, 256)

    logits = mlm_head(hidden_states)

    assert logits.shape == (2, 32, 30000)


def test_gradient_flow(mlm_head):
    hidden_states = torch.randn(2, 10, 256, requires_grad=True)

    logits = mlm_head(hidden_states)
    loss = logits.mean()
    loss.backward()

    assert hidden_states.grad is not None

    for parameter in mlm_head.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()


def test_invalid_input_dimensions(mlm_head):
    hidden_states = torch.randn(2, 256)

    with pytest.raises(ValueError):
        mlm_head(hidden_states)


def test_incorrect_embedding_dimension(mlm_head):
    hidden_states = torch.randn(2, 10, 128)

    with pytest.raises(ValueError):
        mlm_head(hidden_states)


@pytest.mark.parametrize(
    "embedding_dim, vocab_size",
    [
        (0, 1000),
        (-1, 1000),
        (256, 0),
        (256, -1),
    ],
)
def test_invalid_initialization(embedding_dim, vocab_size):
    with pytest.raises(ValueError):
        MLMHead(
            embedding_dim=embedding_dim,
            vocab_size=vocab_size,
        )
