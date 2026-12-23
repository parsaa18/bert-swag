import pytest
import torch

from models import TokenTypeEmbeddings


@pytest.fixture
def token_type_embeddings():
    return TokenTypeEmbeddings(
        type_vocab_size=2,
        embedding_dim=32,
    )


@pytest.fixture
def token_type_ids():
    return torch.tensor(
        [
            [0, 0, 0, 1, 1],
            [0, 0, 1, 1, 1],
        ]
    )


def test_output_shape(token_type_embeddings, token_type_ids):
    output = token_type_embeddings(token_type_ids)

    assert output.shape == (2, 5, 32)


def test_same_token_type_has_same_embedding(token_type_embeddings):
    token_type_ids = torch.tensor([[0, 0, 1, 1]])

    output = token_type_embeddings(token_type_ids)

    assert torch.equal(output[0, 0], output[0, 1])
    assert torch.equal(output[0, 2], output[0, 3])


def test_different_token_types_use_different_rows(
    token_type_embeddings,
):
    token_type_ids = torch.tensor([[0, 1]])

    output = token_type_embeddings(token_type_ids)

    assert torch.equal(
        output[0, 0],
        token_type_embeddings.embedding.weight[0],
    )

    assert torch.equal(
        output[0, 1],
        token_type_embeddings.embedding.weight[1],
    )


def test_invalid_input_dimensions(token_type_embeddings):
    token_type_ids = torch.tensor([0, 1, 0])

    with pytest.raises(ValueError):
        token_type_embeddings(token_type_ids)


def test_invalid_token_type_id(token_type_embeddings):
    token_type_ids = torch.tensor([[0, 2]])

    with pytest.raises(ValueError):
        token_type_embeddings(token_type_ids)


def test_negative_token_type_id(token_type_embeddings):
    token_type_ids = torch.tensor([[0, -1]])

    with pytest.raises(ValueError):
        token_type_embeddings(token_type_ids)


def test_invalid_dtype(token_type_embeddings):
    token_type_ids = torch.tensor([[0.0, 1.0]])

    with pytest.raises(ValueError):
        token_type_embeddings(token_type_ids)


def test_gradient_flow(token_type_embeddings, token_type_ids):
    output = token_type_embeddings(token_type_ids)

    loss = output.square().mean()
    loss.backward()

    assert token_type_embeddings.embedding.weight.grad is not None

    assert torch.isfinite(token_type_embeddings.embedding.weight.grad).all()


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        TokenTypeEmbeddings(
            type_vocab_size=0,
            embedding_dim=32,
        )

    with pytest.raises(ValueError):
        TokenTypeEmbeddings(
            type_vocab_size=2,
            embedding_dim=0,
        )
