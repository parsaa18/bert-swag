import pytest
import torch

from models import BertModel


@pytest.fixture
def bert():
    return BertModel(
        vocab_size=1000,
        embedding_dim=32,
        pad_token_id=0,
        max_position_embeddings=128,
        intermediate_dim=64,
        attention_heads_num=4,
        hidden_layers_num=2,
        type_vocab_size=2,
        embedding_dropout_prob=0.0,
        transformer_dropout_prob=0.0,
    )


@pytest.fixture
def input_ids():
    return torch.randint(1, 1000, (2, 10))


@pytest.fixture
def token_type_ids():
    return torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        ]
    )


@pytest.fixture
def attention_mask():
    return torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    )


def test_output_shape(bert, input_ids):
    output, _ = bert(input_ids)

    assert output.shape == (2, 10, 32)


def test_attention_weights_shape(bert, input_ids):
    _, attention_weights = bert(input_ids)

    assert len(attention_weights) == 2

    for weights in attention_weights:
        assert weights.shape == (2, 4, 10, 10)


def test_sentence_pair_input(
    bert,
    input_ids,
    token_type_ids,
):
    output, _ = bert(
        input_ids=input_ids,
        token_type_ids=token_type_ids,
    )

    assert output.shape == (2, 10, 32)


def test_default_token_type_ids(bert, input_ids):
    output, _ = bert(input_ids)

    assert output.shape == (2, 10, 32)


def test_attention_mask(
    bert,
    input_ids,
    attention_mask,
):
    _, attention_weights = bert(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    for weights in attention_weights:
        assert torch.all(weights[0, :, :, 7:] == 0)


def test_invalid_attention_mask_shape(bert, input_ids):
    invalid_mask = torch.ones(2, 5)

    with pytest.raises(ValueError):
        bert(
            input_ids=input_ids,
            attention_mask=invalid_mask,
        )


def test_invalid_token_type_shape(bert, input_ids):
    invalid_token_type_ids = torch.zeros(2, 5, dtype=torch.long)

    with pytest.raises(ValueError):
        bert(
            input_ids=input_ids,
            token_type_ids=invalid_token_type_ids,
        )


def test_gradient_flow(bert, input_ids):
    bert.zero_grad(set_to_none=True)

    output, _ = bert(input_ids)

    loss = output.square().mean()
    loss.backward()

    for name, parameter in bert.named_parameters():
        assert parameter.grad is not None, f"{name} has no gradient"

        assert torch.isfinite(parameter.grad).all(), f"{name} has non-finite gradients"


def test_variable_sequence_length(bert):
    input_ids = torch.randint(1, 1000, (3, 5))

    output, attention_weights = bert(input_ids)

    assert output.shape == (3, 5, 32)
    assert len(attention_weights) == 2
