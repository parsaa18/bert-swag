import pytest
import torch

from models import TransformerEncoder


@pytest.fixture
def encoder():
    return TransformerEncoder(
        embedding_dim=32,
        intermediate_dim=64,
        attention_heads_num=4,
        hidden_layers_num=2,
        dropout_prob=0.0,
    )


@pytest.fixture
def hidden_states():
    return torch.randn(2, 10, 32)


@pytest.fixture
def attention_mask():
    return torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ]
    )


# --------------------------------------------------
# Forward pass
# --------------------------------------------------


def test_output_shape(encoder, hidden_states):
    output, _ = encoder(hidden_states)

    assert output.shape == hidden_states.shape


def test_attention_weights_shape(encoder, hidden_states):
    _, attention_weights = encoder(hidden_states)

    assert len(attention_weights) == 2

    for weights in attention_weights:
        assert weights.shape == (2, 4, 10, 10)


def test_variable_sequence_length(encoder):
    hidden_states = torch.randn(3, 5, 32)

    output, attention_weights = encoder(hidden_states)

    assert output.shape == (3, 5, 32)
    assert len(attention_weights) == 2


# --------------------------------------------------
# Encoder layers
# --------------------------------------------------


def test_number_of_encoder_layers(encoder):
    assert len(encoder.layers) == 2


def test_encoder_layers_have_independent_parameters(encoder):
    first_layer = encoder.layers[0]
    second_layer = encoder.layers[1]

    assert (
        first_layer.attention.query.weight.data_ptr()
        != second_layer.attention.query.weight.data_ptr()
    )


# --------------------------------------------------
# Attention mask
# --------------------------------------------------


def test_attention_mask(encoder, hidden_states, attention_mask):
    _, attention_weights = encoder(
        hidden_states,
        attention_mask=attention_mask,
    )

    for weights in attention_weights:
        # Masked key positions should receive zero attention.
        assert torch.all(weights[0, :, :, 7:] == 0)


def test_invalid_attention_mask_shape(encoder, hidden_states):
    invalid_mask = torch.ones(2, 5)

    with pytest.raises(ValueError):
        encoder(hidden_states, attention_mask=invalid_mask)


# --------------------------------------------------
# Input validation
# --------------------------------------------------


def test_invalid_input_dimensions(encoder):
    invalid_input = torch.randn(2, 10)

    with pytest.raises(ValueError):
        encoder(invalid_input)


def test_invalid_embedding_dimension(encoder):
    invalid_input = torch.randn(2, 10, 64)

    with pytest.raises(ValueError):
        encoder(invalid_input)


def test_invalid_number_of_layers():
    with pytest.raises(ValueError):
        TransformerEncoder(
            embedding_dim=32,
            intermediate_dim=64,
            attention_heads_num=4,
            hidden_layers_num=0,
        )


# --------------------------------------------------
# Gradient flow
# --------------------------------------------------


def test_gradient_flow(encoder, hidden_states):
    encoder.zero_grad(set_to_none=True)

    hidden_states = hidden_states.detach().requires_grad_(True)

    output, _ = encoder(hidden_states)

    # Reconstruction loss used only to test gradient propagation.
    loss = (output - hidden_states.detach()).square().mean()

    loss.backward()

    # Input should receive gradients.
    assert hidden_states.grad is not None
    assert torch.isfinite(hidden_states.grad).all()

    # All encoder parameters should receive gradients.
    for name, parameter in encoder.named_parameters():
        assert parameter.grad is not None, f"{name} has no gradient"
        assert torch.isfinite(parameter.grad).all(), f"{name} has non-finite gradients"
