import pytest
import torch

from data.mlm_masking import mask_tokens


def test_output_shapes_and_dtypes():
    input_ids = torch.tensor([[10, 20, 30, 40]])
    special_tokens_mask = torch.tensor([[False, False, False, False]])

    masked_input_ids, labels = mask_tokens(
        input_ids=input_ids,
        special_tokens_mask=special_tokens_mask,
        vocab_size=50,
        mask_token_id=4,
    )

    assert masked_input_ids.shape == input_ids.shape
    assert labels.shape == input_ids.shape
    assert masked_input_ids.dtype == input_ids.dtype
    assert labels.dtype == input_ids.dtype


def test_input_ids_are_not_modified():
    input_ids = torch.tensor([[10, 20, 30, 40]])
    original_input_ids = input_ids.clone()
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    mask_tokens(input_ids, special_tokens_mask, 50, 4)

    assert torch.equal(input_ids, original_input_ids)


def test_special_tokens_are_not_masked(monkeypatch):
    input_ids = torch.tensor([[10, 20, 30, 40]])
    special_tokens_mask = torch.tensor([[False, True, False, True]])

    # Force every eligible position to be selected.
    monkeypatch.setattr(
        torch,
        "bernoulli",
        lambda probabilities: (probabilities > 0).to(probabilities.dtype),
    )

    masked_input_ids, labels = mask_tokens(
        input_ids, special_tokens_mask, 50, 4, mlm_prob=1
    )
    assert labels[0, 0] == 10
    assert labels[0, 1] == -100
    assert labels[0, 2] == 30
    assert labels[0, 3] == -100


def test_unselected_tokens_have_ignore_index(monkeypatch):
    input_ids = torch.tensor([[10, 20, 30, 40]])
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    # Select no positions.
    monkeypatch.setattr(
        torch,
        "bernoulli",
        lambda probabilities: torch.zeros_like(probabilities),
    )

    masked_input_ids, labels = mask_tokens(input_ids, special_tokens_mask, 50, 4)

    assert torch.all(labels == -100)
    assert torch.equal(masked_input_ids, input_ids)


def test_replacement_strategies(monkeypatch):
    input_ids = torch.tensor([[1, 2, 3, 4]])
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    # Three Bernoulli calls:
    # 1. Select all positions for MLM.
    # 2. Replace only position 0 with [MASK].
    # 3. Select position 1 for random replacement.
    bernoulli_results = [
        torch.tensor([[True, True, True, True]]),
        torch.tensor([[True, False, False, False]]),
        torch.tensor([[False, True, False, False]]),
    ]

    def fake_bernoulli(probabilities):
        return bernoulli_results.pop(0).to(probabilities.device)

    monkeypatch.setattr(torch, "bernoulli", fake_bernoulli)

    # Force predictable random token IDs.
    monkeypatch.setattr(
        torch,
        "randint",
        lambda low, high, size, dtype, device: torch.tensor(
            [[9, 8, 7, 6]], dtype=dtype, device=device
        ),
    )

    masked_input_ids, labels = mask_tokens(
        input_ids=input_ids,
        special_tokens_mask=special_tokens_mask,
        vocab_size=10,
        mask_token_id=5,
        mlm_prob=1.0,
    )

    # Position 0: [MASK]
    # Position 1: random token (8)
    # Position 2 and 3: unchanged
    expected_input_ids = torch.tensor([[5, 8, 3, 4]])

    # Labels always preserve the original selected token IDs.
    expected_labels = torch.tensor([[1, 2, 3, 4]])

    assert torch.equal(masked_input_ids, expected_input_ids)
    assert torch.equal(labels, expected_labels)


@pytest.mark.parametrize(
    "input_ids",
    [
        torch.tensor([1, 2, 3]),  # 1D
        torch.tensor([[[1, 2, 3]]]),  # 3D
    ],
)
def test_invalid_input_dimensions(input_ids):
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    with pytest.raises(ValueError):
        mask_tokens(input_ids, special_tokens_mask, 10, 4)


def test_invalid_special_tokens_mask_shape():
    input_ids = torch.tensor([[1, 2, 3]])
    special_tokens_mask = torch.tensor([[False, False]])

    with pytest.raises(ValueError):
        mask_tokens(input_ids, special_tokens_mask, 10, 4)


@pytest.mark.parametrize("vocab_size", [0, -1])
def test_invalid_vocab_size(vocab_size):
    input_ids = torch.tensor([[1, 2, 3]])
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    with pytest.raises(ValueError):
        mask_tokens(input_ids, special_tokens_mask, vocab_size, 0)


@pytest.mark.parametrize("mask_token_id", [-1, 10])
def test_invalid_mask_token_id(mask_token_id):
    input_ids = torch.tensor([[1, 2, 3]])
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    with pytest.raises(ValueError):
        mask_tokens(input_ids, special_tokens_mask, 10, mask_token_id)


@pytest.mark.parametrize("mlm_prob", [-0.1, 1.1])
def test_invalid_mlm_probability(mlm_prob):
    input_ids = torch.tensor([[1, 2, 3]])
    special_tokens_mask = torch.zeros_like(input_ids, dtype=torch.bool)

    with pytest.raises(ValueError):
        mask_tokens(input_ids, special_tokens_mask, 10, 4, mlm_prob)
