import pytest
import torch

from data.dataset import MLMDataset


@pytest.fixture
def examples():
    return [
        {
            "input_ids": [2, 10, 20, 3],
            "token_type_ids": [0, 0, 0, 0],
            "special_tokens_mask": [1, 0, 0, 1],
        },
        {
            "input_ids": [2, 30, 40, 50, 3],
            "token_type_ids": [0, 0, 0, 0, 0],
            "special_tokens_mask": [1, 0, 0, 0, 1],
        },
    ]


def test_dataset_length(examples):
    dataset = MLMDataset(examples)

    assert len(dataset) == 2


def test_getitem_returns_correct_example(examples):
    dataset = MLMDataset(examples)

    item = dataset[0]

    assert torch.equal(
        item["input_ids"],
        torch.tensor([2, 10, 20, 3]),
    )


def test_output_fields(examples):
    dataset = MLMDataset(examples)

    assert set(dataset[0].keys()) == {
        "input_ids",
        "token_type_ids",
        "special_tokens_mask",
    }


def test_output_tensor_dtypes(examples):
    dataset = MLMDataset(examples)

    item = dataset[0]

    assert item["input_ids"].dtype == torch.long
    assert item["token_type_ids"].dtype == torch.long
    assert item["special_tokens_mask"].dtype == torch.bool


def test_variable_sequence_lengths(examples):
    dataset = MLMDataset(examples)

    assert dataset[0]["input_ids"].shape == (4,)
    assert dataset[1]["input_ids"].shape == (5,)


def test_empty_dataset():
    with pytest.raises(ValueError):
        MLMDataset([])


def test_missing_required_field():
    invalid_examples = [
        {
            "input_ids": [2, 10, 3],
            "token_type_ids": [0, 0, 0],
        }
    ]

    with pytest.raises(ValueError):
        MLMDataset(invalid_examples)


def test_mismatched_sequence_lengths():
    invalid_examples = [
        {
            "input_ids": [2, 10, 3],
            "token_type_ids": [0, 0],
            "special_tokens_mask": [1, 0, 1],
        }
    ]

    with pytest.raises(ValueError):
        MLMDataset(invalid_examples)


def test_invalid_input_dimensions():
    invalid_examples = [
        {
            "input_ids": [[2, 10, 3]],
            "token_type_ids": [0, 0, 0],
            "special_tokens_mask": [1, 0, 1],
        }
    ]

    with pytest.raises(ValueError):
        MLMDataset(invalid_examples)


def test_empty_sequence():
    invalid_examples = [
        {
            "input_ids": [],
            "token_type_ids": [],
            "special_tokens_mask": [],
        }
    ]

    with pytest.raises(ValueError):
        MLMDataset(invalid_examples)


def test_example_must_be_mapping():
    with pytest.raises(TypeError):
        MLMDataset([[2, 10, 3]])
