import torch
from torch.utils.data import DataLoader

from data.dataset import MLMDataset
from data.collator import MLMCollator
from data.data_loader import create_dataloader


def test_create_dataloader():
    examples = [
        {
            "input_ids": [2, 10, 11, 3],
            "token_type_ids": [0, 0, 0, 0],
            "special_tokens_mask": [1, 0, 0, 1],
        },
        {
            "input_ids": [2, 12, 13, 14, 3],
            "token_type_ids": [0, 0, 0, 0, 0],
            "special_tokens_mask": [1, 0, 0, 0, 1],
        },
    ]

    dataset = MLMDataset(examples)

    collator = MLMCollator(
        pad_token_id=0,
        mask_token_id=4,
        vocab_size=100,
    )

    dataloader = create_dataloader(
        dataset=dataset,
        collator=collator,
        batch_size=2,
    )

    batch = next(iter(dataloader))

    assert isinstance(dataloader, DataLoader)
    assert batch["input_ids"].shape == (2, 5)
    assert batch["attention_mask"].shape == (2, 5)
    assert batch["labels"].shape == (2, 5)
    assert batch["token_type_ids"].shape == (2, 5)
    assert batch["labels"].dtype == torch.long
