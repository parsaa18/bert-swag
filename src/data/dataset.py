from collections.abc import Mapping, Sequence

import torch
from torch.utils.data import Dataset


class MLMDataset(Dataset):
    REQUIRED_FIELDS = {
        "input_ids",
        "token_type_ids",
        "special_tokens_mask",
    }

    def __init__(self, examples: Sequence[Mapping]):
        if not examples:
            raise ValueError("examples must not be empty.")

        self.examples = []

        for index, example in enumerate(examples):
            if not isinstance(example, Mapping):
                raise TypeError(f"Example {index} must be a mapping.")

            missing_fields = self.REQUIRED_FIELDS - example.keys()

            if missing_fields:
                raise ValueError(f"Example {index} is missing fields: {missing_fields}")

            input_ids = torch.as_tensor(example["input_ids"], dtype=torch.long)
            token_type_ids = torch.as_tensor(
                example["token_type_ids"], dtype=torch.long
            )
            special_tokens_mask = torch.as_tensor(
                example["special_tokens_mask"], dtype=torch.bool
            )

            if input_ids.ndim != 1:
                raise ValueError(f"Example {index}: input_ids must be 1-dimensional.")

            if input_ids.numel() == 0:
                raise ValueError(f"Example {index}: sequences must not be empty.")

            if not (
                input_ids.shape == token_type_ids.shape == special_tokens_mask.shape
            ):
                raise ValueError(
                    f"Example {index}: all fields must have the same sequence length."
                )

            self.examples.append(
                {
                    "input_ids": input_ids,
                    "token_type_ids": token_type_ids,
                    "special_tokens_mask": special_tokens_mask,
                }
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.examples[index]
