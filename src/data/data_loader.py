from torch.utils.data import DataLoader

from .dataset import MLMDataset
from .collator import MLMCollator


def create_dataloader(
    dataset: MLMDataset,
    collator: MLMCollator,
    batch_size: int,
    shuffle: bool = False,
) -> DataLoader:

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        collate_fn=collator,
    )
