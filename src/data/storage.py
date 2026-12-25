from pathlib import Path

from datasets import Dataset, DatasetDict, load_from_disk


def save_processed_dataset(
    sequences: list[dict[str, list[int]]],
    output_path: str | Path,
) -> Path:
    output_path = Path(output_path)

    dataset = Dataset.from_list(sequences)

    dataset.save_to_disk(str(output_path))

    return output_path


def load_processed_dataset(
    dataset_path: str | Path,
) -> Dataset | DatasetDict:
    dataset_path = Path(dataset_path)

    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Processed dataset not found: {dataset_path}")

    return load_from_disk(str(dataset_path))
