from datasets import Dataset

from data.storage import (
    load_processed_dataset,
    save_processed_dataset,
)


def test_save_and_load_processed_dataset(tmp_path):
    sequences = [
        {
            "input_ids": [2, 45, 78, 3],
            "token_type_ids": [0, 0, 0, 0],
            "special_tokens_mask": [1, 0, 0, 1],
        },
        {
            "input_ids": [2, 91, 32, 54, 3],
            "token_type_ids": [0, 0, 0, 0, 0],
            "special_tokens_mask": [1, 0, 0, 0, 1],
        },
    ]

    output_path = tmp_path / "processed_dataset"

    saved_path = save_processed_dataset(sequences, output_path)

    assert saved_path == output_path
    assert output_path.is_dir()

    loaded_dataset = load_processed_dataset(output_path)

    assert isinstance(loaded_dataset, Dataset)
    assert len(loaded_dataset) == 2
    assert loaded_dataset[0]["input_ids"] == [2, 45, 78, 3]
    assert loaded_dataset[1]["input_ids"] == [2, 91, 32, 54, 3]
