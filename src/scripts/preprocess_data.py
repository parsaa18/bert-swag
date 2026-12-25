from pathlib import Path

from data.loading import load_wikitext
from data.preprocessing import preprocess_dataset
from data.storage import save_processed_dataset
from tokenizer.tokenizer import load_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_PATH = PROJECT_ROOT / "artifacts" / "tokenizer" / "tokenizer.json"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MAX_SEQUENCE_LENGTH = 128


def main():
    dataset = load_wikitext()
    tokenizer = load_tokenizer(TOKENIZER_PATH)

    for split_name, split_dataset in dataset.items():
        print(f"Preprocessing {split_name} split...")

        sequences = preprocess_dataset(
            examples=split_dataset,
            tokenizer=tokenizer,
            max_length=MAX_SEQUENCE_LENGTH,
        )

        output_path = PROCESSED_DATA_DIR / str(split_name)

        save_processed_dataset(
            sequences=sequences,
            output_path=output_path,
        )

        print(f"Saved {len(sequences)} sequences to {output_path}")


if __name__ == "__main__":
    main()
