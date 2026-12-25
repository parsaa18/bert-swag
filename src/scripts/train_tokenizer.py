from pathlib import Path

from data.loading import load_wikitext
from tokenizer.trainer import train_tokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TOKENIZER_OUTPUT_DIR = PROJECT_ROOT / "artifacts" / "tokenizer"


def main():
    dataset = load_wikitext()

    train_dataset = dataset["train"]

    texts = (text for text in train_dataset["text"] if text.strip())

    tokenizer_path = train_tokenizer(
        texts=texts,
        output_dir=TOKENIZER_OUTPUT_DIR,
        vocab_size=8000,
        min_frequency=2,
    )

    print(f"Tokenizer saved to: {tokenizer_path}")


if __name__ == "__main__":
    main()
