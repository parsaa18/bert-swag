from pathlib import Path

from tokenizers import Tokenizer


def load_tokenizer(tokenizer_path: str | Path) -> Tokenizer:
    tokenizer_path = Path(tokenizer_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    return Tokenizer.from_file(str(tokenizer_path))
