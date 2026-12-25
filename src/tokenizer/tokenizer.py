from pathlib import Path

from tokenizers import Tokenizer


def load_tokenizer(
    tokenizer_path: str | Path,
    max_length: int | None = None,
) -> Tokenizer:
    tokenizer_path = Path(tokenizer_path)

    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")

    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    if max_length is not None:
        tokenizer.enable_truncation(max_length=max_length)

    # tokenizer.enable_padding(
    #     pad_id=tokenizer.token_to_id("[PAD]"),
    #     pad_token="[PAD]",
    # )

    # tokenizer padding is disabled because we added padding sequence inside data collator
    return tokenizer
