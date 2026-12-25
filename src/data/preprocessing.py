from collections.abc import Mapping, Sequence

from tokenizers import Tokenizer


def group_into_articles(
    examples: Sequence[Mapping[str, str]],
) -> list[str]:

    articles = []
    current_article = []

    for i, example in enumerate(examples):
        text = example["text"].strip()

        if not text:
            continue

        is_article_title = (
            text.startswith("= ") and text.endswith(" =") and not text.startswith("= =")
        )

        if is_article_title:
            previous_is_empty = i == 0 or not examples[i - 1]["text"].strip()

            next_is_empty = (
                i == len(examples) - 1 or not examples[i + 1]["text"].strip()
            )

            is_article_boundary = previous_is_empty and next_is_empty
        else:
            is_article_boundary = False

        if is_article_boundary:
            if current_article:
                articles.append("\n".join(current_article))

            current_article = [text]

        elif current_article:
            current_article.append(text)

    if current_article:
        articles.append(" ".join(current_article))

    return articles


def tokenize_articles(
    articles: Sequence[str],
    tokenizer: Tokenizer,
) -> list[list[int]]:

    tokenized_articles = []

    for article in articles:
        encoding = tokenizer.encode(
            article,
            add_special_tokens=False,
        )

        if encoding.ids:
            tokenized_articles.append(encoding.ids)

    return tokenized_articles


def create_sequences(
    tokenized_articles: Sequence[Sequence[int]],
    tokenizer: Tokenizer,
    max_length: int,
) -> list[dict[str, list[int]]]:

    if max_length < 3:
        raise ValueError("max_length must be at least 3.")

    cls_token_id = tokenizer.token_to_id("[CLS]")
    sep_token_id = tokenizer.token_to_id("[SEP]")

    if cls_token_id is None or sep_token_id is None:
        raise ValueError("Tokenizer must contain [CLS] and [SEP].")

    content_length = max_length - 2
    sequences = []

    for article_ids in tokenized_articles:
        for start in range(0, len(article_ids), content_length):
            chunk = article_ids[start : start + content_length]

            input_ids = [
                cls_token_id,
                *chunk,
                sep_token_id,
            ]

            sequences.append(
                {
                    "input_ids": input_ids,
                    "token_type_ids": [0] * len(input_ids),
                    "special_tokens_mask": ([1] + [0] * len(chunk) + [1]),
                }
            )

    return sequences


def preprocess_dataset(
    examples: Sequence[Mapping[str, str]],
    tokenizer: Tokenizer,
    max_length: int = 512,
) -> list[dict[str, list[int]]]:

    articles = group_into_articles(examples)

    tokenized_articles = tokenize_articles(
        articles,
        tokenizer,
    )

    sequences = create_sequences(
        tokenized_articles,
        tokenizer,
        max_length,
    )

    return sequences
