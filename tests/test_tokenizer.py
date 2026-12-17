from tokenizer import train_tokenizer, load_tokenizer


def test_tokenizer_training_and_encoding(tmp_path):
    corpus_path = tmp_path / "sample.txt"
    output_dir = tmp_path / "tokenizer"

    corpus_path.write_text(
        "BERT is a language model.\n"
        "Transformers process natural language.\n"
        "We are building BERT from scratch.\n",
        encoding="utf-8",
    )

    tokenizer_path = train_tokenizer(
        corpus_path=corpus_path,
        output_dir=output_dir,
        vocab_size=300,
        min_frequency=1,
    )

    assert tokenizer_path.is_file()

    tokenizer = load_tokenizer(tokenizer_path)

    encoding = tokenizer.encode("BERT is a language model.")
    assert len(encoding.ids) == len(encoding.tokens)

    assert all(mask == 1 for mask in encoding.attention_mask)

    assert all(type_id == 0 for type_id in encoding.type_ids)

    assert encoding.special_tokens_mask[0] == 1
    assert encoding.special_tokens_mask[-1] == 1
    assert all(mask == 0 for mask in encoding.special_tokens_mask[1:-1])

    assert encoding.tokens[0] == "[CLS]"
    assert encoding.tokens[-1] == "[SEP]"

    pair_encoding = tokenizer.encode(
        "The cat is sleeping.",
        "The dog is playing.",
    )
    assert pair_encoding.type_ids[0] == 0

    assert 1 in pair_encoding.type_ids

    separator_positions = [
        i for i, token in enumerate(pair_encoding.tokens) if token == "[SEP]"
    ]

    assert len(separator_positions) == 2
    assert pair_encoding.type_ids[separator_positions[0]] == 0
    assert pair_encoding.type_ids[separator_positions[1]] == 1
    assert pair_encoding.tokens[0] == "[CLS]"
    assert pair_encoding.tokens[-1] == "[SEP]"

    decoded = tokenizer.decode(encoding.ids)

    assert decoded == "BERT is a language model."


def test_tokenizer_padding_and_truncation(tmp_path):
    corpus_path = tmp_path / "sample.txt"
    output_dir = tmp_path / "tokenizer"

    corpus_path.write_text(
        "BERT is a language model.\n"
        "Transformers process natural language.\n"
        "We are building BERT from scratch.\n",
        encoding="utf-8",
    )

    tokenizer_path = train_tokenizer(
        corpus_path=corpus_path,
        output_dir=output_dir,
        vocab_size=300,
        min_frequency=1,
    )
    max_len = 10
    tokenizer = load_tokenizer(
        tokenizer_path,
        max_length=max_len,
    )

    encodings = tokenizer.encode_batch(
        [
            "Hello.",
            "How are you doing today?",
            "I am learning BERT from scratch.",
        ]
    )
    lengths = [len(encoding.ids) for encoding in encodings]

    assert len(set(lengths)) == 1
    assert lengths[0] == max_len

    assert any(tokenizer.token_to_id("[PAD]") in encoding.ids for encoding in encodings)

    assert all(length <= max_len for length in lengths)

    pad_id = tokenizer.token_to_id("[PAD]")

    for encoding in encodings:
        assert len(encoding.ids) == len(encoding.attention_mask)

        for token_id, attention in zip(
            encoding.ids,
            encoding.attention_mask,
        ):
            if token_id == pad_id:
                assert attention == 0
            else:
                assert attention == 1
