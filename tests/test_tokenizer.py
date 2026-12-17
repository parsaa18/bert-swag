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

    assert encoding.tokens[0] == "[CLS]"
    assert encoding.tokens[-1] == "[SEP]"

    pair_encoding = tokenizer.encode(
        "The cat is sleeping.",
        "The dog is playing.",
    )

    assert pair_encoding.tokens[0] == "[CLS]"
    assert pair_encoding.tokens[-1] == "[SEP]"
    assert 1 in pair_encoding.type_ids

    decoded = tokenizer.decode(encoding.ids)

    assert decoded == "BERT is a language model."
