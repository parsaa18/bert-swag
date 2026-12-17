from pathlib import Path

from tokenizer import load_tokenizer, train_tokenizer

TEMP_DIR = Path("outputs/tokenizer_inspection")
CORPUS_PATH = TEMP_DIR / "sample.txt"

TEMP_DIR.mkdir(parents=True, exist_ok=True)
CORPUS_PATH.write_text(
    "hello\n"
    "The cat is learning natural language processing.\n"
    "BERT is a language model.\n"
    "Transformers process natural language.\n"
    "We are building BERT from scratch.\n"
    "hello again \n"
    "the dog is playing with the ball\n",
    encoding="utf-8",
)

tokenizer_path = train_tokenizer(
    corpus_path=CORPUS_PATH,
    output_dir=TEMP_DIR,
    vocab_size=300,
    min_frequency=1,
)

tokenizer = load_tokenizer(
    tokenizer_path=tokenizer_path,
    max_length=20,
)

text = "The cat is learning natural language processing."

encoding = tokenizer.encode(text)

print("Tokens:", encoding.tokens)
print("IDs:", encoding.ids)
print("Attention mask:", encoding.attention_mask)
print("Type IDs:", encoding.type_ids)
print("Special tokens mask:", encoding.special_tokens_mask)

print("\nToken-by-token breakdown:")

for i, (token, token_id) in enumerate(zip(encoding.tokens, encoding.ids)):
    print(f"Position: {i} | Token: {token} | ID: {token_id}")

print("\nDecoded:", tokenizer.decode(encoding.ids))

batch_encoding = tokenizer.encode_batch(
    [
        ("The cat is sleeping.", "The dog is playing."),
        ("hello", "how are you"),
    ]
)

for i, enc in enumerate(batch_encoding):
    print("\n", i)
    print("Tokens:", enc.tokens)
    print("IDs:", enc.ids)
    print("Attention mask:", enc.attention_mask)
    print("Type IDs:", enc.type_ids)
    print("Special tokens mask:", enc.special_tokens_mask)

# - tokens are human-readable pieces of text.
# - ids are numerical identifiers for those pieces.
# - attention_mask tells the model which positions are padding.
# - type_ids distinguish sentence A from sentence B.
# - special_tokens_mask identifies special tokens.
