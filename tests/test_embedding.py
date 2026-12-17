import torch

from models import WordEmbeddings


def test_word_embeddings_output_shape():
    vocab_size = 100
    embedding_dim = 256
    pad_token_id = 0

    model = WordEmbeddings(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        pad_token_id=pad_token_id,
    )

    input_ids = torch.tensor(
        [
            [2, 15, 28, 3],
            [2, 19, 7, 3],
        ]
    )

    output = model(input_ids)

    assert output.shape == (2, 4, embedding_dim)


def test_padding_embedding_is_zero():
    model = WordEmbeddings(
        vocab_size=100,
        embedding_dim=256,
        pad_token_id=0,
    )

    output = model(torch.tensor([[2, 0, 3]]))

    assert torch.all(output[0, 1] == 0)


def test_word_embeddings_are_trainable():
    model = WordEmbeddings(
        vocab_size=100,
        embedding_dim=256,
        pad_token_id=0,
    )

    assert model.embedding.weight.requires_grad

    input_ids = torch.tensor([[2, 15, 28, 3]])
    output = model(input_ids)

    loss = output.sum()
    loss.backward()

    assert model.embedding.weight.grad is not None
    assert torch.any(model.embedding.weight.grad[2] != 0)
