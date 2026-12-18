import torch
import pytest
from models import WordEmbeddings, PositionEmbeddings, BertEmbedding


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


def test_position_embeddings_output_shape():
    batch_size = 2
    sequence_length = 4
    embedding_dim = 8

    model = PositionEmbeddings(
        max_position_embeddings=512,
        embedding_dim=embedding_dim,
    )

    input_ids = torch.tensor(
        [
            [2, 15, 28, 3],
            [2, 19, 7, 3],
        ]
    )

    output = model(input_ids)

    assert output.shape == (
        batch_size,
        sequence_length,
        embedding_dim,
    )


def test_position_embeddings_are_same_across_sequences():
    model = PositionEmbeddings(
        max_position_embeddings=512,
        embedding_dim=8,
    )

    input_ids = torch.tensor(
        [
            [2, 15, 28, 3],
            [2, 19, 7, 3],
        ]
    )

    output = model(input_ids)

    assert torch.equal(output[0], output[1])


def test_position_embeddings_are_trainable():
    model = PositionEmbeddings(
        max_position_embeddings=512,
        embedding_dim=8,
    )

    input_ids = torch.tensor([[2, 15, 28, 3]])

    output = model(input_ids)

    assert model.embedding.weight.requires_grad

    loss = output.sum()
    loss.backward()

    assert model.embedding.weight.grad is not None
    assert torch.any(model.embedding.weight.grad[:4] != 0)


def test_position_embeddings_reject_excessive_sequence_length():
    model = PositionEmbeddings(
        max_position_embeddings=4,
        embedding_dim=8,
    )

    input_ids = torch.tensor([[2, 15, 28, 3, 7]])

    with pytest.raises(ValueError, match="exceeds"):
        model(input_ids)


def test_bert_embeddings_output_shape():
    model = BertEmbedding(
        vocab_size=16000,
        embedding_dim=256,
        pad_token_id=0,
        max_position_embeddings=256,
    )

    input_ids = torch.tensor(
        [
            [2, 15, 28, 3],
            [2, 19, 7, 3],
        ]
    )

    output = model(input_ids)

    assert output.shape == (2, 4, 256)


def test_bert_embeddings_are_trainable():
    model = BertEmbedding(
        vocab_size=100,
        embedding_dim=32,
        pad_token_id=0,
        max_position_embeddings=128,
    )

    input_ids = torch.tensor([[2, 15, 28, 3]])

    output = model(input_ids)
    loss = output.sum()  # just  to demonstrate loss
    loss.backward()

    assert model.word_embedding.embedding.weight.grad is not None
    assert model.position_embedding.embedding.weight.grad is not None


def test_bert_embeddings_eval_mode_is_deterministic():
    model = BertEmbedding(
        vocab_size=100,
        embedding_dim=32,
        pad_token_id=0,
        max_position_embeddings=128,
        dropout_prob=0.5,
    )

    model.eval()  # puts the model on inferencing mode

    input_ids = torch.tensor([[2, 15, 28, 3]])

    output1 = model(input_ids)
    output2 = model(input_ids)

    assert torch.equal(output1, output2)


def test_bert_embeddings_rejects_invalid_input_shape():
    import pytest

    model = BertEmbedding(
        vocab_size=100,
        embedding_dim=32,
        pad_token_id=0,
        max_position_embeddings=128,
    )

    input_ids = torch.tensor([2, 15, 28, 3])

    with pytest.raises(ValueError, match="input_ids"):
        model(input_ids)
