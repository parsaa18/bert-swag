import random

import pytest
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from training.checkpoint import (
    create_checkpoint,
    save_checkpoint,
    load_checkpoint,
    get_latest_checkpoint,
    get_best_checkpoint,
    get_best_validation_loss,
)


def create_test_components():
    model = nn.Linear(4, 2)

    optimizer = AdamW(model.parameters(), lr=0.001)

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda step: 1.0 / (step + 1),
    )

    return model, optimizer, scheduler


def initialize_optimizer_state(model, optimizer):
    inputs = torch.randn(2, 4)
    targets = torch.randn(2, 2)

    loss = nn.MSELoss()(model(inputs), targets)
    loss.backward()

    optimizer.step()
    optimizer.zero_grad()

    return loss.item()


def test_create_checkpoint():
    model, optimizer, scheduler = create_test_components()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
        validation_loss=0.75,
    )

    assert checkpoint["epoch"] == 5
    assert checkpoint["validation_loss"] == 0.75

    assert "model_state_dict" in checkpoint
    assert "optimizer_state_dict" in checkpoint
    assert "scheduler_state_dict" in checkpoint
    assert "rng_state" in checkpoint


def test_save_checkpoint(tmp_path):
    model, optimizer, scheduler = create_test_components()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
    )

    checkpoint_path = save_checkpoint(
        checkpoint=checkpoint,
        output_dir=tmp_path,
    )

    assert checkpoint_path.exists()
    assert checkpoint_path.name == "checkpoint_epoch_05.pt"


def test_load_checkpoint_for_resuming(tmp_path):
    model, optimizer, scheduler = create_test_components()

    initialize_optimizer_state(model, optimizer)

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
    )

    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    expected_weights = {key: value.clone() for key, value in model.state_dict().items()}

    new_model, new_optimizer, new_scheduler = create_test_components()

    start_epoch = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=new_model,
        optimizer=new_optimizer,
        scheduler=new_scheduler,
        device=torch.device("cpu"),
    )

    assert start_epoch == 5

    for key, value in new_model.state_dict().items():
        assert torch.equal(value, expected_weights[key])

    assert new_optimizer.state_dict()["state"]
    assert new_scheduler.state_dict() == scheduler.state_dict()


def test_load_checkpoint_for_finetuning(tmp_path):
    model, optimizer, scheduler = create_test_components()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
    )

    checkpoint_path = tmp_path / "best_checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    new_model, new_optimizer, new_scheduler = create_test_components()

    start_epoch = load_checkpoint(
        checkpoint_path=checkpoint_path,
        model=new_model,
        device=torch.device("cpu"),
        optimizer=new_optimizer,
        scheduler=new_scheduler,
        is_finetuning=True,
    )

    assert start_epoch == 0

    for key, value in new_model.state_dict().items():
        assert torch.equal(
            value,
            checkpoint["model_state_dict"][key],
        )

    assert not new_optimizer.state
    assert new_scheduler.last_epoch == 0


def test_load_checkpoint_requires_optimizer_and_scheduler(tmp_path):
    model, optimizer, scheduler = create_test_components()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=5,
    )

    checkpoint_path = tmp_path / "checkpoint.pt"
    torch.save(checkpoint, checkpoint_path)

    with pytest.raises(ValueError):
        load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            device=torch.device("cpu"),
        )


def test_get_latest_checkpoint(tmp_path):
    model, optimizer, scheduler = create_test_components()

    for epoch in [1, 5, 10]:
        checkpoint = create_checkpoint(
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
        )
        save_checkpoint(checkpoint, tmp_path)

    latest_checkpoint = get_latest_checkpoint(tmp_path)

    assert latest_checkpoint is not None
    assert latest_checkpoint.name == "checkpoint_epoch_10.pt"


def test_get_latest_checkpoint_when_empty(tmp_path):
    assert get_latest_checkpoint(tmp_path) is None


def test_get_best_checkpoint(tmp_path):
    model, optimizer, scheduler = create_test_components()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=7,
        validation_loss=0.65,
    )

    best_path = tmp_path / "best_checkpoint.pt"
    torch.save(checkpoint, best_path)

    result = get_best_checkpoint(tmp_path)

    assert result == best_path


def test_get_best_checkpoint_when_missing(tmp_path):
    assert get_best_checkpoint(tmp_path) is None


def test_get_best_validation_loss(tmp_path):
    model, optimizer, scheduler = create_test_components()

    checkpoint = create_checkpoint(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=7,
        validation_loss=0.65,
    )

    torch.save(checkpoint, tmp_path / "best_checkpoint.pt")

    result = get_best_validation_loss(tmp_path)

    assert result == pytest.approx(0.65)


def test_get_best_validation_loss_when_missing(tmp_path):
    result = get_best_validation_loss(tmp_path)

    assert result == float("inf")
