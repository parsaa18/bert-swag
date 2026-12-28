import math
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from data import MLMCollator
from pathlib import Path
from .checkpoint import create_checkpoint, save_checkpoint


def calculate_total_steps(
    dataloader: DataLoader,
    epochs: int,
    gradient_accumulation_steps: int,
) -> int:
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1.")
    optimizer_steps_per_epoch = math.ceil(len(dataloader) / gradient_accumulation_steps)

    return optimizer_steps_per_epoch * epochs


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    loss_fn: nn.Module,
    device: torch.device,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:

    if len(dataloader) == 0:
        raise ValueError("Training DataLoader is empty.")
    if gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be at least 1.")
    model.train()

    total_loss = 0.0
    total_batches = len(dataloader)
    total_correct = 0
    total_masked_tokens = 0

    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(dataloader):

        input_ids = batch["input_ids"].to(device)
        token_type_ids = batch["token_type_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits, _ = model(
            input_ids=input_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask,
        )

        loss = loss_fn(
            logits.reshape(-1, logits.size(-1)),
            labels.reshape(-1),
        )

        group_start = (
            batch_idx // gradient_accumulation_steps
        ) * gradient_accumulation_steps

        current_group_size = min(
            gradient_accumulation_steps,
            total_batches - group_start,
        )
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected: {loss.item()}")
        (loss / current_group_size).backward()

        masked_positions = labels != -100
        masked_tokens = masked_positions.sum().item()
        total_masked_tokens += masked_tokens

        total_loss += loss.item() * masked_tokens

        predictions = logits.argmax(dim=-1)
        total_correct += ((predictions == labels) & masked_positions).sum().item()

        should_update = (
            batch_idx + 1
        ) % gradient_accumulation_steps == 0 or batch_idx + 1 == total_batches

        if should_update:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_grad_norm,
                error_if_nonfinite=True,
            )

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

    if total_masked_tokens == 0:
        raise ValueError("No masked tokens found in training dataset.")

    return {
        "loss": total_loss / total_masked_tokens,
        "accuracy": total_correct / total_masked_tokens,
        "learning_rate": optimizer.param_groups[0]["lr"],
    }


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    loss_fn: nn.Module,
    device: torch.device,
) -> dict[str, float]:

    if len(dataloader) == 0:
        raise ValueError("Validation DataLoader is empty.")

    if isinstance(dataloader.collate_fn, MLMCollator):
        if dataloader.collate_fn.generator is not None:
            dataloader.collate_fn.generator.manual_seed(42)

    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_masked_tokens = 0

    with torch.no_grad():

        for batch in dataloader:

            input_ids = batch["input_ids"].to(device)
            token_type_ids = batch["token_type_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            logits, _ = model(
                input_ids=input_ids,
                token_type_ids=token_type_ids,
                attention_mask=attention_mask,
            )

            loss = loss_fn(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )

            if not torch.isfinite(loss):
                raise ValueError("Non-finite validation loss detected.")

            predictions = logits.argmax(dim=-1)
            masked_positions = labels != -100

            masked_tokens = masked_positions.sum().item()

            total_correct += ((predictions == labels) & masked_positions).sum().item()

            total_masked_tokens += masked_tokens

            total_loss += loss.item() * masked_tokens

    if total_masked_tokens == 0:
        raise ValueError("No masked tokens found in validation dataset.")

    return {
        "loss": total_loss / total_masked_tokens,
        "accuracy": total_correct / total_masked_tokens,
    }


def train(
    model: nn.Module,
    train_dataloader: DataLoader,
    validation_dataloader: DataLoader,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    loss_fn: nn.Module,
    device: torch.device,
    epochs: int,
    checkpoint_dir: str | Path,
    save_every_epochs: int = 5,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
    start_epoch: int = 0,
    best_validation_loss: float = float("inf"),
) -> None:

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    for epoch in range(start_epoch, epochs):

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            device=device,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_grad_norm=max_grad_norm,
        )
        validation_metrics = validate_one_epoch(
            model, validation_dataloader, loss_fn, device
        )

        if validation_metrics["loss"] < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]

            checkpoint = create_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
                validation_loss=validation_metrics["loss"],
            )
            Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)

            best_checkpoint_path = Path(checkpoint_dir) / "best_checkpoint.pt"
            torch.save(checkpoint, best_checkpoint_path)

            print(f"Best checkpoint updated: {best_checkpoint_path}")

        if (epoch + 1) % save_every_epochs == 0:
            checkpoint = create_checkpoint(
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch + 1,
            )

            checkpoint_path = save_checkpoint(
                checkpoint=checkpoint,
                output_dir=checkpoint_dir,
            )

            print(f"Checkpoint saved: {checkpoint_path}")

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {train_metrics['loss']:.4f} "
            f"Accuracy: {train_metrics['accuracy']:.4f} "
            f"LR: {train_metrics['learning_rate']:.8f} "
            f"Validation Loss: {validation_metrics['loss']:.4f} "
            f"Validation Accuracy: {validation_metrics['accuracy']:.4f} "
        )
