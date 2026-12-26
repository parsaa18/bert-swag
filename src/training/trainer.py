import math
import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def calculate_total_steps(
    dataloader: DataLoader,
    epochs: int,
    gradient_accumulation_steps: int,
) -> int:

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

        (loss / current_group_size).backward()
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss detected: {loss.item()}")
        total_loss += loss.item()

        predictions = logits.argmax(dim=-1)
        masked_positions = labels != -100
        total_correct += ((predictions == labels) & masked_positions).sum().item()

        total_masked_tokens += masked_positions.sum().item()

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

    return {
        "loss": total_loss / total_batches,
        "accuracy": total_correct / total_masked_tokens,
        "learning_rate": optimizer.param_groups[0]["lr"],
    }


def train(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    loss_fn: nn.Module,
    device: torch.device,
    epochs: int,
    gradient_accumulation_steps: int = 1,
    max_grad_norm: float = 1.0,
) -> None:

    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    for epoch in range(epochs):

        train_metrics = train_one_epoch(
            model=model,
            dataloader=dataloader,
            optimizer=optimizer,
            scheduler=scheduler,
            loss_fn=loss_fn,
            device=device,
            gradient_accumulation_steps=gradient_accumulation_steps,
            max_grad_norm=max_grad_norm,
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Loss: {train_metrics['loss']:.4f} "
            f"Accuracy: {train_metrics['accuracy']:.4f} "
            f"LR: {train_metrics['learning_rate']:.8f}"
        )
