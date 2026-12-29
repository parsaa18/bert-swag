from pathlib import Path
import random
import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch import nn


def create_checkpoint(
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    epoch: int,
    validation_loss: float | None = None,
) -> dict:

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "validation_loss": validation_loss,
        "rng_state": {
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
            "python": random.getstate(),
        },
    }

    return checkpoint


def save_checkpoint(
    checkpoint: dict,
    output_dir: str | Path,
) -> Path:

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    epoch = checkpoint["epoch"]
    checkpoint_path = output_dir / f"checkpoint_epoch_{epoch:02d}.pt"

    torch.save(checkpoint, checkpoint_path)

    return checkpoint_path


def load_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    device: torch.device,
    optimizer: Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    is_finetuning: bool = False,
) -> int:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    if is_finetuning:
        return 0

    if optimizer is None or scheduler is None:
        raise ValueError("Optimizer and scheduler are required when resuming training.")

    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    rng_state = checkpoint["rng_state"]

    torch.set_rng_state(rng_state["torch"].cpu())

    if rng_state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([state.cpu() for state in rng_state["cuda"]])

    random.setstate(rng_state["python"])

    return checkpoint["epoch"]


def get_latest_checkpoint(
    checkpoint_dir: str | Path,
) -> Path | None:

    checkpoint_dir = Path(checkpoint_dir)

    if not checkpoint_dir.is_dir():
        return None

    checkpoints = list(checkpoint_dir.glob("checkpoint_epoch_*.pt"))

    if not checkpoints:
        return None

    return max(checkpoints, key=lambda path: int(path.stem.split("_")[-1]))


def get_best_checkpoint(checkpoint_dir: str | Path) -> Path | None:
    checkpoint_dir = Path(checkpoint_dir)

    best_checkpoint_path = checkpoint_dir / "best_checkpoint.pt"

    if not best_checkpoint_path.is_file():
        return None

    return best_checkpoint_path


def get_best_validation_loss(checkpoint_dir: str | Path) -> float:
    best_checkpoint_path = get_best_checkpoint(checkpoint_dir)

    if best_checkpoint_path is None:
        return float("inf")

    checkpoint = torch.load(
        best_checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    validation_loss = checkpoint.get("validation_loss")

    if validation_loss is None:
        raise ValueError("Best checkpoint does not contain validation_loss.")
    return validation_loss
