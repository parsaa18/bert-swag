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
) -> dict:

    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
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
    optimizer: Optimizer,
    scheduler: LambdaLR,
    device: torch.device,
) -> int:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    rng_state = checkpoint["rng_state"]

    torch.set_rng_state(rng_state["torch"])

    if rng_state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(rng_state["cuda"])

    random.setstate(rng_state["python"])
    return checkpoint["epoch"]
