import torch
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR


def get_linear_schedule_with_warmup(
    current_step: int,
    total_steps: int,
    warmup_steps: int,
) -> float:

    if current_step < warmup_steps:
        return current_step / max(1, warmup_steps)

    return max(
        0.0,
        (total_steps - current_step) / max(1, total_steps - warmup_steps),
    )


def create_scheduler(
    optimizer: Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> LambdaLR:

    warmup_steps = int(total_steps * warmup_ratio)

    lr_lambda = lambda current_step: get_linear_schedule_with_warmup(
        current_step=current_step,
        total_steps=total_steps,
        warmup_steps=warmup_steps,
    )

    return LambdaLR(optimizer, lr_lambda)
