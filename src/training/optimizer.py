import torch
from torch import nn


def create_optimizer(model: nn.Module, config: dict):

    decay_parameters = []
    no_decay_parameters = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue

        if name.endswith(".bias") or "layer_norm" in name.lower():
            no_decay_parameters.append(parameter)

        else:
            decay_parameters.append(parameter)
    optimizer = torch.optim.AdamW(
        [
            {
                "params": decay_parameters,
                "weight_decay": config["weight_decay"],
            },
            {
                "params": no_decay_parameters,
                "weight_decay": 0.0,
            },
        ],
        lr=config["learning_rate"],
        betas=tuple(config["betas"]),
        eps=config["epsilon"],
    )

    return optimizer
