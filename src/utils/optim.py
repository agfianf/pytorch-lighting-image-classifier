"""Optimizer and learning rate schedule from the 3_Training parameters."""
import math

import torch
from timm.optim.optim_factory import create_optimizer_v2

from config.list_timm_of_optimizer import LIST_OPTIMIZERS_TIMM
from src.schema.config import TrainConfig

SCHEDULERS = ("none", "cosine", "step", "reduce_on_plateau")


def usable_scheduler(d_train: TrainConfig) -> str:
    """The configured schedule, or "none" with a warning when its values would stop the training from learning.

    These parameters had no effect for years, so old tasks carry values nobody ever tried, such as a decay rate of 0.001: one step of that schedule ends the learning.
    """
    name = (d_train.lr_scheduler or "none").lower()
    if name not in SCHEDULERS:
        print(f"⚠️ unknown lr_scheduler {name!r}, using none. Choose from {', '.join(SCHEDULERS)}")
        return "none"
    if name in ("step", "reduce_on_plateau") and not (0.05 <= d_train.lr_decay_rate < 1 and d_train.lr_step_size >= 1):
        print(f"⚠️ lr_scheduler {name} ignored: lr_decay_rate={d_train.lr_decay_rate} must be from 0.05 to below 1 and lr_step_size={d_train.lr_step_size} at least 1")
        return "none"
    return name


def warmup_cosine(step: int, total: int, warmup: int, floor: float = 0.01) -> float:
    """Factor on the learning rate: up in a line during the warmup, then down along a cosine to 1 % of it."""
    if step < warmup:
        return (step + 1) / (warmup + 1)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))


def build_optimizers(model: torch.nn.Module, d_train: TrainConfig, lr: float, total_steps: int, steps_per_epoch: int):
    """What LightningModule.configure_optimizers returns."""
    name = d_train.optimizer.lower()
    if name not in LIST_OPTIMIZERS_TIMM:
        print(f"⚠️ unknown optimizer {name!r}, using adamw")
        name = "adamw"
    # given the model, timm keeps weight decay off the biases and the norm layers
    optimizer = create_optimizer_v2(model, opt=name, lr=lr, weight_decay=d_train.weight_decay, momentum=d_train.momentum)

    scheduler = usable_scheduler(d_train)
    print(f"optimizer {name} lr={lr} weight_decay={d_train.weight_decay} momentum={d_train.momentum} | schedule {scheduler}")
    if scheduler == "none":
        return optimizer
    if scheduler == "cosine":
        warmup = min(int(d_train.lr_warmup_epochs * steps_per_epoch), total_steps // 3)
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warmup_cosine(step, total_steps, warmup))
        config = {"scheduler": schedule, "interval": "step"}
    elif scheduler == "step":
        config = {"scheduler": torch.optim.lr_scheduler.StepLR(optimizer, step_size=d_train.lr_step_size, gamma=d_train.lr_decay_rate), "interval": "epoch"}
    else:
        plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=d_train.lr_step_size, factor=d_train.lr_decay_rate)
        config = {"scheduler": plateau, "interval": "epoch", "monitor": "val_loss"}
    return {"optimizer": optimizer, "lr_scheduler": config}
