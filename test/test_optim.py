"""python -m pytest test/test_optim.py"""
from types import SimpleNamespace

import pytest
import torch

from src.utils.optim import build_optimizers, usable_scheduler, warmup_cosine


def params(**changes):
    values = dict(optimizer="adamw", weight_decay=0.05, momentum=0.9, lr_scheduler="cosine", lr_step_size=7, lr_decay_rate=0.5, lr_warmup_epochs=1)
    return SimpleNamespace(**{**values, **changes})


def model():
    return torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))


def test_warmup_then_down():
    factors = [warmup_cosine(s, total=100, warmup=10) for s in range(101)]
    assert factors[0] < 0.1 and factors[10] == 1.0
    assert factors[10:] == sorted(factors[10:], reverse=True)
    assert factors[100] == pytest.approx(0.01)


def test_values_of_old_tasks_do_not_end_the_learning():
    assert usable_scheduler(params(lr_scheduler="reduce_on_plateau", lr_decay_rate=0.001)) == "none"
    assert usable_scheduler(params(lr_scheduler="multistep")) == "none"
    assert usable_scheduler(params(lr_scheduler="reduce_on_plateau")) == "reduce_on_plateau"


def test_weight_decay_reaches_the_weights_only():
    optimizer = build_optimizers(model(), params(lr_scheduler="none"), lr=0.01, total_steps=10, steps_per_epoch=5)
    decay = {tuple(p.shape): g["weight_decay"] for g in optimizer.param_groups for p in g["params"]}
    assert decay[(4, 3, 3, 3)] == 0.05 and decay[(4,)] == 0


@pytest.mark.parametrize("name, monitor", [("cosine", None), ("step", None), ("reduce_on_plateau", "val_loss")])
def test_schedules_build(name, monitor):
    built = build_optimizers(model(), params(lr_scheduler=name), lr=0.01, total_steps=100, steps_per_epoch=10)
    assert built["lr_scheduler"].get("monitor") == monitor


def test_one_epoch_training_still_warms_up_and_trains():
    built = build_optimizers(model(), params(), lr=0.01, total_steps=9, steps_per_epoch=9)
    schedule = built["lr_scheduler"]["scheduler"]
    rates = []
    for _ in range(9):
        rates.append(built["optimizer"].param_groups[0]["lr"])
        built["optimizer"].step()
        schedule.step()
    assert max(rates) == pytest.approx(0.01)
