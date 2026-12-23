"""python -m pytest test/test_eager_loader.py"""
import time

import pytest
import torch
from torch.utils.data import Dataset

from src.data_controller.eager_loader import EagerDataLoader


class Numbers(Dataset):
    def __init__(self, n, delay=0.0):
        self.n, self.delay = n, delay

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        time.sleep(self.delay)
        return i


@pytest.mark.parametrize("workers", [0, 2])
def test_every_epoch_holds_every_image_once(workers):
    loader = EagerDataLoader(Numbers(23), batch_size=5, shuffle=True, num_workers=workers, persistent_workers=workers > 0)
    epochs = [torch.cat(list(loader)).tolist() for _ in range(4)]
    assert all(sorted(e) == list(range(23)) for e in epochs)
    assert len({tuple(e) for e in epochs}) == 4  # shuffled again every time


@pytest.mark.parametrize("workers", [0, 2])
def test_a_pass_that_stops_early_does_not_shift_the_next(workers):
    """Lightning's sanity check reads two validation batches and stops."""
    loader = EagerDataLoader(Numbers(23), batch_size=5, num_workers=workers, persistent_workers=workers > 0)
    for _ in range(2):
        iterator = iter(loader)
        next(iterator), next(iterator)
        assert torch.cat(list(loader)).tolist() == list(range(23))
        assert torch.cat(list(loader)).tolist() == list(range(23))


def test_first_batch_of_the_next_epoch_is_ready():
    loader = EagerDataLoader(Numbers(8, delay=0.05), batch_size=4, num_workers=2, persistent_workers=True)
    list(loader)
    time.sleep(1.0)  # the validation
    start = time.perf_counter()
    next(iter(loader))
    assert time.perf_counter() - start < 0.1
