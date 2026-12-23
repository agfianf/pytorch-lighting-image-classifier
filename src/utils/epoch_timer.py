"""Where the time of each epoch goes: waiting for data, training steps, validation, reporting.

Without this split a slow epoch looks the same whether the data loader, the GPU or the logging holds it back, and the wrong one gets optimised.
"""
import time
from collections import defaultdict
from contextlib import contextmanager

import torch
from clearml import Task
from lightning.pytorch.callbacks import Callback


class EpochTimer(Callback):
    """Put it first in the callback list, so that the work of the other callbacks is not counted as a training step.

    - data wait: the loop had no batch ready (includes the copy to the GPU). High means the data loader is too slow.
    - train step: forward, backward and optimizer, as the main process sees it.
    - validation: the whole validation loop, including its data loading.
    - reporting: metrics and ClearML calls, measured by the other callback through `section`.
    - gpu step: the same training steps measured on the GPU's own clock. On a GPU shared with other jobs it includes their turns.
    """

    def __init__(self):
        super().__init__()
        self.history = []
        self._reset()

    def _reset(self):
        self.spent = defaultdict(float)
        self.images = 0
        self._gpu_events = []
        self._mark = time.perf_counter()
        self._epoch_start = self._mark

    @contextmanager
    def section(self, name):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.spent[name] += time.perf_counter() - start

    def on_train_epoch_start(self, trainer, pl_module):
        self._reset()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        now = time.perf_counter()
        self.spent["data wait"] += now - self._mark
        self._step_start = now
        self.images += len(batch[1])
        if torch.cuda.is_available():
            self._gpu_start = torch.cuda.Event(enable_timing=True)
            self._gpu_start.record()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if torch.cuda.is_available():
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self._gpu_events.append((self._gpu_start, end))
        self.spent["train step"] += time.perf_counter() - self._step_start

    def after_batch(self):
        """Called by the last callback of the batch: the wait for the next batch starts here."""
        self._mark = time.perf_counter()

    def on_validation_start(self, trainer, pl_module):
        self._val_start = time.perf_counter()

    def on_validation_end(self, trainer, pl_module):
        if not trainer.sanity_checking:
            self.spent["validation"] += time.perf_counter() - self._val_start

    def finish_epoch(self, epoch):
        """Called by the last callback of the epoch, after its own reporting."""
        total = time.perf_counter() - self._epoch_start
        if self._gpu_events:
            torch.cuda.synchronize()
            self.spent["gpu step"] = sum(a.elapsed_time(b) for a, b in self._gpu_events) / 1000
        row = {k: self.spent.get(k, 0.0) for k in ("data wait", "train step", "validation", "reporting", "gpu step")}
        row["total"] = total
        train_time = total - row["validation"]
        row["images_per_s"] = self.images / train_time if train_time > 0 else 0.0
        self.history.append(row)

        logger = Task.current_task().get_logger()
        for name, value in row.items():
            if name != "images_per_s":
                logger.report_scalar("Epoch time (s)", name, value, epoch)
        logger.report_scalar("Training speed", "images per second", row["images_per_s"], epoch)
        print(
            f"\n⏱️ epoch {epoch}: {total:.1f} s = data wait {row['data wait']:.1f} + train step {row['train step']:.1f}"
            f" (gpu {row['gpu step']:.1f}) + validation {row['validation']:.1f} | reporting {row['reporting']:.1f}"
            f" | {row['images_per_s']:.0f} img/s"
        )

    def median(self):
        """Median of every part over the epochs, without the first one (it starts the workers and warms up the GPU)."""
        rows = self.history[1:] or self.history
        if not rows:
            return {}
        return {k: sorted(r[k] for r in rows)[len(rows) // 2] for k in rows[0]}
