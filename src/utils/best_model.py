"""The best weights so far go to ClearML while the training runs, so a stopped or crashed run still leaves a model."""
import os
import shutil
import time

from clearml import OutputModel, Task
from lightning.pytorch.callbacks import Callback, ModelCheckpoint


class BestModelUploader(Callback):
    def __init__(self, checkpoint: ModelCheckpoint, d_model, name: str = "best-raw", every_minutes: float = 5.0):
        super().__init__()
        self.checkpoint = checkpoint
        self.d_model = d_model
        self.name = name
        self.every_seconds = every_minutes * 60
        self.output_model = None  # the final export updates this one instead of registering a second
        self._last_time = None
        self._last_path = ""
        self._copies = []

    def on_train_start(self, trainer, pl_module):
        self._last_time = time.monotonic()

    def on_train_epoch_start(self, trainer, pl_module):
        path = self.checkpoint.best_model_path
        if not path or path == self._last_path:
            return
        try:
            # a large file gets more time, at 0.5 MB/s, so that uploads do not pile up: ClearML makes the training wait when two are pending
            if time.monotonic() - self._last_time < max(self.every_seconds, os.path.getsize(path) / 500_000):
                return
            self._last_time, self._last_path = time.monotonic(), path
            # a copy: the checkpoint callback deletes this file as soon as a better one exists, and the upload runs in the background. Every upload has its own file, because an earlier one may still be reading its copy; ClearML has at most two pending, so older copies can go
            os.makedirs("export_model", exist_ok=True)
            copy = os.path.join("export_model", f"best-so-far-{trainer.current_epoch}.ckpt")
            shutil.copyfile(path, copy)
            self._copies.append(copy)
            while len(self._copies) > 3:
                os.remove(self._copies.pop(0))
            if self.output_model is None:
                self.output_model = OutputModel(task=Task.current_task(), name=self.name, framework="Pytorch")
                self.output_model.update_design(config_dict={"net": self.d_model.architecture, "input_size": self.d_model.input_size})
            self.output_model.update_weights(weights_filename=copy, target_filename=f"{self.name}-{self.d_model.architecture}.ckpt", auto_delete_file=False)
            print(f"💾 uploading the best model so far: {os.path.basename(path)}")
        except Exception as e:
            print("could not upload the best model so far:", e)  # never a reason to stop a training
