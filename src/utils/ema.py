"""A running average of the weights, used for validation, the saved checkpoints and so the final model."""
import torch
from lightning.pytorch.callbacks import Callback


class WeightAverage(Callback):
    """Averages the weights over roughly the last 1 / (1 - decay) training steps.

    The weights of a single step jump around, and so does their validation result; the average is steadier and usually a little better. The average is in the model from the validation until the next epoch starts, so the checkpoint holds it too, and the training goes on from its own weights.
    """

    def __init__(self, decay: float):
        super().__init__()
        self.decay = decay
        self.steps = 0
        self.average = None
        self.training_weights = None

    @staticmethod
    def _tensors(pl_module):
        return pl_module.model.state_dict()  # shares memory with the model

    def on_train_start(self, trainer, pl_module):
        self.steps, self.training_weights = 0, None  # the batch size and learning rate tuners train too
        self.average = {k: v.detach().clone() for k, v in self._tensors(pl_module).items()}

    @torch.no_grad()
    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        self.steps += 1
        decay = min(self.decay, (1 + self.steps) / (10 + self.steps))  # short memory at first, while the weights still move fast
        now = self._tensors(pl_module)
        keys = [k for k, v in now.items() if v.is_floating_point()]
        torch._foreach_mul_([self.average[k] for k in keys], decay)
        torch._foreach_add_([self.average[k] for k in keys], [now[k] for k in keys], alpha=1 - decay)
        for k, v in now.items():
            if not v.is_floating_point():
                self.average[k].copy_(v)

    @torch.no_grad()
    def on_validation_start(self, trainer, pl_module):
        if self.average is None or trainer.sanity_checking:
            return
        now = self._tensors(pl_module)
        self.training_weights = {k: v.detach().clone() for k, v in now.items()}
        for k, v in now.items():
            v.copy_(self.average[k])

    @torch.no_grad()
    def on_train_epoch_start(self, trainer, pl_module):
        # not earlier: Lightning saves the checkpoint at the very end of the epoch, after the other callbacks
        if self.training_weights is not None:
            for k, v in self._tensors(pl_module).items():
                v.copy_(self.training_weights[k])
            self.training_weights = None
