"""python -m pytest test/test_ema.py"""
from types import SimpleNamespace

import lightning.pytorch as pl
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch.utils.data import DataLoader, TensorDataset

from src.utils.ema import WeightAverage


class Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.BatchNorm1d(8), torch.nn.Linear(8, 2))
        self.checked = False

    def training_step(self, batch, i):
        if i == 0 and self.current_epoch > 0:
            assert torch.equal(self.model[0].weight, self.end_of_epoch)  # training goes on from its own weights
            self.checked = True
        return torch.nn.functional.cross_entropy(self.model(batch[0]), batch[1])

    def on_train_batch_end(self, *args):
        self.end_of_epoch = self.model[0].weight.detach().clone()

    def validation_step(self, batch, i):
        self.validated = self.model[0].weight.detach().clone()
        self.log("val_acc", float(self.current_epoch))


    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.5)


def test_validation_and_checkpoint_use_the_average_and_training_does_not(tmp_path):
    pl.seed_everything(0)
    data = DataLoader(TensorDataset(torch.randn(32, 4), torch.randint(0, 2, (32,))), batch_size=8)
    module, ema = Tiny(), WeightAverage(0.9)
    checkpoint = ModelCheckpoint(dirpath=tmp_path, monitor="val_acc", mode="max", save_weights_only=True)
    pl.Trainer(max_epochs=3, accelerator="cpu", callbacks=[ema, checkpoint], logger=False, enable_progress_bar=False, enable_model_summary=False).fit(module, data, data)
    saved = torch.load(checkpoint.best_model_path)["state_dict"]["model.0.weight"]
    assert torch.equal(saved, module.validated) and torch.equal(saved, ema.average["0.weight"])
    assert not torch.allclose(saved, module.end_of_epoch)
    assert module.checked


def test_average_follows_the_weights():
    ema = WeightAverage(0.5)
    module = SimpleNamespace(model=torch.nn.Linear(1, 1))
    ema.on_train_start(None, module)
    with torch.no_grad():
        module.model.weight.fill_(7.0)
    for _ in range(60):
        ema.on_train_batch_end(None, module, None, None, 0)
    assert abs(float(ema.average["weight"]) - 7.0) < 1e-3
