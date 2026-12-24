from typing import Any, List, Optional

from pydantic import BaseModel


class OutputStep(BaseModel):
    """Outputs of every step of one epoch, kept on the device until the epoch's metrics are computed.

    Everything is detached: a stored loss would otherwise keep a part of the graph of its step alive for the whole epoch.
    """
    loss: List[Any] = []
    preds: List[Any] = []
    labels: List[Any] = []
    imgs: Optional[List[Any]] = []

    def add(self, loss, preds, labels, imgs=None):
        self.loss.append(loss.detach())
        self.preds.append(preds.detach().float())
        self.labels.append(labels.detach())
        if imgs is not None:
            # to the CPU: a large test set does not fit next to the model
            self.imgs.append(imgs.detach().cpu())

    def get(self):
        return self.loss, self.preds, self.labels, self.imgs

    def clear(self):
        self.loss.clear()
        self.preds.clear()
        self.labels.clear()
        self.imgs.clear()
