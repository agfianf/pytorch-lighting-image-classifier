"""The best model on every validation and test image, and the numbers the report shows."""
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

FEW_IMAGES = 30  # with fewer images of a class, one image more or less moves its result by several percent


@dataclass
class SplitResult:
    name: str  # "validation" or "test"
    probs: np.ndarray  # images x classes
    labels: np.ndarray
    paths: List[str]
    classes: List[str]
    loss: float = float("nan")

    @property
    def predicted(self) -> np.ndarray:
        return self.probs.argmax(1)

    @property
    def accuracy(self) -> float:
        return float((self.predicted == self.labels).mean())

    @property
    def majority_share(self) -> float:
        """Accuracy of a model that always answers the most common class."""
        return float(np.bincount(self.labels).max() / len(self.labels))

    def confusion(self) -> np.ndarray:
        """Rows are the true class, columns the answer."""
        n = len(self.classes)
        return np.bincount(self.labels * n + self.predicted, minlength=n * n).reshape(n, n)

    def per_class(self) -> List[Dict]:
        matrix = self.confusion()
        rows = []
        for i, name in enumerate(self.classes):
            hit, real, answered = matrix[i, i], matrix[i].sum(), matrix[:, i].sum()
            precision = hit / answered if answered else 0.0
            recall = hit / real if real else float("nan")
            f1 = 2 * hit / (real + answered) if real else float("nan")
            rows.append({"class": name, "images": int(real), "found": int(hit), "precision": float(precision), "recall": float(recall), "f1": float(f1)})
        return rows

    @property
    def macro_f1(self) -> float:
        """Mean F1 of the classes that have images, every class counting the same."""
        return float(np.nanmean([r["f1"] for r in self.per_class()]))

    def mistakes(self) -> np.ndarray:
        """Indices of the wrong answers, the most confident first."""
        wrong = np.flatnonzero(self.predicted != self.labels)
        return wrong[np.argsort(-self.probs[wrong].max(1), kind="stable")]


@dataclass
class Threshold:
    value: float
    precision: float
    recall: float
    missed: int
    false_alarms: int


@dataclass
class Sweep:
    """What a two-class model does when "positive" needs a higher or lower score than 0.5."""
    positive: int
    points: List[Threshold] = field(default_factory=list)
    best: Optional[Threshold] = None  # highest F1


def at_threshold(result: SplitResult, positive: int, value: float) -> Threshold:
    said_yes = result.probs[:, positive] >= value
    is_yes = result.labels == positive
    hit = int((said_yes & is_yes).sum())
    return Threshold(
        value=float(value),
        precision=hit / max(1, int(said_yes.sum())),
        recall=hit / max(1, int(is_yes.sum())),
        missed=int((~said_yes & is_yes).sum()),
        false_alarms=int((said_yes & ~is_yes).sum()),
    )


def sweep_thresholds(result: SplitResult, positive: int) -> Sweep:
    points = [at_threshold(result, positive, v) for v in np.round(np.arange(0.05, 0.96, 0.05), 2)]
    # several thresholds can be equally good, all of them for a near-perfect model: then stay close to 0.5, the one the model uses
    best = max(points, key=lambda p: (round(2 * p.precision * p.recall / max(1e-9, p.precision + p.recall), 6), -abs(p.value - 0.5)))
    return Sweep(positive=positive, points=points, best=best)


@torch.no_grad()
def predict(model, loader, samples, name: str, classes: List[str], prepare) -> SplitResult:
    """Run the model over an unshuffled loader; `samples` are its (path, label) pairs in the same order."""
    was_training, home = model.training, model.device
    # Lightning leaves the model on the CPU after a fit or test
    device = torch.device("cuda") if torch.cuda.is_available() else home
    logits, labels = [], []
    try:
        model.to(device).eval()
        for batch in loader:
            batch = [part.to(device, non_blocking=True) for part in batch]
            images, target = prepare(batch, 0)
            logits.append(model(images).float().cpu())
            labels.append(target.cpu())
    finally:
        # back where it was: TorchScript remembers the device it was exported from
        model.to(home).train(was_training)
    logits, labels = torch.cat(logits), torch.cat(labels)
    assert labels.tolist() == [label for _, label in samples], "the loader's order differs from the list of images"
    return SplitResult(
        name=name,
        probs=logits.softmax(1).numpy(),
        labels=labels.numpy(),
        paths=[path for path, _ in samples],
        classes=list(classes),
        loss=float(torch.nn.functional.cross_entropy(logits, labels)),
    )
