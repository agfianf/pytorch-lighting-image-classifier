"""python -m pytest test/test_report.py"""
import re

import numpy as np
import pytest
import torch
from PIL import Image

from src.report.evaluate import SplitResult, at_threshold, predict, sweep_thresholds
from src.report.html import ReportData, findings, render


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "<b>odd & name.jpg"
    Image.new("RGB", (40, 60), "red").save(path)
    return str(path)


def result(labels, yes_scores, path="x.jpg", name="test"):
    p = np.asarray(yes_scores, dtype=float)
    return SplitResult(name, np.stack([1 - p, p], 1), np.asarray(labels), [path] * len(p), ["no", "yes"], 0.1)


def data(results, **kwargs):
    return ReportData("run <1>", "sub", ["no", "yes"], {"no": 10, "yes": 5}, results, **kwargs)


def test_numbers():
    r = result([0, 0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8, 0.3])
    assert r.accuracy == pytest.approx(0.6) and r.majority_share == pytest.approx(0.6)
    assert r.confusion().tolist() == [[2, 1], [1, 1]]
    yes = r.per_class()[1]
    assert (yes["precision"], yes["recall"], yes["f1"]) == (0.5, 0.5, 0.5)
    assert r.mistakes().tolist() == [2, 4]  # 0.9 sure, then 0.7 sure


def test_equally_good_thresholds_leave_it_at_half():
    r = result([0, 0, 1, 1], [0.01, 0.02, 0.98, 0.99])
    assert sweep_thresholds(r, 1).best.value == 0.5


def test_threshold():
    r = result([0, 0, 1, 1], [0.1, 0.45, 0.4, 0.9])
    low = at_threshold(r, 1, 0.4)
    assert (low.missed, low.false_alarms) == (0, 1)
    assert sweep_thresholds(r, 1).best.recall == 1.0


def test_says_when_accuracy_is_only_the_common_class():
    """212 of 218 right by always answering no: 97 % accuracy, and not one of the wanted images found."""
    text = " ".join(t for _, t in findings(data([result([0] * 212 + [1] * 6, [0.1] * 218)])))
    assert "always answering “no” would give 97.2%" in text
    assert "only 6 of “yes” (0 found)" in text


def test_says_when_test_images_are_in_training():
    r = [result([0, 1], [0.1, 0.9])]
    assert any("identical" in t and k == "check" for k, t in findings(data(r, copies_found=4)))
    assert any("left out" in t and k == "good" for k, t in findings(data(r, copies_found=4, copies_removed=4)))


def test_page_is_complete_and_self_contained(image):
    val = result([0, 0, 1, 1], [0.1, 0.7, 0.4, 0.9], image, "validation")
    epochs = [dict(train_loss=1 / (i + 1), val_loss=1 / (i + 1), train_acc=0.5, val_acc=0.6, lr=1e-3) for i in range(3)]
    page = render(data([val, result([0, 1], [0.9, 0.9], image)], epochs=epochs, best_epoch=3, sweep=sweep_thresholds(val, 1), epoch_time={"total": 5, "data wait": 1, "train step": 2, "validation": 1}))
    assert "Threshold for" in page and "Wrong answers, test: 1 of 2" in page
    assert not re.search(r"(src|href)=\"https?:", page) and "nan" not in page.lower().replace("nance", "")
    assert "<b>odd" not in page and "run <1>" not in page


@pytest.mark.parametrize("count", [1, 2])
def test_one_epoch_and_missing_classes_render(image, count):
    epochs = [dict(train_loss=1.0, val_loss=1.0, train_acc=0.5, val_acc=0.5, lr=1e-3)] * count
    render(data([result([0, 0], [0.1, 0.2], image)], epochs=epochs, best_epoch=1))


def test_predict_checks_the_order():
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(12, 2))
    model.device = torch.device("cpu")
    batches = [(torch.randn(2, 3, 2, 2), torch.tensor([0, 1]))]
    same = lambda batch, _: batch
    out = predict(model, batches, [("a", 0), ("b", 1)], "test", ["no", "yes"], same)
    assert out.probs.shape == (2, 2) and np.allclose(out.probs.sum(1), 1)
    with pytest.raises(AssertionError):
        predict(model, batches, [("a", 1), ("b", 0)], "test", ["no", "yes"], same)
