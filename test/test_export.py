"""python -m pytest test/test_export.py"""
import os
from types import SimpleNamespace

import pytest

from src.utils import best_model, export


@pytest.fixture
def tags(monkeypatch):
    found = []
    logger = SimpleNamespace(report_single_value=lambda *a: None)
    task = SimpleNamespace(add_tags=found.extend, get_logger=lambda: logger)
    monkeypatch.setattr(export, "Task", SimpleNamespace(current_task=lambda: task))
    return found


@pytest.mark.parametrize("difference, expected", [(1e-6, []), (0.5, ["⚠️ onnx differs"]), (float("nan"), ["⚠️ onnx differs"])])
def test_onnx_difference_is_judged(monkeypatch, tags, difference, expected):
    monkeypatch.setattr(export, "onnx_difference", lambda *a: difference)
    export.check_onnx(None, "x.onnx", None)
    assert tags == expected


def test_a_check_that_fails_does_not_raise(monkeypatch, tags):
    def broken(*a):
        raise ImportError("no onnxruntime")

    monkeypatch.setattr(export, "onnx_difference", broken)
    export.check_onnx(None, "x.onnx", None)
    assert tags == ["⚠️ onnx not checked"]


def test_every_upload_of_the_best_model_reads_its_own_file(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    uploads = []

    class FakeModel:
        def __init__(self, **kwargs):
            pass

        def update_design(self, **kwargs):
            pass

        def update_weights(self, weights_filename, **kwargs):
            uploads.append(weights_filename)

    monkeypatch.setattr(best_model, "OutputModel", FakeModel)
    monkeypatch.setattr(best_model, "Task", SimpleNamespace(current_task=lambda: None))
    checkpoint = SimpleNamespace(best_model_path="")
    uploader = best_model.BestModelUploader(checkpoint, SimpleNamespace(architecture="net", input_size=32), every_minutes=0)
    uploader.on_train_start(None, None)
    for epoch in range(5):
        checkpoint.best_model_path = f"best-{epoch}.ckpt"
        with open(checkpoint.best_model_path, "w") as f:
            f.write(str(epoch))
        uploader._last_time = float("-inf")
        uploader.on_train_epoch_start(SimpleNamespace(current_epoch=epoch), None)
        for path, content in list(zip(uploads, range(5)))[-2:]:  # the two that may still be uploading
            assert open(path).read() == str(content)
    assert len(uploads) == 5 and len(os.listdir("export_model")) == 3
