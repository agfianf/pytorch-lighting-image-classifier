"""python -m pytest test/test_splitter.py"""
import random
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.data_controller.image_store import ImageStore
from src.data_controller.manipulator import splitter_dataset as module


@pytest.fixture(autouse=True)
def no_clearml(monkeypatch):
    monkeypatch.setattr(module, "Task", SimpleNamespace(current_task=lambda: SimpleNamespace(set_parameter=lambda *a: None)))


def fill(folder, seeds):
    folder.mkdir(parents=True)
    for seed in seeds:
        Image.fromarray(np.random.default_rng(seed).integers(0, 256, (40, 40, 3), dtype=np.uint8)).save(folder / f"{seed}.png")


def split(tmp_path, **kwargs):
    ratios = SimpleNamespace(ratio_train=0.8, ratio_val=0.2, ratio_test=0.0)
    (tmp_path / "test").mkdir(exist_ok=True)
    return module.splitter_dataset(ratios, str(tmp_path / "train"), str(tmp_path / "test"), ImageStore(32, 10**9), **kwargs)


def test_split_does_not_follow_the_global_seed(tmp_path):
    fill(tmp_path / "train" / "no", range(20))
    fill(tmp_path / "train" / "yes", range(100, 120))
    random.seed(32)
    first = split(tmp_path)
    random.seed(48)
    assert split(tmp_path)[1:4] == first[1:4]


def test_split_is_the_one_earlier_runs_had(tmp_path):
    """They shuffled with the global state, seeded with 32."""
    fill(tmp_path / "train" / "no", range(20))
    fill(tmp_path / "train" / "yes", range(100, 120))
    random.seed(32)
    expected = []
    for index, name in enumerate(("no", "yes")):
        images = [(str(p), index) for p in sorted((tmp_path / "train" / name).iterdir())]
        random.shuffle(images)
        expected += images[16:20]
    assert split(tmp_path)[2] == expected


@pytest.mark.parametrize("remove, emptied", [(True, ["yes"]), (False, [])])
def test_says_when_a_class_loses_every_training_image(tmp_path, remove, emptied):
    fill(tmp_path / "train" / "no", range(20))
    fill(tmp_path / "train" / "yes", range(100, 110))
    fill(tmp_path / "test" / "yes", range(100, 110))
    metadata = split(tmp_path, remove_copies=remove)[4]
    assert metadata["classes_emptied"] == emptied
    assert metadata["count"]["train"] == {"no": 16, "yes": 0 if remove else 8}
