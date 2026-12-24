"""python -m pytest test/test_batch_normalize.py"""
from types import SimpleNamespace

import albumentations as al
import numpy as np
import torch
from albumentations.pytorch.transforms import ToTensorV2

from src.augment.custom import CustomAugmentation
from src.data import ImageDataModule

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def test_same_as_normalize_in_the_workers():
    image = np.random.default_rng(0).integers(0, 256, (300, 180, 3), dtype=np.uint8)
    before = al.Compose([al.Resize(224, 224), al.Normalize(mean=MEAN, std=STD), ToTensorV2()])(image=image)["image"]

    raw = al.Compose(CustomAugmentation(input_size=224).get_list_test())(image=image)["image"]
    assert raw.dtype == torch.uint8
    module = SimpleNamespace(d_dataset=SimpleNamespace(mean=MEAN, std=STD), _mean_std=None)
    after, _ = ImageDataModule.on_after_batch_transfer(module, (raw[None], torch.zeros(1)), 0)
    assert torch.allclose(after[0], before, atol=1e-5)


def test_onnx_sample_input_passes_through():
    sample = torch.randn(1, 3, 8, 8)
    assert ImageDataModule.on_after_batch_transfer(None, sample, 0) is sample


def test_float_batches_are_left_alone():
    images = torch.randn(2, 3, 8, 8)
    out, _ = ImageDataModule.on_after_batch_transfer(None, (images, torch.zeros(2)), 0)
    assert torch.equal(out, images)
