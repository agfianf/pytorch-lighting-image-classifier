"""python -m pytest test/test_image_store.py"""
import numpy as np
from PIL import Image

from src.data_controller.image_store import ImageStore, label_conflicts, split_out_copies


def save(path, seed):
    Image.fromarray(np.random.default_rng(seed).integers(0, 256, (90, 60, 3), dtype=np.uint8)).save(path)
    return str(path)


def make_store(**kwargs):
    return ImageStore(input_size=32, max_bytes=kwargs.pop("max_bytes", 10**9), **kwargs)


def test_unreadable_images_are_left_out(tmp_path):
    good = save(tmp_path / "a.png", 0)
    bad = tmp_path / "b.png"
    bad.write_bytes(b"not an image")
    store = make_store()
    assert store.check_all([good, str(bad)]) == [good]
    assert store.get(good).shape == (32, 32, 3)


def test_grey_and_transparent_images_become_rgb(tmp_path):
    Image.new("L", (50, 40), 100).save(tmp_path / "grey.png")
    Image.new("RGBA", (50, 40), (10, 20, 30, 128)).save(tmp_path / "alpha.png")
    store = make_store()
    assert store.decode(str(tmp_path / "grey.png"))[0, 0].tolist() == [100, 100, 100]
    assert store.decode(str(tmp_path / "alpha.png"))[0, 0].tolist() == [10, 20, 30]


def test_images_of_the_input_size_can_be_changed_by_the_augmentation(tmp_path):
    """Resize returns the same array then, and an augmentation writes into it."""
    path = tmp_path / "same.png"
    Image.new("RGB", (32, 32), "red").save(path)
    store = make_store()
    store.check_all([str(path)])
    before = store.get(str(path)).copy()
    from src.augment.custom import CustomAugmentation
    import albumentations as al
    augment = al.Compose(CustomAugmentation(input_size=32).get_list_train())
    for _ in range(30):
        augment(image=store.get(str(path)))
    assert np.array_equal(store.get(str(path)), before)


def test_over_the_limit_and_switched_off_give_the_same_pixels(tmp_path):
    paths = [save(tmp_path / f"{i}.png", i) for i in range(3)]
    full, one, off = make_store(), make_store(max_bytes=32 * 32 * 3), make_store(enabled=False)
    for store in (full, one, off):
        assert store.check_all(paths) == paths
    assert (len(full.images), len(one.images), len(off.images)) == (3, 1, 0)
    for path in paths:
        assert np.array_equal(full.get(path), one.get(path)) and np.array_equal(full.get(path), off.get(path))


def test_copies_and_label_conflicts(tmp_path):
    a, b, a2 = save(tmp_path / "a.png", 1), save(tmp_path / "b.png", 2), save(tmp_path / "a2.png", 1)
    store = make_store()
    store.check_all([a, b, a2])
    kept, copies = split_out_copies([(a, 0), (b, 1)], [(a2, 1)], store.digests)
    assert kept == [(b, 1)] and copies == [(a, 0)]
    assert label_conflicts([(a, 0), (b, 1), (a2, 1)], store.digests) == [[(a, 0), (a2, 1)]]
    assert label_conflicts([(a, 1), (a2, 1)], store.digests) == []
