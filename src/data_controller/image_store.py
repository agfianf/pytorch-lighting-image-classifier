"""Every image decoded once, resized to the model's input and kept in RAM."""
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Tuple

import albumentations as al
import numpy as np
from PIL import Image

Sample = Tuple[str, int]  # image path, class index


class ImageStore:
    """Images at input_size, decoded the way production does it: full decode with PIL, then albumentations Resize (bilinear).

    The first look at an image is the health check, and it keeps what it decoded, so no image is decoded twice in a run. Images over the memory limit are checked but not kept; they are decoded again when a batch needs them. DataLoader workers are forked after this, so they share the arrays without a copy.
    """

    def __init__(self, input_size: int, max_bytes: int, enabled: bool = True):
        self.input_size = input_size
        self.max_images = max_bytes // (input_size * input_size * 3) if enabled else 0
        self.images: Dict[str, np.ndarray] = {}
        self.digests: Dict[str, str] = {}
        self._resize = al.Compose([al.Resize(height=input_size, width=input_size, always_apply=True)])

    def decode(self, path: str) -> np.ndarray:
        with Image.open(path) as image:
            if image.mode != "RGB":  # convert() copies an RGB image too, a third of the time for a large photo
                image = image.convert("RGB")
            return self._resize(image=np.asarray(image))["image"]

    def get(self, path: str) -> np.ndarray:
        image = self.images.get(path)
        return self.decode(path) if image is None else image

    def check(self, path: str) -> bool:
        """Can this image be used? Keeps it, and a digest of its pixels, when it can."""
        try:
            image = self.decode(path)
        except Exception as e:
            print("[ERROR] Image Corrupt: ", path, e)
            return False
        self.digests[path] = hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest()
        if len(self.images) < self.max_images:
            self.images[path] = image
        return True

    def check_all(self, paths: List[str]) -> List[str]:
        """The usable ones of these images, in the same order."""
        start = time.perf_counter()
        # decoding and resizing release the GIL, so threads scale
        with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 1)) as pool:
            good = [path for path, ok in zip(paths, pool.map(self.check, paths)) if ok]
        megabytes = len(self.images) * self.input_size**2 * 3 / 1024**2
        print(f"decoded {len(paths)} images in {time.perf_counter() - start:.1f} s, {len(paths) - len(good)} unreadable | in RAM: {len(self.images)} images, {megabytes:.0f} MB")
        return good


def split_out_copies(train: List[Sample], held_out: Iterable[Sample], digests: Dict[str, str]) -> Tuple[List[Sample], List[Sample]]:
    """Training samples without the images that validation or test also holds, and the ones taken out.

    An image that sits in both is learned by heart, so its result says nothing about new images.
    """
    seen = {digests.get(path) for path, _ in held_out} - {None}
    kept = [s for s in train if digests.get(s[0]) not in seen]
    copies = [s for s in train if digests.get(s[0]) in seen]
    return kept, copies


def label_conflicts(samples: Iterable[Sample], digests: Dict[str, str]) -> List[List[Sample]]:
    """Groups of identical images that carry more than one label."""
    groups: Dict[Optional[str], List[Sample]] = {}
    for sample in samples:
        digest = digests.get(sample[0])
        if digest is not None:
            groups.setdefault(digest, []).append(sample)
    return [g for g in groups.values() if len({label for _, label in g}) > 1]
