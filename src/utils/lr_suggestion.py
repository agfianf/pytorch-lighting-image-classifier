"""A learning rate suggestion that survives a noisy finder curve.

Lightning suggests the point where the raw loss falls fastest. Every point of that curve is the loss of a single batch, so with a small batch the steepest fall is often noise, even where the loss is already exploding. That picked 0.083 instead of about 0.0001 for a training with batch 8, and the model learned nothing.
"""
from typing import List, Optional

import numpy as np


def suggest_lr(lrs: List[float], losses: List[float], window: int = 15, skip_begin: int = 5) -> Optional[float]:
    """Learning rate where the smoothed loss falls fastest, looking only before its lowest point.

    Returns None when the curve gives no usable answer; the caller then keeps the configured learning rate.
    """
    lr = np.asarray(lrs, dtype=float)
    loss = np.asarray(losses, dtype=float)
    keep = np.isfinite(loss) & np.isfinite(lr) & (lr > 0)
    lr, loss = lr[keep], loss[keep]
    if len(loss) < 2 * window:
        return None

    # median first, so that one bad batch does not pull its neighbours along, then the mean
    half = window // 2
    padded = np.pad(loss, half, mode="edge")
    smooth = np.array([np.median(padded[i : i + window]) for i in range(len(loss))])
    smooth = np.convolve(np.pad(smooth, half, mode="edge"), np.ones(window) / window, mode="valid")

    lowest = int(np.argmin(smooth))
    if lowest - skip_begin < 3:
        return None  # the loss never fell
    slope = np.gradient(smooth, np.log10(lr))[skip_begin:lowest]
    if slope.min() >= 0:
        return None
    return float(lr[skip_begin + int(np.argmin(slope))])
