"""Per-image binary Dice diagnostic for aligned probability and mask arrays."""

import numpy as np


def binary_dice(probability, target, threshold=0.5):
    """Compute overlap of thresholded 2D masks; two empty masks score 1."""
    probability, target = np.asarray(probability), np.asarray(target)
    if probability.shape != target.shape or probability.ndim != 2:
        raise ValueError("Expected matching 2D probability and target arrays")
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be in [0, 1]")
    if not np.isfinite(probability).all() or not np.isfinite(target).all():
        raise ValueError("Inputs must be finite")

    pred, gt = probability > threshold, target >= 0.5
    denominator = int(pred.sum()) + int(gt.sum())
    return 2 * int((pred & gt).sum()) / denominator if denominator else 1.0
