"""Standalone CPU helper for SCT color-statistics transfer."""
import cv2
import numpy as np


def transfer_color_cpu(source, target):
    """Transfer Lab color statistics between CHW RGB arrays in [0, 255]."""
    src = np.clip(source.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    trg = np.clip(target.transpose(1, 2, 0), 0, 255).astype(np.uint8)

    src_lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB).astype(np.float32)
    trg_lab = cv2.cvtColor(trg, cv2.COLOR_RGB2LAB).astype(np.float32)

    src_mean, src_std = cv2.meanStdDev(src_lab)
    trg_mean, trg_std = cv2.meanStdDev(trg_lab)
    src_mean = src_mean.reshape(1, 1, 3)
    src_std = src_std.reshape(1, 1, 3)
    trg_mean = trg_mean.reshape(1, 1, 3)
    trg_std = trg_std.reshape(1, 1, 3)

    transferred = (src_lab - src_mean) / (src_std + 1e-6) * trg_std + trg_mean
    transferred = np.clip(transferred, 0, 255).astype(np.uint8)
    transferred = cv2.cvtColor(transferred, cv2.COLOR_LAB2RGB).astype(np.float32)
    return transferred.transpose(2, 0, 1)
