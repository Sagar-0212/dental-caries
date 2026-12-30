"""Sliding-window tiling, stitching and pixel metrics for full panoramic radiographs."""

from typing import List, Tuple

import numpy as np

from evaluate.common import readImg, readLabel

# Keeps ratios defined when a class is absent. Reported metrics depend on this value.
_EPS = 1e-4


def _padded_length(length: int, patch: int, stride: int) -> int:
    """Smallest size >= ``length`` that windows of ``patch`` cover exactly at ``stride``."""
    if length <= patch:
        return patch
    steps = -(-(length - patch) // stride)
    return patch + steps * stride


def _window_origins(height: int, width: int, patch_h: int, patch_w: int,
                    stride_h: int, stride_w: int) -> List[Tuple[int, int]]:
    """Top-left corners of every window, left to right and then top to bottom."""
    return [
        (top, left)
        for top in range(0, height - patch_h + 1, stride_h)
        for left in range(0, width - patch_w + 1, stride_w)
    ]


def _to_batch(image) -> np.ndarray:
    """PIL image -> array of shape (1, channels, height, width)."""
    pixels = np.asarray(image)
    if pixels.ndim == 2:
        pixels = pixels[..., None]
    return np.moveaxis(pixels, -1, 0)[None]


def _pad_to_grid(batch: np.ndarray, patch_h: int, patch_w: int, stride_h: int, stride_w: int) -> np.ndarray:
    height, width = batch.shape[2:]
    extra_h = _padded_length(height, patch_h, stride_h) - height
    extra_w = _padded_length(width, patch_w, stride_w) - width
    if extra_h == 0 and extra_w == 0:
        return batch
    return np.pad(batch, ((0, 0), (0, 0), (0, extra_h), (0, extra_w)))


def _tile(batch: np.ndarray, patch_h: int, patch_w: int, stride_h: int, stride_w: int) -> np.ndarray:
    origins = _window_origins(*batch.shape[2:], patch_h, patch_w, stride_h, stride_w)
    windows = [batch[0, :, top:top + patch_h, left:left + patch_w] for top, left in origins]
    return np.stack(windows).astype(np.float64)


def get_data_test_overlap(test_img, test_gt, patch_height=384, patch_width=384,
                          stride_height=192, stride_width=192):
    """Load one image/mask pair and cut both into overlapping windows.

    Images whose size does not fit the window grid are zero-padded at the bottom
    and right before tiling.

    Returns ``(image_windows, mask_windows, full_image, full_mask)``, all in
    (N, channels, height, width) layout. The full arrays include any padding, so
    their size is the one to pass to ``recompone_overlap``.
    """
    grid = (patch_height, patch_width, stride_height, stride_width)
    image = _pad_to_grid(_to_batch(readImg(test_img)), *grid)
    mask = _pad_to_grid(_to_batch(readLabel(test_gt)), *grid)
    return _tile(image, *grid), _tile(mask, *grid), image, mask


def recompone_overlap(preds, img_h, img_w, stride_h, stride_w):
    """Stitch window predictions into one map, averaging wherever windows overlap.

    ``preds`` has shape (N, channels, patch_h, patch_w), in the order produced by
    ``get_data_test_overlap``. Returns an array of shape (1, channels, img_h, img_w).
    """
    if preds.ndim != 4:
        raise ValueError(f"expected 4-D predictions, got shape {preds.shape}")
    channels, patch_h, patch_w = preds.shape[1:]
    origins = _window_origins(img_h, img_w, patch_h, patch_w, stride_h, stride_w)
    if len(origins) != len(preds):
        raise ValueError(f"{img_h}x{img_w} needs {len(origins)} windows, got {len(preds)}")

    total = np.zeros((channels, img_h, img_w))
    hits = np.zeros((img_h, img_w))
    for window, (top, left) in zip(preds, origins):
        area = np.s_[top:top + patch_h, left:left + patch_w]
        total[(slice(None), *area)] += window
        hits[area] += 1
    if not hits.all():
        raise ValueError(f"windows do not cover the full {img_h}x{img_w} image")
    return (total / hits)[None]


def rgb2gray(rgb):
    """ITU-R 601 luma of an (N, 3, H, W) array or tensor, keeping a channel axis of size 1."""
    if rgb.ndim != 4 or rgb.shape[1] != 3:
        raise ValueError(f"expected shape (N, 3, H, W), got {tuple(rgb.shape)}")
    red, green, blue = rgb[:, 0:1], rgb[:, 1:2], rgb[:, 2:3]
    return 0.299 * red + 0.587 * green + 0.114 * blue


def metric_calculate(target: np.ndarray, prediction: np.ndarray):
    """Pixel metrics for binary masks (values above 0.5 count as positive).

    Returns ``(accuracy, iou, dice, precision, specificity, sensitivity)``.
    """
    truth = np.asarray(target) > 0.5
    guess = np.asarray(prediction) > 0.5
    tp = np.count_nonzero(truth & guess)
    fp = np.count_nonzero(~truth & guess)
    fn = np.count_nonzero(truth & ~guess)
    tn = truth.size - tp - fp - fn

    def ratio(part, whole):
        return part / (whole + _EPS)

    return (
        ratio(tp + tn, truth.size),
        ratio(tp, tp + fp + fn),
        ratio(2 * tp, 2 * tp + fp + fn),
        ratio(tp, tp + fp),
        ratio(tn, tn + fp),
        ratio(tp, tp + fn),
    )
