"""Image loading helpers for evaluation."""

from pathlib import Path
from typing import Union

from PIL import Image


def _load(path: Union[str, Path], mode: str) -> Image.Image:
    with Image.open(path) as handle:
        return handle.convert(mode)


def readImg(path: Union[str, Path]) -> Image.Image:
    """Load a radiograph as an RGB image."""
    return _load(path, "RGB")


def readLabel(path: Union[str, Path]) -> Image.Image:
    """Load a mask as an 8-bit single-channel image."""
    return _load(path, "L")
