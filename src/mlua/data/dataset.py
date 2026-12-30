"""Patch datasets for training and full-image datasets for validation."""

import time
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from evaluate.evaluation_utils import get_data_test_overlap, rgb2gray

from .augment import PairedAugmentation

PathLike = Union[str, Path]


def _open_gray(path: PathLike) -> Image.Image:
    with Image.open(path) as handle:
        return handle.convert("L")


def _load_pair(image_path: PathLike, mask_path: Optional[PathLike], size: int) -> Tuple[Image.Image, Image.Image]:
    """Load an image and its mask; a missing mask becomes an all-background one."""
    image = _open_gray(image_path)
    if mask_path is not None and Path(mask_path).exists():
        return image, _open_gray(mask_path)
    return image, Image.new("L", (size, size))


class TrainDataset(Dataset):
    """Augmented training patches read from disk.

    Unlabeled images come after the labeled ones and get an empty mask, which the
    unsupervised branch never looks at.
    """

    def __init__(self, image_list: Sequence[PathLike], label_list: Sequence[PathLike],
                 ul_image_list: Optional[Sequence[PathLike]] = None, transize: int = 384):
        self.transize = transize
        self.pairs = list(zip(image_list, label_list))
        self.pairs += [(path, None) for path in ul_image_list or ()]
        self.augment = PairedAugmentation(transize)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.augment(*_load_pair(*self.pairs[index], self.transize))


class CachedTrainDataset(Dataset):
    """Training patches decoded into memory once, then augmented on every access."""

    def __init__(self, image_list: Sequence[PathLike], label_list: Sequence[Optional[PathLike]],
                 transize: int = 384, enable_cache: bool = True, max_seed: int = 100000):
        self.transize = transize
        self.enable_cache = enable_cache
        self.data_paths = list(zip(image_list, label_list))
        self.augment = PairedAugmentation(transize, max_seed=max_seed)
        self.cached_images: List[Image.Image] = []
        self.cached_labels: List[Image.Image] = []
        if enable_cache:
            started = time.time()
            for paths in self.data_paths:
                image, mask = _load_pair(*paths, transize)
                self.cached_images.append(image)
                self.cached_labels.append(mask)
            print(f"[Dataset] Cached {len(self)} patches in {time.time() - started:.2f}s", flush=True)

    def __len__(self) -> int:
        return len(self.data_paths)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        if self.enable_cache:
            return self.augment(self.cached_images[index], self.cached_labels[index])
        return self.augment(*_load_pair(*self.data_paths[index], self.transize))


class ValDataset(Dataset):
    """Full radiographs cut into overlapping 384x384 windows, with the uncut mask."""

    def __init__(self, img_path_list: Sequence[PathLike], gt_path_list: Sequence[PathLike]):
        self.pairs = list(zip(img_path_list, gt_path_list))

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        windows, _, _, full_mask = get_data_test_overlap(*self.pairs[index])
        gray = rgb2gray(windows)[:, 0].astype(np.uint8)  # rounds down
        return (
            torch.from_numpy(gray).float() / 255.0,
            torch.from_numpy(full_mask[0, 0].astype(np.float32)) / 255.0,
        )
