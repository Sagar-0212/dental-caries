"""Training-time augmentation shared by every dataset in the project."""

import random
from typing import Tuple

import torch
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as TF

FLIP_PROBABILITY = 0.5
MAX_ROTATION_DEGREES = 45.0


class PairedAugmentation:
    """Turns a grayscale image and its mask into augmented tensors.

    One flip decision and one rotation angle are drawn per pair and applied to
    both, so the mask stays aligned with the image. Brightness and contrast
    jitter then changes the image only.

    Each call draws one integer in ``[0, max_seed]`` from Python's ``random`` and
    seeds torch with it. The order of the random draws is part of the experiment
    record: reordering them changes what a given training seed produces.
    """

    def __init__(self, size: int = 384, max_seed: int = 10000):
        self.size = [size, size]
        self.max_seed = max_seed
        self.jitter = T.ColorJitter(brightness=0.5, contrast=0.5)

    def __call__(self, image: Image.Image, mask: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        torch.manual_seed(random.randint(0, self.max_seed))
        flip = torch.rand(1).item() < FLIP_PROBABILITY
        angle = torch.empty(1).uniform_(-MAX_ROTATION_DEGREES, MAX_ROTATION_DEGREES).item()

        def align(picture: Image.Image) -> Image.Image:
            return TF.rotate(TF.hflip(picture) if flip else picture, angle)

        image, mask = self.jitter(align(image)), align(mask)
        return self._finish(image), self._finish(mask)

    def _finish(self, picture: Image.Image) -> torch.Tensor:
        return TF.to_tensor(TF.resize(picture, self.size))
