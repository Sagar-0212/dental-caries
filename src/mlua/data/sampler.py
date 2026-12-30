"""Batch sampler that mixes labeled and unlabeled patches in a fixed ratio."""

from itertools import islice
from typing import Iterator, List, Sequence

import numpy as np
from torch.utils.data import Sampler


def _reshuffled_forever(indices: Sequence[int]) -> Iterator[int]:
    while True:
        yield from np.random.permutation(indices).tolist()


class TwoStreamBatchSampler(Sampler[List[int]]):
    """Yields batches holding ``l_batch_size`` labeled indices followed by unlabeled ones.

    An epoch is one shuffled pass over the labeled set, dropping the incomplete
    last batch. Unlabeled indices are reshuffled and reused as often as needed.
    """

    def __init__(self, l_indices: Sequence[int], ul_indices: Sequence[int],
                 batch_size: int = 8, l_batch_size: int = 4):
        self.l_indices = l_indices
        self.ul_indices = ul_indices
        self.l_batch_size = l_batch_size
        self.ul_batch_size = batch_size - l_batch_size
        for name, pool, needed in (("labeled", l_indices, self.l_batch_size),
                                   ("unlabeled", ul_indices, self.ul_batch_size)):
            if len(pool) < needed:
                raise ValueError(f"{len(pool)} {name} samples cannot fill {needed} slots per batch")

    def __len__(self) -> int:
        return len(self.l_indices) // self.l_batch_size

    def __iter__(self) -> Iterator[List[int]]:
        labeled = iter(np.random.permutation(self.l_indices).tolist())
        unlabeled = _reshuffled_forever(self.ul_indices)
        for _ in range(len(self)):
            yield [*islice(labeled, self.l_batch_size), *islice(unlabeled, self.ul_batch_size)]
