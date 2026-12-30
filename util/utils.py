"""Loss functions and ramp-up schedules used by the semi-supervised training scripts."""

import math

import torch
from torch import nn


class DiceLoss(nn.Module):
    """Soft overlap loss for single-channel logits.

    For each sample the loss is ``1 - |P * T| / (|P| + |T|)``, averaged over the
    batch. The overlap is deliberately not doubled, so a perfect non-empty
    prediction scores 0.5 rather than 0. All published experiments were trained
    with this scaling; changing it would change the balance between loss terms.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if logits.shape != target.shape:
            raise ValueError(f"logits {tuple(logits.shape)} and target {tuple(target.shape)} differ in shape")
        if logits.dim() < 2 or logits.shape[1] != 1:
            raise ValueError(f"expected one channel in dimension 1, got shape {tuple(logits.shape)}")
        prob = torch.sigmoid(logits).flatten(start_dim=1)
        truth = target.flatten(start_dim=1)
        overlap = (prob * truth).sum(dim=1)
        mass = prob.sum(dim=1) + truth.sum(dim=1)
        return (1.0 - (overlap + self.eps) / (mass + self.eps)).mean()


def sigmoid_mse_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor) -> torch.Tensor:
    """Squared difference of the two probability maps, one value per pixel (not reduced)."""
    if student_logits.shape != teacher_logits.shape:
        raise ValueError(
            f"student {tuple(student_logits.shape)} and teacher {tuple(teacher_logits.shape)} differ in shape"
        )
    return (torch.sigmoid(student_logits) - torch.sigmoid(teacher_logits)).square()


def sigmoid_rampup(step: float, length: float) -> float:
    """Gaussian-shaped warm-up ``exp(-5 (1 - t)^2)``, with ``t`` going 0 -> 1 over ``length`` steps.

    Schedule from Laine & Aila, "Temporal Ensembling for Semi-Supervised Learning" (2017).
    """
    if length <= 0:
        return 1.0
    progress = min(max(float(step) / length, 0.0), 1.0)
    return math.exp(-5.0 * (1.0 - progress) ** 2)


def get_current_consistency_weight(epoch: float, consistency_rampup: float, weight: float = 0.1) -> float:
    """Consistency-loss weight at ``epoch``, warming up to ``weight``."""
    return weight * sigmoid_rampup(epoch, consistency_rampup)
