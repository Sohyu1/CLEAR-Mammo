"""Non-degenerate orthogonal intervention for cross-modal disagreement.

The conflict basis is learned at the dataset level instead of being defined
from the same per-sample residual that is projected.  Consequently,

    Proj_Q(t - v)

is a genuine low-rank component of the residual rather than the identity
Proj_{t-v}(t-v) = t-v.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LearnedConflictSubspace(nn.Module):
    """Learn a low-rank orthonormal basis for unsupported text semantics."""

    def __init__(self, feature_dim: int, rank: int = 8, eps: float = 1e-8):
        super().__init__()
        if feature_dim < 2:
            raise ValueError("feature_dim must be at least 2")
        if not 0 < rank < feature_dim:
            raise ValueError(
                f"rank must be within [1, feature_dim - 1], got rank={rank}, "
                f"feature_dim={feature_dim}"
            )
        self.feature_dim = int(feature_dim)
        self.rank = int(rank)
        self.eps = float(eps)

        self.raw_basis = nn.Parameter(torch.empty(feature_dim, rank))
        nn.init.orthogonal_(self.raw_basis)

    def orthonormal_basis(self) -> torch.Tensor:
        """Return Q with Q^T Q = I while keeping gradients to ``raw_basis``."""
        basis, _ = torch.linalg.qr(self.raw_basis, mode="reduced")
        return basis

    def project(self, values: torch.Tensor) -> torch.Tensor:
        """Project tensors with trailing dimension ``feature_dim`` onto span(Q)."""
        if values.shape[-1] != self.feature_dim:
            raise ValueError(
                f"expected trailing dimension {self.feature_dim}, "
                f"got {values.shape[-1]}"
            )
        basis = self.orthonormal_basis()
        coefficients = torch.matmul(values, basis)
        return torch.matmul(coefficients, basis.transpose(0, 1))

    def decompose(
        self, residual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Split a residual into orthogonal conflict and supported components."""
        conflict = self.project(residual)
        supported = residual - conflict
        return conflict, supported

    def intervene(
        self,
        text_shared: torch.Tensor,
        visual_shared: torch.Tensor,
        strength: torch.Tensor,
    ) -> torch.Tensor:
        """Remove only the learned conflict component from shared text features.

        ``text_shared`` may be patient-level ``[B, D]`` or token-level
        ``[B, N, D]``.  ``visual_shared`` is the patient-level visual anchor
        ``[B, D]`` and is broadcast over tokens.
        """
        if text_shared.dim() not in (2, 3):
            raise ValueError("text_shared must have shape [B, D] or [B, N, D]")
        if visual_shared.dim() != 2:
            raise ValueError("visual_shared must have shape [B, D]")
        if text_shared.shape[0] != visual_shared.shape[0]:
            raise ValueError("text and visual batch sizes must match")

        if text_shared.dim() == 3:
            visual_anchor = visual_shared.unsqueeze(1)
            while strength.dim() < text_shared.dim():
                strength = strength.unsqueeze(1)
        else:
            visual_anchor = visual_shared

        residual = text_shared - visual_anchor
        conflict, supported = self.decompose(residual)
        intervened = text_shared - strength * conflict

        with torch.no_grad():
            residual_norm = residual.norm(dim=-1)
            conflict_norm = conflict.norm(dim=-1)
            supported_norm = supported.norm(dim=-1)
            self.last_projection_fraction = (
                conflict_norm / (residual_norm + self.eps)
            ).mean()
            self.last_supported_fraction = (
                supported_norm / (residual_norm + self.eps)
            ).mean()
            orthogonal_cosine = torch.sum(conflict * supported, dim=-1).abs()
            orthogonal_cosine = orthogonal_cosine / (
                conflict_norm * supported_norm + self.eps
            )
            self.last_orthogonality_error = orthogonal_cosine.mean()

        return intervened
