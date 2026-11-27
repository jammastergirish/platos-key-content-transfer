"""The paper's map: orthogonal Procrustes rotation plus one global scale, fit in closed form."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class RotScale:
    mu_a: torch.Tensor  # [dA]
    mu_b: torch.Tensor  # [dB]
    R: torch.Tensor  # [dB, dA], semi-orthogonal when dims differ
    s: float

    def __call__(self, za: torch.Tensor) -> torch.Tensor:
        return self.mu_b + self.s * (za - self.mu_a) @ self.R.T


def fit_rotscale(ZA: torch.Tensor, ZB: torch.Tensor) -> RotScale:
    """ZA [n, dA], ZB [n, dB]: rows are paired keys (one key per row).

    R = U V^T where  ZB~^T ZA~ = U S V^T  (thin SVD);  s = ||ZB~||_F / ||ZA~||_F.
    """
    ZA = ZA.double()
    ZB = ZB.double()
    mu_a, mu_b = ZA.mean(0), ZB.mean(0)
    A, B = ZA - mu_a, ZB - mu_b
    U, _, Vh = torch.linalg.svd(B.T @ A, full_matrices=False)
    R = U @ Vh
    s = (B.norm() / A.norm()).item()
    return RotScale(mu_a.float(), mu_b.float(), R.float(), s)


def random_rotscale(fit: RotScale, seed: int = 0) -> RotScale:
    """Control: same means and scale, but a random semi-orthogonal matrix."""
    g = torch.Generator().manual_seed(seed)
    dB, dA = fit.R.shape
    Q, _ = torch.linalg.qr(
        torch.randn(max(dA, dB), min(dA, dB), generator=g, dtype=torch.float64)
    )
    R = Q if dB >= dA else Q.T
    return RotScale(fit.mu_a, fit.mu_b, R.float(), fit.s)
