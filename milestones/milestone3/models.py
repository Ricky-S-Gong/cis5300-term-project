"""Probe heads and trainable Gemma Scope 2 JumpReLU SAE."""

import torch
from torch import Tensor, nn


class JumpReLU(torch.autograd.Function):
    """Hard JumpReLU with a rectangular threshold-gradient estimator."""

    @staticmethod
    def forward(ctx, values: Tensor, threshold: Tensor) -> Tensor:
        ctx.save_for_backward(values, threshold)
        return values * (values > threshold)

    @staticmethod
    def backward(ctx, gradient: Tensor) -> tuple[Tensor, Tensor]:
        values, threshold = ctx.saved_tensors
        bandwidth = 0.01
        near = (values - threshold).abs() < bandwidth / 2
        threshold_gradient = -gradient * threshold * near / bandwidth
        return gradient * (values > threshold), threshold_gradient.sum_to_size(
            threshold.shape
        )


class SAE(nn.Module):
    """Residual SAE initialized from the official checkpoint."""

    def __init__(self, weights: dict[str, Tensor]) -> None:
        super().__init__()
        for name in ("W_enc", "W_dec", "b_enc", "b_dec", "threshold"):
            setattr(self, name, nn.Parameter(weights[name.lower()].float().clone()))
        if self.W_enc.shape != (1152, 16384) or self.W_dec.shape != (16384, 1152):
            raise ValueError("Unexpected SAE checkpoint dimensions")

    def encode(self, residual: Tensor) -> Tensor:
        return JumpReLU.apply(residual @ self.W_enc + self.b_enc, self.threshold)

    def decode(self, latents: Tensor) -> Tensor:
        return latents @ self.W_dec + self.b_dec


class Probe(nn.Module):
    """Classify one question from its activation vector or ordered sequence."""

    def __init__(self, width: int, head: str) -> None:
        super().__init__()
        self.recurrent = (
            nn.LSTM(width, 128, batch_first=True) if head == "lstm" else None
        )
        self.head = (
            nn.Sequential(
                nn.Linear(width, 128),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Dropout(0.15),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1),
            )
            if head == "mlp"
            else nn.Linear(128 if self.recurrent is not None else width, 1)
        )

    def forward(self, features: Tensor, lengths: Tensor) -> Tensor:
        if self.recurrent is not None:
            states, _ = self.recurrent(features)
            features = states[
                torch.arange(len(states), device=states.device), lengths - 1
            ]
        return self.head(features).flatten()
