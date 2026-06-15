from __future__ import annotations

import argparse

import torch
from torch import nn


class Conv2dWithConstraint(nn.Conv2d):
    """Conv2d layer with max-norm constrained weights."""

    def __init__(self, *args, max_norm: float = 1.0, **kwargs) -> None:
        self.max_norm = max_norm
        super().__init__(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.weight.renorm_(p=2, dim=0, maxnorm=self.max_norm)
        return super().forward(x)


class EEGNet(nn.Module):
    """Compact EEGNet decoder for SSVEP classification.

    Input shape: batch x 1 x channels x time_points.
    Output shape: batch x n_classes.
    """

    def __init__(
        self,
        n_channels: int = 9,
        n_classes: int = 40,
        n_samples: int = 250,
        f1: int = 8,
        d: int = 2,
        f2: int = 16,
        temporal_kernel: int = 64,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        if n_channels <= 0 or n_samples <= 0 or n_classes <= 1:
            raise ValueError("Invalid EEGNet dimensions")

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_samples = n_samples
        self.f1 = f1
        self.d = d
        self.f2 = f2
        self.temporal_kernel = temporal_kernel
        self.dropout = dropout
        depthwise_filters = f1 * d

        self.features = nn.Sequential(
            nn.Conv2d(
                1,
                f1,
                kernel_size=(1, temporal_kernel),
                padding=(0, temporal_kernel // 2),
                bias=False,
            ),
            nn.BatchNorm2d(f1),
            Conv2dWithConstraint(
                f1,
                depthwise_filters,
                kernel_size=(n_channels, 1),
                groups=f1,
                bias=False,
                max_norm=1.0,
            ),
            nn.BatchNorm2d(depthwise_filters),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(
                depthwise_filters,
                depthwise_filters,
                kernel_size=(1, 16),
                padding=(0, 8),
                groups=depthwise_filters,
                bias=False,
            ),
            nn.Conv2d(depthwise_filters, f2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(f2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, n_channels, n_samples)
            n_features = int(self.features(dummy).numel())
        self.classifier = nn.Linear(n_features, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = torch.flatten(x, start_dim=1)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check EEGNet forward pass")
    parser.add_argument("--samples", type=int, default=250)
    parser.add_argument("--channels", type=int, default=9)
    parser.add_argument("--classes", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = EEGNet(n_channels=args.channels, n_classes=args.classes, n_samples=args.samples)
    x = torch.randn(args.batch_size, 1, args.channels, args.samples)
    y = model(x)
    print(f"input_shape={tuple(x.shape)}")
    print(f"output_shape={tuple(y.shape)}")
    print(f"parameters={count_parameters(model)}")
    print(f"output_finite={bool(torch.isfinite(y).all())}")


if __name__ == "__main__":
    main()
