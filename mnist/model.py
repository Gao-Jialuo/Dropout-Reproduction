"""Configurable MLP with Dropout (retain-probability semantics).

Implements the permutation-invariant fully connected nets from
Srivastava et al. 2014, Section 6.1.1.
- hidden_layers: list[int], e.g. [1024, 1024, 1024] for three hidden layers
- activation:    'logistic' (sigmoid) or 'relu'
- p_hidden:      hidden-layer dropout retain probability (paper: 0.5)
- p_input:       input-layer dropout retain probability (paper: 0.8);
                 None disables input dropout
"""
from __future__ import annotations
import torch
import torch.nn as nn


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name in ("logistic", "sigmoid"):
        return nn.Sigmoid()
    if name == "relu":
        return nn.ReLU()
    raise ValueError(f"unknown activation: {name}")


class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 28 * 28,
        n_classes: int = 10,
        hidden_layers: list[int] = [1024, 1024, 1024],
        activation: str = "relu",
        p_hidden: float | None = 0.5,
        p_input: float | None = 0.8,
        init: str = "auto",
    ) -> None:
        super().__init__()
        self.p_hidden = p_hidden
        self.p_input = p_input
        self.activation = activation

        layers: list[nn.Module] = []
        dims = [in_dim] + list(hidden_layers)
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1], bias=True))
            layers.append(_make_activation(activation))
            if p_hidden is not None and p_hidden < 1.0:
                # nn.Dropout uses drop probability; the paper uses retain probability
                layers.append(nn.Dropout(p=1.0 - p_hidden))
        layers.append(nn.Linear(dims[-1], n_classes, bias=True))
        self.net = nn.Sequential(*layers)

        self._init_weights(init)

    def _init_weights(self, init: str) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                if init == "auto":
                    # He for ReLU, Xavier for sigmoid
                    if self.activation == "relu":
                        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                    else:
                        nn.init.xavier_normal_(m.weight)
                elif init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                elif init == "xavier":
                    nn.init.xavier_normal_(m.weight)
                else:
                    raise ValueError(f"unknown init: {init}")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)  # flatten 28x28 -> 784
        if self.p_input is not None and self.p_input < 1.0:
            # Keep inputs with retain probability; Dropout applies inverted scaling
            x = nn.functional.dropout(x, p=1.0 - self.p_input, training=self.training)
        return self.net(x)
