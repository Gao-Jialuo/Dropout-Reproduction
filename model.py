"""MLP 模型：可配置层数、单元数、激活函数、Dropout 保留率、是否加输入 dropout。

论文 6.1.1 用全连接网络（permutation invariant）。
- hidden_layers: list[int]，例如 [1024, 1024, 1024] 表示 3 个隐藏层各 1024 单元
- activation:    'logistic' (sigmoid) 或 'relu'
- p_hidden:      隐藏层 dropout 保留率（论文 0.5）
- p_input:        输入层 dropout 保留率（论文 0.8），None 表示不加输入 dropout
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
                # PyTorch nn.Dropout 的 p 是 drop 概率；论文的 p 是 retain 概率
                layers.append(nn.Dropout(p=1.0 - p_hidden))
        layers.append(nn.Linear(dims[-1], n_classes, bias=True))
        self.net = nn.Sequential(*layers)

        self._init_weights(init)

    def _init_weights(self, init: str) -> None:
        for m in self.net:
            if isinstance(m, nn.Linear):
                if init == "auto":
                    # ReLU 用 He，sigmoid 用 Xavier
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
        x = x.view(x.size(0), -1)            # flatten 28x28 -> 784
        if self.p_input is not None and self.p_input < 1.0:
            # 训练时按 retain 概率保留输入；Dropout 内部会做 scaling
            x = nn.functional.dropout(x, p=1.0 - self.p_input, training=self.training)
        return self.net(x)
