"""
附录 B.2 / B.3（CIFAR 与 SVHN 同构）的 Dropout 卷积网络。
"""

from __future__ import annotations

import torch
import torch.nn as nn

PAPER_RETAIN = (0.9, 0.75, 0.75, 0.5, 0.5, 0.5)
PAPER_DROP = tuple(1.0 - p for p in PAPER_RETAIN)
# Table 4「dropout in fully connected layers only」：input/conv 无 Dropout，两 FC 为 p_drop=0.5
PAPER_FC_ONLY_DROP = (0.0, 0.0, 0.0, 0.0, 0.5, 0.5)


def apply_max_norm(model: nn.Module, max_norm: float) -> None:
    """仅裁剪 Linear/Conv 的 weight 行范数；不修改 bias。"""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                row_norms = module.weight.data.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
                scale = torch.where(
                    row_norms > max_norm,
                    max_norm / row_norms,
                    torch.ones_like(row_norms),
                )
                module.weight.data.mul_(scale)
            elif isinstance(module, nn.Conv2d):
                out_channels = module.weight.data.shape[0]
                flat = module.weight.data.view(out_channels, -1)
                row_norms = flat.norm(p=2, dim=1, keepdim=True).clamp_min(1e-8)
                scale = torch.where(
                    row_norms > max_norm,
                    max_norm / row_norms,
                    torch.ones_like(row_norms),
                )
                flat.mul_(scale)
                module.weight.data.copy_(flat.view_as(module.weight.data))


def linear_row_norm_stats(model: nn.Module) -> dict[str, float]:
    """调试用：统计 Linear 层行 L2 范数的 min/median/max。"""
    stats: dict[str, float] = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            rows = module.weight.data.norm(p=2, dim=1)
            stats[f"{name}_min"] = float(rows.min())
            stats[f"{name}_median"] = float(rows.median())
            stats[f"{name}_max"] = float(rows.max())
    return stats


class DropoutCifarCNN(nn.Module):
    """
    3×Conv（96→128→256，5×5，stride=1）+ 3×3 MaxPool stride 2
    + 2×FC（2048）+ 分类线性层。
    """

    def __init__(
        self,
        num_classes: int = 10,
        dropout_drop: tuple[float, ...] = PAPER_DROP,
        use_dropout: bool = True,
    ) -> None:
        super().__init__()
        if len(dropout_drop) != 6:
            raise ValueError("需要 6 个 Dropout 丢弃率（对应输入→3 conv→2 FC）")

        drops = [0.0] * 6 if not use_dropout else list(dropout_drop)

        self.drop_in = nn.Dropout2d(p=drops[0])
        self.conv1 = nn.Conv2d(3, 96, kernel_size=5, stride=1, padding=2)
        self.conv2 = nn.Conv2d(96, 128, kernel_size=5, stride=1, padding=2)
        self.conv3 = nn.Conv2d(128, 256, kernel_size=5, stride=1, padding=2)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2)
        self.relu = nn.ReLU(inplace=True)

        self.drop_conv1 = nn.Dropout2d(p=drops[1])
        self.drop_conv2 = nn.Dropout2d(p=drops[2])
        self.drop_conv3 = nn.Dropout2d(p=drops[3])

        self.fc1 = nn.Linear(256 * 3 * 3, 2048)
        self.fc2 = nn.Linear(2048, 2048)
        self.fc_out = nn.Linear(2048, num_classes)

        self.drop_fc1 = nn.Dropout(p=drops[4])
        self.drop_fc2 = nn.Dropout(p=drops[5])

    def forward(self, x: torch.Tensor, print_shapes: bool = False) -> torch.Tensor:
        def log(name: str, t: torch.Tensor) -> None:
            if print_shapes:
                print(f"{name:20s} {tuple(t.shape)}")

        log("input", x)
        x = self.drop_in(x)
        x = self.pool(self.relu(self.conv1(x)))
        log("pool1", x)
        x = self.drop_conv1(x)
        x = self.pool(self.relu(self.conv2(x)))
        x = self.drop_conv2(x)
        x = self.pool(self.relu(self.conv3(x)))
        x = self.drop_conv3(x)
        x = torch.flatten(x, 1)
        x = self.drop_fc1(self.relu(self.fc1(x)))
        x = self.drop_fc2(self.relu(self.fc2(x)))
        x = self.fc_out(x)
        log("logits", x)
        return x


if __name__ == "__main__":
    model = DropoutCifarCNN(num_classes=10, use_dropout=True)
    model.eval()
    dummy = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        model(dummy, print_shapes=True)