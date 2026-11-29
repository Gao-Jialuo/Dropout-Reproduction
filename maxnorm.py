"""Max-norm constraint (Srivastava et al. 2014, Appendix A.3).

对每个隐藏单元 j，把它所有 incoming weights 组成的向量 w_j 的 L2 范数
约束在常数 c 以内。对 Linear 层 `y = x @ W^T + b`，incoming weights
对应 W 的每一行，因此按行做投影。
"""
from __future__ import annotations
import torch


@torch.no_grad()
def max_norm_constraint_(module: torch.nn.Module, c: float) -> None:
    """就地投影：对 module 中所有 Linear 层的权重按行做 L2 max-norm 投影。

    Args:
        module: 任意 nn.Module，会递归遍历其中的 Linear 层。
        c:      范数上限（论文 MNIST 用 c=2）。
    """
    if isinstance(module, torch.nn.Linear):
        w = module.weight  # shape: (out_features, in_features)
        # 按行（每个输出单元的 incoming weights）计算范数
        norm = w.norm(dim=1, keepdim=True)              # (out, 1)
        desired = torch.clamp(norm, max=c)              # 不超过 c
        scale = torch.where(norm > c, desired / (norm + 1e-12), torch.ones_like(norm))
        w.mul_(scale)
    for child in module.children():
        max_norm_constraint_(child, c)


def apply_max_norm_after_step(optimizer, modules, c: float):
    """注册一个 hook：每次 optimizer.step() 后对所有 module 做 max-norm 投影。

    用法:
        opt = torch.optim.SGD(...)
        apply_max_norm_after_step(opt, [model], c=2.0)
    """
    # 包装 optimizer.step
    original_step = optimizer.step

    def patched_step(*args, **kwargs):
        out = original_step(*args, **kwargs)
        for m in modules:
            max_norm_constraint_(m, c)
        return out

    optimizer.step = patched_step
    return optimizer
