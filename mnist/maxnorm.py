"""Max-norm constraint (Srivastava et al. 2014, Appendix A.3).

For each hidden unit j, constrain the L2 norm of its incoming weight
vector w_j to be at most c. For a Linear layer y = x @ W^T + b,
incoming weights are the rows of W, so we project row-wise.
"""
from __future__ import annotations
import torch


@torch.no_grad()
def max_norm_constraint_(module: torch.nn.Module, c: float) -> None:
    """In-place L2 max-norm projection on all Linear layers in module.

    Args:
        module: any nn.Module; Linear layers are visited recursively.
        c:      norm upper bound (paper MNIST uses c=2).
    """
    if isinstance(module, torch.nn.Linear):
        w = module.weight  # shape: (out_features, in_features)
        # Row-wise norms (incoming weights of each output unit)
        norm = w.norm(dim=1, keepdim=True)  # (out, 1)
        desired = torch.clamp(norm, max=c)
        scale = torch.where(norm > c, desired / (norm + 1e-12), torch.ones_like(norm))
        w.mul_(scale)
    for child in module.children():
        max_norm_constraint_(child, c)


def apply_max_norm_after_step(optimizer, modules, c: float):
    """Patch optimizer.step so max-norm is applied after every update.

    Usage:
        opt = torch.optim.SGD(...)
        apply_max_norm_after_step(opt, [model], c=2.0)
    """
    original_step = optimizer.step

    def patched_step(*args, **kwargs):
        out = original_step(*args, **kwargs)
        for m in modules:
            max_norm_constraint_(m, c)
        return out

    optimizer.step = patched_step
    return optimizer
