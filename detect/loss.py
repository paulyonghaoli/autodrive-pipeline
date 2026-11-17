"""CenterPoint's losses and decoding: focal loss on the heatmaps, L1 on the regression at
object centres; peaks of the heatmap back to boxes."""

import numpy as np
import torch
from torch.nn import functional as F

from detect.data import Grid

# offset x2, z, log size x3, sin, cos, velocity x2 (velocity down-weighted, as CenterPoint)
REG_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2)
REG_LOSS_WEIGHT = 0.25


def _per(total: torch.Tensor, count) -> torch.Tensor:
    """total / max(count, 1), in total's dtype and device."""
    return total / torch.as_tensor(count, dtype=total.dtype, device=total.device).clamp(min=1)


def focal_loss(logits: torch.Tensor, target: torch.Tensor,
               norm: torch.Tensor | float | None = None) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss (alpha 2, beta 4), per positive. norm: the
    positive count to divide by (default: this batch's own)."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * (1 - pos)
    return -_per(pos_loss.sum() + neg_loss.sum(), pos.sum() if norm is None else norm)


def reg_loss(reg: torch.Tensor, batch: dict, norm: torch.Tensor | float | None = None) -> torch.Tensor:
    B, C, H, W = reg.shape
    pred = reg.float().view(B, C, H * W).gather(2, batch["ind"][:, None, :].expand(B, C, -1))
    pred = pred.permute(0, 2, 1)                                     # (B, MAX_OBJECTS, C)
    w = batch["mask"][..., None].expand_as(pred).clone()
    w[..., 8:] *= batch["vel_ok"][..., None]                         # unknown velocity: skip
    w = w * pred.new_tensor(REG_WEIGHTS)
    return _per((F.l1_loss(pred, batch["reg"], reduction="none") * w).sum(),
                batch["mask"].sum() if norm is None else norm)


def normalizers(targets: list[dict]) -> torch.Tensor:
    """(heads, 2): each head's positive heatmap cells and objects in a batch, what
    focal_loss and reg_loss divide by. Summed over ranks and micro-batches, they make a
    sharded batch's loss equal to the whole batch's (detect.dist)."""
    return torch.stack([torch.stack([t["heatmap"].eq(1).sum(), t["mask"].sum().long()])
                        for t in targets]).to(torch.float64)


def total_loss(outputs, batch, norms: torch.Tensor | None = None) -> tuple[torch.Tensor, dict]:
    """Summed over the heads, each normalized by its own objects (as CenterPoint's tasks).
    norms: normalizers() of the global batch (default: this batch's own). The parts come
    back as detached tensors, so logging doesn't synchronize with the GPU every step."""
    norms = [(None, None)] * len(outputs) if norms is None else norms
    hm = sum(focal_loss(h, t["heatmap"], n[0])
             for (h, _), t, n in zip(outputs, batch["targets"], norms))
    rg = sum(reg_loss(r, t, n[1]) for (_, r), t, n in zip(outputs, batch["targets"], norms))
    return hm + REG_LOSS_WEIGHT * rg, {"heatmap": hm.detach(), "reg": rg.detach()}


@torch.no_grad()
def decode(heatmap: torch.Tensor, reg: torch.Tensor, grid: Grid, k: int = 500,
           threshold: float = 0.05, classes: tuple[int, ...] | None = None) -> list[dict]:
    """Top-k heatmap peaks (a 3x3 max-pool stands in for NMS) -> boxes per sample, in the
    ego frame: (n, 9) x y z w l h yaw vx vy, scores and labels (heatmap channel i is class
    classes[i])."""
    B, _, H, W = heatmap.shape
    scores = torch.sigmoid(heatmap.float())
    peaks = scores * (F.max_pool2d(scores, 3, 1, 1) == scores)
    top, idx = peaks.view(B, -1).topk(k)
    label, cell = idx // (H * W), idx % (H * W)
    if classes is not None:
        label = label.new_tensor(classes)[label]
    cy, cx = cell // W, cell % W
    r = reg.float().view(B, reg.shape[1], -1).gather(2, cell[:, None, :].expand(B, reg.shape[1], -1))
    x = (cx + r[:, 0]) * grid.cell + grid.x_range[0]
    y = (cy + r[:, 1]) * grid.cell + grid.y_range[0]
    size = r[:, 3:6].clamp(max=4).exp()
    yaw = torch.atan2(r[:, 6], r[:, 7])
    boxes = torch.stack([x, y, r[:, 2], size[:, 0], size[:, 1], size[:, 2], yaw, r[:, 8], r[:, 9]], 2)
    out = []
    for b in range(B):
        keep = top[b] > threshold
        out.append({"boxes": boxes[b][keep].cpu().numpy(), "scores": top[b][keep].cpu().numpy(),
                    "labels": label[b][keep].cpu().numpy()})
    return out


def decode_heads(outputs, heads, k: int = 500, threshold: float = 0.05) -> list[dict]:
    """decode() per head, merged per sample and cut back to the k best (the metric's cap)."""
    per_head = [decode(h, r, g, k, threshold, c) for (h, r), (g, c) in zip(outputs, heads)]
    out = []
    for parts in zip(*per_head):
        d = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
        best = np.argsort(-d["scores"], kind="stable")[:k]
        out.append({key: v[best] for key, v in d.items()})
    return out
