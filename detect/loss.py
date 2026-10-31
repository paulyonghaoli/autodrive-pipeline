"""CenterPoint's losses and decoding: focal loss on the heatmaps, L1 on the regression at
object centres; peaks of the heatmap back to boxes."""

import numpy as np
import torch
from torch.nn import functional as F

from detect.data import Grid

# offset x2, z, log size x3, sin, cos, velocity x2 (velocity down-weighted, as CenterPoint)
REG_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 0.2)
REG_LOSS_WEIGHT = 0.25


def focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CenterNet's penalty-reduced focal loss (alpha 2, beta 4), per positive."""
    p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
    pos = target.eq(1).float()
    pos_loss = torch.log(p) * (1 - p) ** 2 * pos
    neg_loss = torch.log(1 - p) * p ** 2 * (1 - target) ** 4 * (1 - pos)
    return -(pos_loss.sum() + neg_loss.sum()) / pos.sum().clamp(min=1)


def reg_loss(reg: torch.Tensor, batch: dict) -> torch.Tensor:
    B, C, H, W = reg.shape
    pred = reg.float().view(B, C, H * W).gather(2, batch["ind"][:, None, :].expand(B, C, -1))
    pred = pred.permute(0, 2, 1)                                     # (B, MAX_OBJECTS, C)
    w = batch["mask"][..., None].expand_as(pred).clone()
    w[..., 8:] *= batch["vel_ok"][..., None]                         # unknown velocity: skip
    w = w * pred.new_tensor(REG_WEIGHTS)
    return (F.l1_loss(pred, batch["reg"], reduction="none") * w).sum() / batch["mask"].sum().clamp(min=1)


def total_loss(outputs, batch) -> tuple[torch.Tensor, dict]:
    """Summed over the heads, each normalized by its own objects (as CenterPoint's tasks)."""
    hm = sum(focal_loss(h, t["heatmap"]) for (h, _), t in zip(outputs, batch["targets"]))
    rg = sum(reg_loss(r, t) for (_, r), t in zip(outputs, batch["targets"]))
    return hm + REG_LOSS_WEIGHT * rg, {"heatmap": hm.item(), "reg": rg.item()}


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
