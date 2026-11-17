"""A CenterPoint-style pillar detector: pillar encoder -> 2D backbone -> center heatmap head.

Voxelization runs on the GPU with scatter ops (no point cap per pillar, no padding), so the
loader ships raw points and the main process does no per-point work.
"""

from typing import ClassVar

import torch
from torch import nn
from torch.nn import functional as F

from detect.boxes import CLASSES
from detect.data import N_REG, Grid, heads


def conv_bn(cin, cout, stride=1, k=3):
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, k // 2, bias=False),
                         nn.BatchNorm2d(cout, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))


class PillarEncoder(nn.Module):
    """Points -> per-pillar features (PointNet with max-pooling) -> a dense BEV image.

    Per point: x y z intensity lag, offsets to its pillar's point mean (3) and to the pillar
    centre (2) = 10 features -> Linear(64) + BN + ReLU -> max over the pillar's points.
    """

    def __init__(self, grid: Grid, channels: int = 64):
        super().__init__()
        self.grid, self.channels = grid, channels
        self.linear = nn.Linear(10, channels, bias=False)
        self.norm = nn.BatchNorm1d(channels, eps=1e-3, momentum=0.01)

    def forward(self, points: torch.Tensor, batch_size: int) -> torch.Tensor:
        g, S = self.grid, self.grid.size
        b = points[:, 0].long()
        xyz = points[:, 1:4]
        ix = ((xyz[:, 0] - g.x_range[0]) / g.pillar).long().clamp(0, S - 1)
        iy = ((xyz[:, 1] - g.y_range[0]) / g.pillar).long().clamp(0, S - 1)
        flat = (b * S + iy) * S + ix
        pillars, inverse = torch.unique(flat, return_inverse=True)
        n = torch.zeros(len(pillars), device=points.device).index_add_(
            0, inverse, torch.ones_like(xyz[:, 0]))
        mean = torch.zeros(len(pillars), 3, device=points.device).index_add_(0, inverse, xyz)
        mean = mean / n[:, None]
        centre = torch.stack([(ix.float() + 0.5) * g.pillar + g.x_range[0],
                              (iy.float() + 0.5) * g.pillar + g.y_range[0]], 1)
        feats = torch.cat([points[:, 1:6], xyz - mean[inverse], xyz[:, :2] - centre], 1)
        x = F.relu(self.norm(self.linear(feats)))
        pooled = torch.full((len(pillars), self.channels), -torch.inf, device=x.device,
                            dtype=x.dtype)
        pooled = pooled.scatter_reduce(0, inverse[:, None].expand_as(x), x, "amax")
        bev = torch.zeros(batch_size * S * S, self.channels, device=x.device, dtype=x.dtype)
        bev[pillars] = pooled
        return bev.view(batch_size, S, S, self.channels).permute(0, 3, 1, 2).contiguous()


def up(ci, f):
    return nn.Sequential(nn.ConvTranspose2d(ci, 128, f, f, bias=False),
                         nn.BatchNorm2d(128, eps=1e-3, momentum=0.01), nn.ReLU(inplace=True))


def neck(out_stride: int) -> nn.ModuleList:
    """Brings the three stages to one output stride, 128 channels each."""
    if out_stride == 4:
        return nn.ModuleList([conv_bn(64, 128, stride=2),          # 1/2 -> 1/4
                              conv_bn(128, 128, k=1),              # 1/4
                              up(256, 2)])                         # 1/8 -> 1/4
    if out_stride == 2:  # 0.4 m cells: neighbouring pedestrians stop sharing a cell
        return nn.ModuleList([conv_bn(64, 128, k=1),               # 1/2
                              up(128, 2),                          # 1/4 -> 1/2
                              up(256, 4)])                         # 1/8 -> 1/2
    raise ValueError(f"output stride {out_stride}: only 2 and 4 are built")


class Backbone(nn.Module):
    """Three strided stages (1/2, 1/4, 1/8 of the BEV grid), each brought to the output
    stride (1/4, or 1/2 for a finer head) and concatenated: PointPillars' /
    CenterPoint-pillar's RPN. One neck per output stride; the stages are shared."""

    def __init__(self, cin: int = 64, out_strides: tuple[int, ...] = (4,)):
        super().__init__()

        def stage(ci, co, n):
            return nn.Sequential(conv_bn(ci, co, 2), *[conv_bn(co, co) for _ in range(n)])

        self.s1, self.s2, self.s3 = stage(cin, 64, 3), stage(64, 128, 5), stage(128, 256, 5)
        self.necks = nn.ModuleList([neck(s) for s in out_strides])
        self.out_channels = 384

    def forward(self, x) -> list[torch.Tensor]:
        a = self.s1(x)
        b = self.s2(a)
        c = self.s3(b)
        return [torch.cat([n[0](a), n[1](b), n[2](c)], 1) for n in self.necks]


class CenterHead(nn.Module):
    """A shared conv, then a class heatmap and the regression maps (offset 2, z 1, log-size 3,
    sin/cos 2, velocity 2), each from its own two-layer branch."""

    BRANCHES: ClassVar[dict[str, int]] = {"offset": 2, "z": 1, "size": 3, "rot": 2, "vel": 2}

    def __init__(self, cin: int, n_classes: int = len(CLASSES), mid: int = 64):
        super().__init__()
        self.shared = conv_bn(cin, mid)

        def branch(co):
            return nn.Sequential(conv_bn(mid, mid), nn.Conv2d(mid, co, 3, 1, 1))

        self.heatmap = branch(n_classes)
        nn.init.constant_(self.heatmap[-1].bias, -2.19)  # initial score ~0.1: stable focal loss
        self.reg = nn.ModuleDict({k: branch(c) for k, c in self.BRANCHES.items()})

    def forward(self, x):
        x = self.shared(x)
        reg = torch.cat([self.reg[k](x) for k in self.BRANCHES], 1)
        assert reg.shape[1] == N_REG
        return self.heatmap(x), reg


class PillarDetector(nn.Module):
    """layout: detect.data.heads' name for which classes each head predicts, at what stride."""

    def __init__(self, layout: str = "4", extent: float = 51.2):
        super().__init__()
        self.heads = heads(layout, extent)
        self.encoder = PillarEncoder(self.heads[0][0])
        self.backbone = Backbone(self.encoder.channels, tuple(g.stride for g, _ in self.heads))
        self.head = nn.ModuleList([CenterHead(self.backbone.out_channels, len(c))
                                   for _, c in self.heads])

    def forward(self, points: torch.Tensor, batch_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """points (P, 6): batch slot, x y z intensity lag. Per head: heatmap logits
        (B, its classes, S, S) and regression (B, 10, S, S) at its output stride."""
        bev = self.encoder(points, batch_size)
        return [h(f) for h, f in zip(self.head, self.backbone(bev))]

    def load_state_dict(self, state, *args, **kwargs):
        """Also loads checkpoints from before the heads were a list (one head, one neck)."""
        renames = {"backbone.u1.": "backbone.necks.0.0.", "backbone.u2.": "backbone.necks.0.1.",
                   "backbone.u3.": "backbone.necks.0.2."}
        if any(k.startswith("backbone.u1.") for k in state):
            fixed = {}
            for k, v in state.items():
                for old, new in renames.items():
                    if k.startswith(old):
                        k = new + k[len(old):]
                if k.startswith("head.") and not k[5].isdigit():
                    k = "head.0." + k[5:]
                fixed[k] = v
            state = fixed
        return super().load_state_dict(state, *args, **kwargs)
