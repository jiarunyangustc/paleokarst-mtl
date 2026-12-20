"""Cave-channel task branch: a SwinUNETR backbone with a voxel head (background / cave / channel)
and an unconformity-anchored heightfield head for channels.

Tensor layout: volumes are (B, C, Z, X, Y) with Z = time (samples) and X, Y = map view (traces);
the unconformity surface `top` is (B, X, Y) in samples relative to the top of the block.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from monai.networks.nets import SwinUNETR

GEOM_WIN = (-28, 52)    # geometry window K_g, samples relative to the unconformity (81 levels)
EXIST_WIN = (-24, 12)   # existence window K_m around the channel mouth (37 levels)


def build_backbone():
    """SwinUNETR with feature size 12 whose 1x1x1 output layer gives 3 voxel logits (background, cave, channel)."""
    net = SwinUNETR(img_size=96, in_channels=1, out_channels=14, feature_size=12, drop_rate=0.0,
                    attn_drop_rate=0.0, dropout_path_rate=0.0, use_checkpoint=True)
    return net


def set_voxel_output(backbone):
    """Replace the 14-class output layer of the pretrained SwinUNETR by a 3-class 1x1x1 convolution (raw logits)."""
    backbone.out.conv.conv = nn.Sequential(nn.Conv3d(12, 3, 1, 1))
    return backbone


def gather_window(v, top, k0, k1):
    """Gather v (B, C, Z, X, Y) at round(top) + k for k in [k0, k1] -> (B, C, K, X, Y) and an inside-block flag (B, K, X, Y)."""
    B, C, Z, X, Y = v.shape
    ks = torch.arange(k0, k1 + 1, device=v.device)
    zi = torch.round(top).long()[:, None] + ks[None, :, None, None]
    ok = (zi >= 0) & (zi < Z)
    zc = zi.clamp(0, Z - 1)
    g = torch.gather(v, 2, zc[:, None].expand(B, C, -1, X, Y)) * ok[:, None].to(v.dtype)
    return g, ok


class ResBlock2d(nn.Module):
    def __init__(self, c, dilation):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation)
        self.n1 = nn.GroupNorm(8, c)
        self.c2 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation)
        self.n2 = nn.GroupNorm(8, c)

    def forward(self, x):
        y = F.gelu(self.n1(self.c1(x)))
        y = self.n2(self.c2(y))
        return F.gelu(x + y)


def _branch(cin, mid):
    return nn.Sequential(nn.Conv2d(cin, mid, 1), nn.GroupNorm(8, mid), nn.GELU(),
                         *[ResBlock2d(mid, d) for d in (1, 2, 4, 8)])


class HeightfieldHead(nn.Module):
    """Per trace: existence logit m, top offset a and bottom offset b = a + h relative to the unconformity.

    The concatenated backbone features and voxel logits (15 channels) are reduced to 8 channels, gathered on the
    geometry window and on the existence window, stacked along the channel axis (2-D maps) and processed by two
    2-D branches (1x1 conv + GroupNorm + GELU + four dilated residual blocks, dilations 1/2/4/8).
    """

    def __init__(self, cin=15, cred=8, mid=64, mid_m=48, geom_win=GEOM_WIN, exist_win=EXIST_WIN, a_scale=8.0):
        super().__init__()
        self.k0, self.k1 = geom_win
        self.m0, self.m1 = exist_win
        self.a_scale = a_scale
        nk = self.k1 - self.k0 + 1
        nm = self.m1 - self.m0 + 1
        self.red = nn.Conv3d(cin, cred, 1)
        self.geom = _branch(cred * nk + nk, mid)
        self.geom_out = nn.Conv2d(mid, 3, 1)        # channel 1 -> o_a, channel 2 -> o_h (channel 0 unused)
        self.exist = _branch(cred * nm + nm, mid_m)
        self.exist_out = nn.Conv2d(mid_m, 1, 1)
        with torch.no_grad():   # start with sigmoid(m) ~ 0.05, a ~ -4 and h ~ 19 samples
            self.geom_out.weight.mul_(0.1)
            self.geom_out.bias.copy_(torch.tensor([-3.0, 0.0, 2.1]))
            self.exist_out.weight.mul_(0.1)
            self.exist_out.bias.fill_(-3.0)

    def forward(self, feat, top):
        r = self.red(feat)
        g, ok = gather_window(r, top, self.k0, self.k1)
        B, C, K, X, Y = g.shape
        o = self.geom_out(self.geom(torch.cat([g.reshape(B, C * K, X, Y), ok.to(g.dtype)], 1)))
        gm, okm = gather_window(r, top, self.m0, self.m1)
        m = self.exist_out(self.exist(torch.cat([gm.reshape(B, -1, X, Y), okm.to(gm.dtype)], 1)))[:, 0]
        a = -4.0 + self.a_scale * o[:, 1]
        h = 1.0 + 8.0 * F.softplus(o[:, 2])
        return m, a, a + h


def render(m, a, b, top, Z, tau=1.0):
    """Differentiable rendering (B, X, Y) -> q (B, Z, X, Y) = sigmoid(m) * sigmoid((z - t - a)/tau) * sigmoid((t + b - z)/tau)."""
    z = torch.arange(Z, device=m.device, dtype=m.dtype)[None, :, None, None]
    zt = (top + a)[:, None]
    zb = (top + b)[:, None]
    return torch.sigmoid(m)[:, None] * torch.sigmoid((z - zt) / tau) * torch.sigmoid((zb - z) / tau)


class CaveChannelNet(nn.Module):
    """Shared SwinUNETR backbone + voxel head (caves; the channel class supervises the shared features) + heightfield head (channels)."""

    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = HeightfieldHead(cin=12 + 3)
        self._feat = None
        backbone.decoder1.register_forward_hook(lambda mod, inp, out: setattr(self, "_feat", out))   # last decoder stage, 12 channels

    def forward(self, x, top):
        logits = self.backbone(x)
        feat = torch.cat([self._feat.float(), logits.float()], 1)
        self._feat = None
        with torch.autocast(device_type=x.device.type, enabled=False):   # sub-sample offsets: keep the head in fp32
            m, a, b = self.head(feat, top.float())
        return logits, (m, a, b)

    @torch.no_grad()
    def probabilities(self, x, top):
        """Returns cave probability (voxel head) and channel probability (rendered heightfield), each (B, Z, X, Y)."""
        logits, (m, a, b) = self.forward(x, top)
        p = torch.softmax(logits.float(), 1)
        return p[:, 1], render(m, a, b, top.float(), x.shape[2])
