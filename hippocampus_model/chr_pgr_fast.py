# Adapted from CHR-PGRNet. See licenses/CHR-PGRNet-MIT.txt.
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossSliceContextAggregation(nn.Module):
    def __init__(self, channels: int, heads: int = 4, pool_factor: int = 2):
        super().__init__()
        assert channels % heads == 0
        self.pool_factor = max(int(pool_factor), 1)
        self.norm_q = nn.LayerNorm(channels)
        self.norm_kv = nn.LayerNorm(channels)
        self.attn_prev = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.attn_next = nn.MultiheadAttention(channels, heads, batch_first=True)

        self.fuse = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.InstanceNorm2d(channels, affine=True),
            nn.GELU(),
        )
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, max(channels // 4, 16), 1),
            nn.GELU(),
            nn.Conv2d(max(channels // 4, 16), 1, 1),
            nn.Sigmoid(),
        )
        self.gamma = nn.Parameter(torch.tensor(0.0))

    def _tokens(self, x):
        if self.pool_factor > 1:
            x = F.avg_pool2d(x, self.pool_factor, self.pool_factor)
        B,C,H,W = x.shape
        return x.flatten(2).transpose(1,2), (H,W)

    def forward(self, f_prev, f_cur, f_next):
        q, (h,w) = self._tokens(f_cur)
        p, _ = self._tokens(f_prev)
        n, _ = self._tokens(f_next)

        q = self.norm_q(q)
        p = self.norm_kv(p)
        n = self.norm_kv(n)

        ap, _ = self.attn_prev(q, p, p, need_weights=False)
        an, _ = self.attn_next(q, n, n, need_weights=False)
        ctx = 0.5 * (ap + an)
        ctx = ctx.transpose(1,2).reshape(f_cur.shape[0], f_cur.shape[1], h, w)

        if self.pool_factor > 1:
            ctx = F.interpolate(ctx, size=f_cur.shape[-2:], mode="bilinear", align_corners=False)

        ctx = self.fuse(torch.cat([f_cur, ctx], dim=1))
        g = self.gate(torch.cat([f_cur, ctx], dim=1))
        return f_cur + torch.tanh(self.gamma) * g * ctx
