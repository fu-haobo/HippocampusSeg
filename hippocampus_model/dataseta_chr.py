"""Single-modality CHR-PGRNet backbone without tumor-specific ROI components."""

import torch
import torch.nn as nn

from .chr_pgr_fast import CrossSliceContextAggregation
from .pgr_net import MultiScaleRetention2DWindowed, UNetBlock


class DirectionalCSCA(CrossSliceContextAggregation):
    def __init__(self, channels, heads=4, pool_factor=4):
        super().__init__(channels, heads, pool_factor)
        hidden = max(channels // 4, 16)
        self.direction_gate = nn.Sequential(
            nn.Conv2d(channels * 2, hidden, 1),
            nn.GELU(),
            nn.Conv2d(hidden, 1, 1),
        )
        nn.init.zeros_(self.direction_gate[-1].weight)
        nn.init.zeros_(self.direction_gate[-1].bias)

    def forward(self, previous, center, following):
        query, (height, width) = self._tokens(center)
        prev_tokens, _ = self._tokens(previous)
        next_tokens, _ = self._tokens(following)
        query = self.norm_q(query)
        prev_tokens = self.norm_kv(prev_tokens)
        next_tokens = self.norm_kv(next_tokens)
        prev_context, _ = self.attn_prev(query, prev_tokens, prev_tokens, need_weights=False)
        next_context, _ = self.attn_next(query, next_tokens, next_tokens, need_weights=False)
        prev_context = prev_context.transpose(1, 2).reshape(center.shape[0], center.shape[1], height, width)
        next_context = next_context.transpose(1, 2).reshape(center.shape[0], center.shape[1], height, width)
        if self.pool_factor > 1:
            prev_context = nn.functional.interpolate(prev_context, size=center.shape[-2:], mode='bilinear',
                                                     align_corners=False)
            next_context = nn.functional.interpolate(next_context, size=center.shape[-2:], mode='bilinear',
                                                     align_corners=False)
        prev_gate = torch.sigmoid(self.direction_gate(torch.cat((center, torch.abs(center - previous)), dim=1)))
        next_gate = torch.sigmoid(self.direction_gate(torch.cat((center, torch.abs(center - following)), dim=1)))
        context = prev_gate * prev_context + next_gate * next_context
        context = self.fuse(torch.cat((center, context), dim=1))
        gate = self.gate(torch.cat((center, context), dim=1))
        return center + torch.tanh(self.gamma) * gate * context


class HippocampusCHR(nn.Module):
    def __init__(self, base_channels=16, fusion_mode='csca', fine_fusion=False):
        super().__init__()
        c = base_channels
        self.enc1 = UNetBlock(1, c, 0.0)
        self.enc2 = UNetBlock(c, c * 2, 0.0)
        self.enc3 = UNetBlock(c * 2, c * 4, 0.0)
        self.enc4 = UNetBlock(c * 4, c * 8, 0.0)
        self.bottleneck = UNetBlock(c * 8, c * 16, 0.0)
        self.pool = nn.MaxPool2d(2)
        if fusion_mode not in ('csca', 'directional'):
            raise ValueError(f'Unknown fusion mode: {fusion_mode}')
        fusion = CrossSliceContextAggregation if fusion_mode == 'csca' else DirectionalCSCA
        self.csca = fusion(c * 4, heads=4, pool_factor=4)
        self.ret_bott = MultiScaleRetention2DWindowed(c * 16, 4, 64, window_size=8,
                                                     shift_size=0, downsample=1, dropout=0.0)
        self.up4 = nn.ConvTranspose2d(c * 16, c * 8, 2, 2)
        self.dec4 = UNetBlock(c * 16, c * 8, 0.0)
        self.up3 = nn.ConvTranspose2d(c * 8, c * 4, 2, 2)
        self.dec3 = UNetBlock(c * 8, c * 4, 0.0)
        self.up2 = nn.ConvTranspose2d(c * 4, c * 2, 2, 2)
        self.dec2 = UNetBlock(c * 4, c * 2, 0.0)
        self.up1 = nn.ConvTranspose2d(c * 2, c, 2, 2)
        self.dec1 = UNetBlock(c * 2, c, 0.0)
        self.head = nn.Conv2d(c, 3, 1)
        self.fine_fusion = None
        if fine_fusion:
            self.fine_fusion = nn.Sequential(
                nn.Conv2d(6 * c, 2 * c, 1, bias=False),
                nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c),
                nn.GELU()
            )
            self.fine_gain = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or any(v % 16 for v in x.shape[-2:]):
            raise ValueError(f'Expected [B, 3, H, W] with H and W divisible by 16, got {tuple(x.shape)}')
        batch = x.shape[0]
        frames = torch.cat(x.split(1, dim=1), dim=0)
        first = self.enc1(frames)
        second = self.enc2(self.pool(first))
        third = self.enc3(self.pool(second))
        previous, center, following = third.split(batch, dim=0)
        fused = self.csca(previous, center, following)
        fourth = self.enc4(self.pool(fused))
        bottleneck = self.bottleneck(self.pool(fourth))
        bottleneck = bottleneck + self.ret_bott(bottleneck).to(bottleneck.dtype)
        decoded = self.dec4(torch.cat((self.up4(bottleneck), fourth), dim=1))
        decoded = self.dec3(torch.cat((self.up3(decoded), fused), dim=1))
        prev2, center2, next2 = second.split(batch, dim=0)
        if self.fine_fusion is not None:
            detail = self.fine_fusion(torch.cat((prev2, center2, next2), dim=1))
            center2 = center2 + self.fine_gain.tanh() * detail
        decoded = self.dec2(torch.cat((self.up2(decoded), center2), dim=1))
        decoded = self.dec1(torch.cat((self.up1(decoded), first.split(batch, dim=0)[1]), dim=1))
        return self.head(decoded)
