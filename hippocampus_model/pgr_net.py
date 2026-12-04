# Adapted from CHR-PGRNet. See licenses/CHR-PGRNet-MIT.txt.
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GroupNorm1dPerHead(nn.Module):
    def __init__(self, num_heads: int, channels_per_head: int, eps: float = 1e-5):
        super().__init__()
        self.gn = nn.GroupNorm(
            num_groups=num_heads,
            num_channels=num_heads * channels_per_head,
            eps=eps,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, T, Cph]
        B, H, T, Cph = x.shape
        x = x.permute(0, 1, 3, 2).contiguous().view(B, H * Cph, T)
        x = self.gn(x)
        x = x.view(B, H, Cph, T).permute(0, 1, 3, 2).contiguous()
        return x


def window_partition(x: torch.Tensor, window_size: int):
    # x: [B, C, H, W]
    B, C, H, W = x.shape
    assert H % window_size == 0 and W % window_size == 0, "H/W must be divisible by window_size"
    x = x.view(B, C, H // window_size, window_size, W // window_size, window_size)
    # -> [B, C, nH, Wh, nW, Ww] -> [B*nW, C, Wh, Ww]
    x = x.permute(0, 2, 4, 1, 3, 5).contiguous().view(-1, C, window_size, window_size)
    return x


def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int):
    # windows: [B*nW, C, Wh, Ww]
    BnW, C, Wh, Ww = windows.shape
    nH, nW = H // window_size, W // window_size
    B = BnW // (nH * nW)
    x = windows.view(B, nH, nW, C, Wh, Ww).permute(0, 3, 1, 4, 2, 5).contiguous()
    x = x.view(B, C, H, W)
    return x


def build_swin_attn_mask(H: int, W: int, window_size: int, shift_size: int, device):
    """Swin 的跨窗屏蔽 mask（仅 shift>0 时需要）"""
    if shift_size == 0:
        return None

    img_mask = torch.zeros((1, 1, H, W), device=device)  # [1,1,H,W]
    cnt = 0
    h_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    w_slices = (
        slice(0, -window_size),
        slice(-window_size, -shift_size),
        slice(-shift_size, None),
    )
    for h in h_slices:
        for w in w_slices:
            img_mask[:, :, h, w] = cnt
            cnt += 1

    rolled_mask = torch.roll(img_mask, shifts=(-shift_size, -shift_size), dims=(2, 3))
    mask_windows = window_partition(rolled_mask, window_size)  # [nW,1,Wh,Ww]
    mask_windows = mask_windows.view(-1, window_size * window_size)  # [nW, Tw]
    attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)  # [nW, Tw, Tw]
    attn_mask = attn_mask.ne(0).to(torch.float32)  # 不同标号=1，同标号=0
    return attn_mask.masked_fill(attn_mask > 0, float("-inf"))


class MultiScaleRetention2DWindowed(nn.Module):
    """
    窗口 RetNet（可选 shift），自动右/下 padding 到 window_size 倍数；结束后裁剪回原尺寸。
    """
    def __init__(
        self,
        in_ch: int,
        num_heads: int = 4,
        qk_dim: int = 64,
        window_size: int = 8,
        shift_size: int = 0,
        downsample: int = 2,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        assert in_ch % num_heads == 0, "in_ch must be divisible by num_heads"
        assert 0 <= shift_size < window_size, "shift_size must be in [0, window_size)"
        self.h = num_heads
        self.qk_dim = qk_dim
        self.v_dim = 2 * qk_dim
        self.downsample = downsample
        self.window_size = window_size
        self.shift_size = shift_size

        # token-wise 线性（1×1 Conv1d）
        self.w_q = nn.Conv1d(in_ch, self.h * self.qk_dim, 1, bias=False)
        self.w_k = nn.Conv1d(in_ch, self.h * self.qk_dim, 1, bias=False)
        self.w_v = nn.Conv1d(in_ch, self.h * self.v_dim, 1, bias=False)
        self.w_g = nn.Conv1d(in_ch, in_ch, 1, bias=True)
        self.w_o = nn.Conv1d(self.h * self.v_dim, in_ch, 1, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm_per_head = GroupNorm1dPerHead(num_heads, self.v_dim)

        # 衰减参数（每头）
        i = torch.arange(num_heads, dtype=torch.float32)
        gamma = 1.0 - torch.pow(2.0, -(5.0 + i))
        self.register_buffer("gamma", gamma.view(1, num_heads, 1, 1))
        self.theta = nn.Parameter(torch.linspace(0.0, 0.5, steps=num_heads).view(1, num_heads, 1, 1))

        self.pool = nn.AvgPool2d(downsample, downsample) if downsample > 1 else nn.Identity()
        self.upsample = nn.Upsample(scale_factor=downsample, mode="nearest") if downsample > 1 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        AMP-stable Retention forward.

        The original implementation allowed Q/K matmul and retention
        normalization to run in float16 under CUDA autocast. RetNet here does
        not use a softmax on QK scores; therefore large Q/K activations can
        overflow fp16 (max finite value ~= 65504), producing inf and then
        inf/inf -> NaN during normalization.

        We intentionally create an FP32 "numerical island" for the retention
        core while leaving the surrounding CNN under AMP.
        """
        device_type = x.device.type

        # Disable the outer autocast only for numerically sensitive retention.
        with torch.autocast(device_type=device_type, enabled=False):
            x32 = x.float()
            B, C, H, W = x32.shape

            xd = self.pool(x32)                     # [B,C,h,w]
            h0, w0 = xd.shape[2], xd.shape[3]

            ws = self.window_size
            pad_h = (ws - (h0 % ws)) % ws
            pad_w = (ws - (w0 % ws)) % ws
            if pad_h > 0 or pad_w > 0:
                xd = F.pad(xd, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
            h, w = xd.shape[2], xd.shape[3]

            if self.shift_size > 0:
                x_shift = torch.roll(
                    xd,
                    shifts=(-self.shift_size, -self.shift_size),
                    dims=(2, 3),
                )
            else:
                x_shift = xd

            attn_mask = build_swin_attn_mask(
                h, w, self.window_size, self.shift_size, device=xd.device
            )
            if attn_mask is not None:
                attn_mask = attn_mask.float()

            x_win = window_partition(x_shift, self.window_size)
            Wh = Ww = self.window_size
            Tw = Wh * Ww
            BnW = x_win.shape[0]
            xs = x_win.view(BnW, C, Tw).float()

            # All projections and QK/V computation stay FP32.
            q = self.w_q(xs)
            k = self.w_k(xs)
            v = self.w_v(xs)
            g = torch.sigmoid(self.w_g(xs))
            y = xs * g

            def to_heads(t: torch.Tensor, d: int) -> torch.Tensor:
                return (
                    t.view(BnW, self.h, d, Tw)
                    .permute(0, 1, 3, 2)
                    .contiguous()
                )

            q = to_heads(q, self.qk_dim)
            k = to_heads(k, self.qk_dim)
            v = to_heads(v, self.v_dim)

            scale = 1.0 / float(np.sqrt(self.qk_dim))
            scores = torch.matmul(q, k.transpose(-1, -2)) * scale

            if attn_mask is not None:
                nW = (h // Wh) * (w // Ww)
                expanded = (
                    attn_mask.unsqueeze(0)
                    .repeat(BnW // nW, 1, 1, 1)
                    .unsqueeze(1)
                )
                scores = scores + expanded

            # Retention decay in FP32.
            idx = torch.arange(Tw, device=x32.device, dtype=torch.float32)
            n = idx.view(1, 1, Tw, 1)
            m = idx.view(1, 1, 1, Tw)
            causal = (m <= n).float()
            dist = (n - m).clamp(min=0.0)

            gamma = self.gamma.float()
            D = torch.pow(gamma, dist) * causal
            D = D / torch.clamp(
                D.sum(dim=-1, keepdim=True).sqrt(),
                min=1.0,
            )

            R = scores * D

            # FP32 normalization prevents fp16 inf/inf.
            denom = R.abs().sum(dim=-1, keepdim=True).clamp_min(1.0)
            R = R / denom

            out = torch.matmul(R, v)
            out = self.norm_per_head(out)
            out = (
                out.permute(0, 1, 3, 2)
                .contiguous()
                .view(BnW, self.h * self.v_dim, Tw)
            )

            out = self.w_o(out)
            out = self.dropout(out)
            out = out + y

            if not torch.isfinite(out).all():
                raise FloatingPointError(
                    "Non-finite value inside FP32 RetNet core. "
                    "Check input normalization / checkpoint weights."
                )

            out = out.view(BnW, C, Wh, Ww)
            x_merged = window_reverse(out, self.window_size, h, w)

            if self.shift_size > 0:
                x_merged = torch.roll(
                    x_merged,
                    shifts=(self.shift_size, self.shift_size),
                    dims=(2, 3),
                )

            if pad_h > 0 or pad_w > 0:
                x_merged = x_merged[:, :, :h0, :w0]

            x_merged = self.upsample(x_merged)

        # Keep FP32 output. The next AMP-enabled convolution can cast safely
        # after normalization; this avoids prematurely quantizing RetNet output.
        return x_merged


class ConvINReLU(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, ks: int = 3, stride: int = 1, pad: int = 1, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, ks, stride, pad, bias=False)
        self.norm = nn.InstanceNorm2d(out_ch, affine=True, track_running_stats=False)
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.relu(self.norm(self.conv(x))))


class UNetBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.conv1 = ConvINReLU(in_ch, out_ch, dropout=dropout)
        self.conv2 = ConvINReLU(out_ch, out_ch, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv2(self.conv1(x))
