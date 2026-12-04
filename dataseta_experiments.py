"""Components for controlled dataset A ablations."""

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Sampler


class ForegroundBatchSampler(Sampler):
    def __init__(self, positive, batch_size, samples_per_epoch):
        self.positive = torch.as_tensor(np.flatnonzero(positive), dtype=torch.long)
        self.negative = torch.as_tensor(np.flatnonzero(~np.asarray(positive)), dtype=torch.long)
        self.batch_size = batch_size
        self.samples_per_epoch = samples_per_epoch
        if not len(self.positive) or not len(self.negative):
            raise ValueError('Both foreground and background slices are required')

    def __len__(self):
        return math.ceil(self.samples_per_epoch / self.batch_size)

    def __iter__(self):
        remaining = self.samples_per_epoch
        while remaining:
            count = min(self.batch_size, remaining)
            positive = self.positive[torch.randint(len(self.positive), (1,))]
            choices = torch.rand(count - 1) < 0.5
            pool = [int(positive[0])]
            for use_positive in choices:
                items = self.positive if use_positive else self.negative
                pool.append(int(items[torch.randint(len(items), (1,))]))
            order = torch.randperm(count).tolist()
            yield [pool[index] for index in order]
            remaining -= count


def frequency_augment(images, probability=0.5, strength=0.08):
    """Apply one conjugate-symmetric 2D amplitude field to each three-slice sample."""
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(f'Expected [B, 3, H, W], got {tuple(images.shape)}')
    if not 0 <= probability <= 1 or not 0 <= strength <= 0.3:
        raise ValueError('Invalid frequency augmentation probability or strength')
    if probability == 0 or strength == 0:
        return images
    batch, _, height, width = images.shape
    noise = torch.randn(batch, 1, height, width, device=images.device, dtype=torch.float32)
    reflected = torch.roll(torch.flip(noise, (-2, -1)), shifts=(1, 1), dims=(-2, -1))
    noise = (noise + reflected) / math.sqrt(2)
    fy = torch.fft.fftfreq(height, device=images.device).view(1, 1, height, 1)
    fx = torch.fft.fftfreq(width, device=images.device).view(1, 1, 1, width)
    radius = torch.sqrt(fx.square() + fy.square()) / math.sqrt(0.5)
    scale = strength * (0.25 + 0.75 * radius.square())
    multiplier = (1.0 + noise * scale).clamp(0.7, 1.3)
    chosen = (torch.rand(batch, 1, 1, 1, device=images.device) < probability)
    multiplier = torch.where(chosen, multiplier, torch.ones_like(multiplier))
    transformed = torch.fft.ifft2(torch.fft.fft2(images.float()) * multiplier).real
    spatial_mask = (images != 0).any(dim=1, keepdim=True)
    return torch.where(chosen & spatial_mask, transformed.to(images.dtype), images)


def augment_t1_appearance(images: torch.Tensor) -> torch.Tensor:
    """Perturb normalized T1 contrast and smooth intensity variation across a slice triplet."""
    batch = images.shape[0]
    shape = (batch, 1, 1, 1)
    chosen = torch.rand(shape, device=images.device) < 0.5
    gamma = images.new_empty(shape).uniform_(0.85, 1.15)
    coarse = images.new_empty((batch, 1, 4, 4)).uniform_(-0.2, 0.2)
    bias = F.interpolate(coarse, size=images.shape[-2:], mode='bicubic', align_corners=False)
    contrast = images.sign() * images.abs().pow(gamma)
    return torch.where(chosen & (images != 0), contrast + bias, images)


def pixel_consistency(clean_logits, augmented_logits):
    """Distill detached clean predictions to the same-pixel augmented prediction."""
    target = clean_logits.detach().softmax(dim=1)
    log_probability = F.log_softmax(augmented_logits, dim=1)
    return F.kl_div(log_probability, target, reduction='none').sum(dim=1)


def consistency_loss(clean_logits, augmented_logits):
    return pixel_consistency(clean_logits, augmented_logits).mean()
