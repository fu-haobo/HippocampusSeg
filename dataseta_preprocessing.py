"""Image-only intensity preprocessing for dataset A."""

import numpy as np
from skimage.filters import threshold_otsu


def normalize_foreground(image):
    """Normalize using an automatically estimated foreground, preserving the image grid."""
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError('Expected a finite 3D image')
    nonzero = image != 0
    values = image[nonzero]
    if values.size == 0:
        raise ValueError('Image contains no nonzero voxels')
    low, high = np.percentile(values, [0.5, 99.5])
    if high <= low:
        raise ValueError('Image has no usable intensity range')
    image = np.clip(image, low, high)
    sample = image[::2, ::2, ::2]
    threshold = float(threshold_otsu(sample))
    foreground = (image > threshold) & nonzero
    fraction = float(foreground.mean())
    if fraction < 0.02 or fraction > 0.98:
        raise ValueError(f'Unreasonable Otsu foreground fraction: {fraction:.4f}')
    foreground_values = image[foreground]
    mean = float(foreground_values.mean())
    std = float(foreground_values.std())
    if not np.isfinite(std) or std < 1e-8:
        raise ValueError('Foreground intensity variance is too small')
    normalized = np.zeros_like(image, dtype=np.float32)
    normalized[nonzero] = (image[nonzero] - mean) / std
    return normalized, {'threshold': threshold, 'fraction': fraction, 'mean': mean, 'std': std,
                        'clip_low': float(low), 'clip_high': float(high)}
