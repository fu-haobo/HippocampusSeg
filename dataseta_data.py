"""Data handling for full-brain, single-modality dataset A."""

import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import Dataset


def normalize_image(image):
    image = np.asarray(image, dtype=np.float32)
    if image.ndim != 3 or not np.isfinite(image).all():
        raise ValueError('Expected finite 3D T1 image')
    values = image[image != 0]
    if values.size == 0:
        raise ValueError('T1 image has no nonzero voxels')
    low, high = np.percentile(values, [0.5, 99.5])
    clipped = np.clip(values, low, high)
    result = np.zeros_like(image)
    result[image != 0] = (clipped - clipped.mean()) / max(float(clipped.std()), 1e-8)
    return result


def canonical_image(path):
    image = nib.load(str(path))
    canonical = nib.as_closest_canonical(image)
    spacing = np.asarray(canonical.header.get_zooms()[:3], dtype=np.float64)
    directions = canonical.affine[:3, :3] / spacing
    if not np.allclose(directions.T @ directions, np.eye(3), atol=1e-4):
        raise ValueError(f'Non-orthogonal affine not supported: {path}')
    return image, canonical, normalize_image(canonical.dataobj)


def padding(shape, size):
    if len(shape) != 2 or max(shape) > size:
        raise ValueError(f'In-plane shape {shape} exceeds size {size}')
    return tuple(((size - n) // 2, size - n - (size - n) // 2) for n in shape)


def make_slice(image, index, size):
    indices = np.clip([index - 1, index, index + 1], 0, image.shape[2] - 1)
    channels = np.asarray(image[:, :, indices], dtype=np.float32).transpose(2, 0, 1)
    pad = padding(image.shape[:2], size)
    return torch.from_numpy(np.pad(channels, ((0, 0), *pad)).copy())


class DatasetASlices(Dataset):
    def __init__(self, root, entries, size):
        self.root = Path(root)
        self.size = size
        self.slices = []
        self.positive = []
        for entry in entries:
            positive = set(entry['positive_slices'])
            for index in range(entry['shape'][2]):
                self.slices.append((entry['id'], index))
                self.positive.append(index in positive)

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, index):
        case, z = self.slices[index]
        image = np.load(self.root / 'images' / f'{case}.npy', mmap_mode='r')
        label = np.load(self.root / 'labels' / f'{case}.npy', mmap_mode='r')
        x = make_slice(image, z, self.size)
        pad = padding(label.shape[:2], self.size)
        y = torch.from_numpy(np.pad(np.asarray(label[:, :, z], dtype=np.int64), pad))
        if torch.rand(()) < 0.5:
            x = x.flip(-1)  # RAS anterior-posterior axis; preserves left/right identities.
            y = y.flip(-1)
        return x, y


def predict_canonical(model, image, size, device, batch_size, flip_ap=False):
    model.eval()
    result = np.zeros(image.shape, dtype=np.uint8)
    pad = padding(image.shape[:2], size)
    height, width = image.shape[:2]
    with torch.no_grad():
        for start in range(0, image.shape[2], batch_size):
            stop = min(start + batch_size, image.shape[2])
            batch = torch.stack([make_slice(image, z, size) for z in range(start, stop)]).to(device)
            scores = model(batch)
            if flip_ap:
                flipped = model(batch.flip(-1)).softmax(1).flip(-1)
                scores = (scores.softmax(1) + flipped) * 0.5
            scores = scores[:, :, pad[0][0]:pad[0][0] + height, pad[1][0]:pad[1][0] + width]
            result[:, :, start:stop] = scores.argmax(1).cpu().numpy().transpose(1, 2, 0)
    return result


def restore_orientation(prediction, original, canonical):
    source = nib.orientations.io_orientation(canonical.affine)
    target = nib.orientations.io_orientation(original.affine)
    restored = nib.orientations.apply_orientation(prediction, nib.orientations.ornt_transform(source, target))
    if restored.shape != original.shape:
        raise ValueError('Restored prediction does not match original shape')
    return restored.astype(np.uint8)


def binary_scores(prediction, target, spacing):
    pred, truth = prediction.astype(bool), target.astype(bool)
    denom = int(pred.sum()) + int(truth.sum())
    dice = float(2 * (pred & truth).sum() / denom) if denom else 1.0
    if not pred.any() and not truth.any():
        return dice, 0.0
    if not pred.any() or not truth.any():
        return dice, None
    bounds = ndimage.find_objects(pred | truth)[0]
    bounds = tuple(slice(max(item.start - 1, 0), min(item.stop + 1, length))
                   for item, length in zip(bounds, pred.shape))
    pred = pred[bounds]
    truth = truth[bounds]
    structure = ndimage.generate_binary_structure(3, 1)
    pred_surface = pred ^ ndimage.binary_erosion(pred, structure=structure, border_value=0)
    truth_surface = truth ^ ndimage.binary_erosion(truth, structure=structure, border_value=0)
    dist_truth = ndimage.distance_transform_edt(~truth_surface, sampling=spacing)
    pred_distances = dist_truth[pred_surface]
    del dist_truth
    dist_pred = ndimage.distance_transform_edt(~pred_surface, sampling=spacing)
    distances = np.concatenate((pred_distances, dist_pred[truth_surface]))
    return dice, float(np.percentile(distances, 95))


def read_manifest(root, name='manifest.json'):
    return json.loads((Path(root) / name).read_text(encoding='utf-8'))
