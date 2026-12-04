import argparse
import json
import random
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm

from dataseta_data import canonical_image


def site_cases(root, site):
    site_root = root / site
    images = {p.name.replace('_image', '_label', 1): p for p in (site_root / 'image').glob('*.nii.gz')}
    labels = {p.name: p for p in (site_root / 'label').glob('*.nii.gz')}
    if not images or images.keys() != labels.keys():
        raise ValueError(f'Image/label filenames do not match for {site}')
    return [(images[name], labels[name]) for name in sorted(labels)]


def prepare_case(image_path, label_path, site, split, root):
    image, canonical, normalized = canonical_image(image_path)
    label = nib.load(str(label_path))
    if label.shape != image.shape or not np.allclose(label.affine, image.affine, atol=1e-4):
        raise ValueError(f'Image/label geometry mismatch: {image_path}')
    canonical_label = nib.as_closest_canonical(label)
    values = np.asarray(canonical_label.dataobj)
    if not np.isin(values, [0, 1, 2]).all() or not (values == 1).any() or not (values == 2).any():
        raise ValueError(f'Unexpected or missing labels: {label_path}')
    if max(normalized.shape[:2]) > 256:
        raise ValueError(f'Image exceeds 256 pixels in-plane: {image_path}')
    case_id = image_path.name.removesuffix('.nii.gz')
    np.save(root / 'images' / f'{case_id}.npy', normalized.astype(np.float16))
    np.save(root / 'labels' / f'{case_id}.npy', values.astype(np.uint8))
    return {'id': case_id, 'site': site, 'split': split, 'image': str(image_path.resolve()),
            'label': str(label_path.resolve()), 'shape': list(normalized.shape),
            'spacing': list(map(float, canonical.header.get_zooms()[:3])),
            'positive_slices': np.flatnonzero((values > 0).any(axis=(0, 1))).tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('hippo-datasetA'))
    parser.add_argument('--output', type=Path, default=Path('processed_dataseta'))
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if (args.output / 'manifest.json').exists():
        parser.error('Output already exists; choose a new --output to avoid overwriting')
    for name in ('images', 'labels'):
        (args.output / name).mkdir(parents=True, exist_ok=True)
    cases = []
    for site in ('site1', 'site2'):
        pairs = site_cases(args.data, site)
        random.Random(args.seed).shuffle(pairs)
        train_end = int(len(pairs) * 0.8)
        val_end = int(len(pairs) * 0.9)
        for index, (image, label) in enumerate(tqdm(pairs, desc=site, unit='case')):
            split = 'train' if index < train_end else 'val' if index < val_end else 'test'
            cases.append(prepare_case(image, label, site, split, args.output))
    manifest = {'seed': args.seed, 'cases': cases}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    for site in ('site1', 'site2'):
        print(site, {s: sum(c['split'] == s and c['site'] == site for c in cases)
                     for s in ('train', 'val', 'test')})


if __name__ == '__main__':
    main()
