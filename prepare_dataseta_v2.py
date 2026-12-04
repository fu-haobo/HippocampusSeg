import argparse
import hashlib
import json
import shutil
from pathlib import Path

import nibabel as nib
import numpy as np
from tqdm import tqdm

from dataseta_data import read_manifest
from dataseta_preprocessing import normalize_foreground


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, default=Path('processed_dataseta'))
    parser.add_argument('--output', type=Path, default=Path('processed_dataseta_v2'))
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error('Source and output must be different directories')
    if args.output.exists() and any(args.output.iterdir()):
        parser.error('Output directory is not empty; choose another --output')
    manifest = read_manifest(args.source)
    source_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode('utf-8')).hexdigest()
    for folder in ('images', 'labels'):
        (args.output / folder).mkdir(parents=True, exist_ok=True)
    cases = []
    for entry in tqdm(manifest['cases'], desc='Foreground normalization', unit='case'):
        case = dict(entry)
        image_path = Path(case['image'])
        original = nib.load(str(image_path))
        canonical = nib.as_closest_canonical(original)
        normalized, stats = normalize_foreground(canonical.dataobj)
        if list(normalized.shape) != case['shape']:
            raise ValueError(f"Image shape differs from source manifest: {case['id']}")
        label_path = args.source / 'labels' / f"{case['id']}.npy"
        label = np.load(label_path, mmap_mode='r')
        if label.shape != normalized.shape:
            raise ValueError(f"Label shape differs from image: {case['id']}")
        np.save(args.output / 'images' / f"{case['id']}.npy", normalized.astype(np.float16))
        shutil.copyfile(label_path, args.output / 'labels' / label_path.name)
        case['normalization'] = stats
        cases.append(case)
    result = {'seed': manifest['seed'], 'preprocessing': 'otsu_foreground_stats_v2',
              'source_manifest_sha256': source_hash, 'cases': cases}
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Prepared {len(cases)} cases; original train/val/test assignments retained.')


if __name__ == '__main__':
    main()
