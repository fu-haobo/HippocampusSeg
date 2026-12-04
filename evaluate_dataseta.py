import argparse
import csv
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

from dataseta_data import binary_scores, predict_canonical, read_manifest, restore_orientation
from hippocampus_model.dataseta_chr import HippocampusCHR
from training_utils import summarize


def fixed_t1_shift(image):
    """Apply a reproducible contrast and intensity gradient across a normalized T1 volume."""
    gain = np.linspace(-0.15, 0.15, image.shape[0], dtype=np.float32)[:, None]
    shifted = np.empty(image.shape, dtype=np.float32)
    for z in range(image.shape[2]):
        plane = np.asarray(image[:, :, z], dtype=np.float32)
        contrast = np.copysign(np.abs(plane) ** 1.15, plane)
        shifted[:, :, z] = np.where(plane != 0, contrast + gain, 0)
    return shifted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('processed_dataseta'))
    parser.add_argument('--manifest', default='manifest.json')
    parser.add_argument('--checkpoint', type=Path, default=Path('runs/dataseta_chr/best.pt'))
    parser.add_argument('--split', choices=['val', 'test', 'target_test'], default='test')
    parser.add_argument('--site', choices=['site1', 'site2'], help='Evaluate only this site within the selected split')
    parser.add_argument('--output', type=Path, default=Path('predictions/dataseta_chr'))
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--fixed-t1-shift', action='store_true',
                        help='Validate under a fixed contrast and smooth intensity shift')
    args = parser.parse_args()
    if args.fixed_t1_shift and args.split != 'val':
        parser.error('--fixed-t1-shift is a validation diagnostic; use --split val')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    settings = checkpoint['settings']
    model = HippocampusCHR(settings['base_channels'], settings.get('fusion_mode', 'csca'),
                           settings.get('fine_fusion', False)).to(device)
    model.load_state_dict(checkpoint['model'])
    manifest = read_manifest(args.data, args.manifest)
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode('utf-8')).hexdigest()
    if manifest_hash != checkpoint['settings']['manifest_hash']:
        parser.error('Dataset manifest differs from the checkpoint; select the matching data')
    source_site = settings.get('source_site', 'both')
    if args.split == 'target_test':
        if source_site == 'both':
            parser.error('target_test requires a model trained on one source site')
        cases = [case for case in manifest['cases'] if case['split'] == 'test' and case['site'] != source_site]
    else:
        cases = [case for case in manifest['cases'] if case['split'] == args.split
                 and (source_site == 'both' or case['site'] == source_site)]
    if args.site:
        cases = [case for case in cases if case['site'] == args.site]
    if not cases:
        parser.error('Selected split has no cases')
    output = args.output / args.split
    if args.fixed_t1_shift:
        output = output / 'fixed_t1_shift'
    if args.site:
        output = output / args.site
    output.mkdir(parents=True, exist_ok=True)
    rows, scores = [], []
    for case in tqdm(cases, desc=f'Evaluating {args.split}', unit='case'):
        image = np.load(args.data / 'images' / f"{case['id']}.npy", mmap_mode='r')
        if args.fixed_t1_shift:
            image = fixed_t1_shift(image)
        label = np.load(args.data / 'labels' / f"{case['id']}.npy", mmap_mode='r')
        pred = predict_canonical(model, image, 256, device, args.batch_size)
        values = [binary_scores(pred == cls, label == cls, case['spacing']) for cls in (1, 2)]
        rows.append({'case': case['id'], 'site': case['site'], 'dice1': values[0][0], 'dice2': values[1][0],
                     'hd95_1_mm': values[0][1], 'hd95_2_mm': values[1][1]})
        scores.append({'site': case['site'], 'dice': [v[0] for v in values], 'hd95': [v[1] for v in values]})
        original = nib.load(case['image'])
        canonical = nib.as_closest_canonical(original)
        restored = restore_orientation(pred, original, canonical)
        header = original.header.copy()
        header.set_data_dtype(np.uint8)
        nib.save(nib.Nifti1Image(restored, original.affine, header), str(output / f"{case['id']}.nii.gz"))
    with (output / 'metrics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for site, values in summarize(scores).items():
        print(site, values)


if __name__ == '__main__':
    main()
