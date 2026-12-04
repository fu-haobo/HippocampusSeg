"""Segment a T1 image or a challenge dataset with the released two-model ensemble."""

import argparse
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nibabel as nib
import numpy as np
import torch
from tqdm import tqdm

from dataseta_data import predict_canonical, restore_orientation
from dataseta_preprocessing import normalize_foreground
from hippocampus_model.dataseta_chr import HippocampusCHR


class Ensemble(torch.nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.models = torch.nn.ModuleList()
        for path in weights:
            ck = torch.load(path, map_location='cpu', weights_only=True)
            cfg = ck['settings']
            model = HippocampusCHR(cfg['base_channels'], cfg['fusion_mode'], cfg['fine_fusion'])
            model.load_state_dict(ck['model'])
            self.models.append(model)

    def forward(self, batch):
        flipped = batch.flip(-1)
        views = [(model(batch).softmax(1) + model(flipped).softmax(1).flip(-1)) * 0.5
                 for model in self.models]
        return (views[0] + views[1]) * 0.5


def segment(model, source, destination, device, batch_size):
    original = nib.load(source)
    canonical = nib.as_closest_canonical(original)
    if len(canonical.shape) != 3 or max(canonical.shape[:2]) > 256:
        raise ValueError(f'Expected a 3D T1 with in-plane dimensions <= 256 after reorientation: {source}')
    axes = canonical.affine[:3, :3] / canonical.header.get_zooms()[:3]
    if not np.allclose(axes.T @ axes, np.eye(3), atol=1e-4):
        raise ValueError(f'Unsupported non-orthogonal affine: {source}')
    image, _ = normalize_foreground(canonical.dataobj)
    mask = predict_canonical(model, image.astype(np.float16), 256, device, batch_size)
    restored = restore_orientation(mask, original, canonical)
    header = original.header.copy()
    header.set_data_dtype(np.uint8)
    destination.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(restored, original.affine, header), destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--zip', dest='archive', type=Path)
    parser.add_argument('--batch-size', type=int, default=12)
    parser.add_argument('--device', choices=['cuda', 'cpu'], default=None)
    weights_dir = Path(__file__).resolve().parent / 'weights'
    parser.add_argument('--weights', nargs=2, type=Path,
                        default=[weights_dir / 'seed43.pt', weights_dir / 'seed42.pt'])
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('Batch size must be positive')
    if args.input.is_file():
        if args.archive or not args.output.name.endswith(('.nii.gz', '.nii')):
            parser.error('For single-volume prediction specify a NIfTI output filename')
        jobs = [(args.input, args.output)]
    else:
        jobs = []
        for site in ('site1', 'site2'):
            files = sorted((args.input / site / 'image').glob('*.nii.gz'))
            if not files:
                parser.error(f'No images under {args.input / site / "image"}')
            for source in files:
                if not re.fullmatch(r's[12]_image\d+\.nii\.gz', source.name):
                    parser.error(f'Unexpected challenge filename: {source.name}')
                dest = args.output / site / 'label' / source.name.replace('_image', '_label', 1)
                jobs.append((source, dest))
    if any(dest.exists() for _, dest in jobs) or (args.archive and args.archive.exists()):
        parser.error('Output already exists; choose a fresh destination')
    device = torch.device(args.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    model = Ensemble(args.weights).to(device).eval()
    for source, dest in tqdm(jobs, desc='Segmenting', unit='case', mininterval=5):
        segment(model, source, dest, device, args.batch_size)
    if args.archive:
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        with ZipFile(args.archive, 'x', ZIP_DEFLATED) as archive:
            for _, dest in jobs:
                archive.write(dest, dest.relative_to(args.output).as_posix())


if __name__ == '__main__':
    main()
