"""Compare a dataset B submission to the released 1202-2 segmentation digest."""

import argparse
import gzip
import hashlib
from zipfile import ZipFile

import nibabel as nib
import numpy as np


EXPECTED = '79415bbb01a51679901f0d579c66c385fbf5f8b1b9c705354f44bc0e0959f83d'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    args = parser.parse_args()
    digest = hashlib.sha256()
    with ZipFile(args.archive) as archive:
        names = sorted(n for n in archive.namelist() if not n.endswith('/'))
        for name in names:
            image = nib.Nifti1Image.from_bytes(gzip.decompress(archive.read(name)))
            if image.get_data_dtype() != np.uint8:
                parser.error(f'Expected uint8 labels: {name}')
            digest.update(name.encode() + b'\0')
            digest.update(np.asarray(image.shape, dtype='<i8').tobytes())
            digest.update(image.affine.astype('<f8').tobytes())
            digest.update(np.asarray(image.dataobj, dtype=np.uint8).tobytes())
    print(f'{len(names)} masks, SHA-256 {digest.hexdigest()}')
    if digest.hexdigest() != EXPECTED:
        raise SystemExit('Mismatch with submission 1202-2')
    print('Match: filenames, shapes, affines and all label voxels')


if __name__ == '__main__':
    main()
