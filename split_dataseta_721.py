import argparse
import json
import random
from pathlib import Path

from dataseta_data import read_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('processed_dataseta_v2'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', default='manifest_721.json')
    args = parser.parse_args()
    output = args.data / args.output
    if output.exists():
        parser.error(f'Output already exists: {output}')
    manifest = read_manifest(args.data)
    cases = manifest['cases']
    if len({case['id'] for case in cases}) != len(cases):
        raise ValueError('Duplicate case IDs in manifest')
    if {case['site'] for case in cases} != {'site1', 'site2'}:
        raise ValueError('Expected both site1 and site2 in manifest')
    for case in cases:
        for folder in ('images', 'labels'):
            path = args.data / folder / f"{case['id']}.npy"
            if not path.is_file():
                raise FileNotFoundError(f'Missing cached data: {path}')
    for site in ('site1', 'site2'):
        selected = sorted((case for case in cases if case['site'] == site), key=lambda case: case['id'])
        random.Random(args.seed).shuffle(selected)
        quotas = [len(selected) * ratio for ratio in (0.7, 0.2, 0.1)]
        counts = [int(value) for value in quotas]
        for index in sorted(range(3), key=lambda i: (-(quotas[i] - counts[i]), i))[:len(selected) - sum(counts)]:
            counts[index] += 1
        start = 0
        for split, count in zip(('train', 'val', 'test'), counts):
            for case in selected[start:start + count]:
                case['split'] = split
            start += count
        print(site, dict(zip(('train', 'val', 'test'), counts)))
    manifest['seed'] = args.seed
    manifest['split_ratio'] = [0.7, 0.2, 0.1]
    output.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(f'Wrote {output}')


if __name__ == '__main__':
    main()
