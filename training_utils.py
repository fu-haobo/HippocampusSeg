import csv
import random

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from dataseta_data import binary_scores, predict_canonical


def loss_function(logits, target):
    ce = F.cross_entropy(logits, target)
    prob = logits.softmax(dim=1)[:, 1:]
    truth = F.one_hot(target, 3).permute(0, 3, 1, 2)[:, 1:].float()
    intersection = (prob * truth).sum((0, 2, 3))
    dice = (2 * intersection + 1e-5) / (prob.sum((0, 2, 3)) + truth.sum((0, 2, 3)) + 1e-5)
    return ce + 1 - dice.mean()


def capture_random_state():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [state[0], state[1].tolist(), *state[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_random_state(state):
    random.setstate(state['python'])
    numpy_state = state['numpy']
    np.random.set_state((numpy_state[0], np.array(numpy_state[1], dtype=np.uint32), *numpy_state[2:]))
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('CUDA devices differ from the saved training run')
        torch.cuda.set_rng_state_all([item.cpu() for item in state['cuda']])


def save_checkpoint(checkpoint, path):
    temporary = path.with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def validation(model, root, cases, device, batch_size):
    rows = []
    for case in tqdm(cases, desc='Validation', unit='case'):
        image = np.load(root / 'images' / f"{case['id']}.npy", mmap_mode='r')
        label = np.load(root / 'labels' / f"{case['id']}.npy", mmap_mode='r')
        prediction = predict_canonical(model, image, 256, device, batch_size)
        scores = [binary_scores(prediction == value, label == value, case['spacing']) for value in (1, 2)]
        rows.append({'site': case['site'], 'dice': [v[0] for v in scores], 'hd95': [v[1] for v in scores]})
    return rows


def summarize(rows):
    result = {}
    for site in ('all', 'site1', 'site2'):
        group = [row for row in rows if site == 'all' or row['site'] == site]
        if not group:
            continue
        dice = np.asarray([row['dice'] for row in group])
        hd = [value for row in group for value in row['hd95'] if value is not None]
        missing = sum(value is None for row in group for value in row['hd95'])
        result[site] = {'count': len(group), 'dice1': float(dice[:, 0].mean()),
                        'dice2': float(dice[:, 1].mean()), 'dice_mean': float(dice.mean()),
                        'hd95_mean_finite': float(np.mean(hd)) if hd else None, 'hd95_undefined': missing}
    return result


def write_history(path, history):
    temp = path.with_suffix('.tmp')
    with temp.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    temp.replace(path)
