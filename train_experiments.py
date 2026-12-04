import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from dataseta_data import DatasetASlices, read_manifest
from dataseta_experiments import ForegroundBatchSampler, augment_t1_appearance, frequency_augment, pixel_consistency
from hippocampus_model.dataseta_chr import HippocampusCHR
from training_utils import loss_function
from training_utils import capture_random_state, restore_random_state, save_checkpoint
from training_utils import summarize, validation, write_history


class SiteSampler(WeightedRandomSampler):
    def __init__(self, weights, site1, samples):
        super().__init__(weights, samples, replacement=True)
        self.site1 = site1
        self.site1_count = 0

    def __iter__(self):
        self.site1_count = 0
        for index in super().__iter__():
            self.site1_count += int(self.site1[index])
            yield index


def make_loader(dataset, args, train_cases):
    flags = np.asarray(dataset.positive, dtype=bool)
    if not flags.any() or flags.all():
        raise ValueError('Training split requires positive and negative slices')
    if args.experiment == 'E0':
        weights = np.where(flags, 0.5 / flags.sum(), 0.5 / (~flags).sum())
        case_sites = {case['id']: case['site'] for case in train_cases}
        site1 = np.array([case_sites[case_id] == 'site1' for case_id, _ in dataset.slices])
        if args.site1_share is not None:
            for mask, share in ((site1, args.site1_share), (~site1, 1 - args.site1_share)):
                for group in (mask & flags, mask & ~flags):
                    if not group.any():
                        raise ValueError('Site sampling requires positive and negative slices in each site')
                    weights[group] = 0.5 * share / group.sum()
        sampler = SiteSampler(torch.as_tensor(weights), site1, args.samples_per_epoch)
        return DataLoader(dataset, batch_size=args.batch_size, sampler=sampler, num_workers=0)
    batches = ForegroundBatchSampler(flags, args.batch_size, args.samples_per_epoch)
    return DataLoader(dataset, batch_sampler=batches, num_workers=0)


def train_epoch(model, loader, optimizer, args, device):
    model.train()
    totals = {'loss': 0.0, 'supervised': 0.0, 'consistency': 0.0, 'grad_norm': 0.0}
    predictions = torch.zeros(3, device=device, dtype=torch.float64)
    targets = torch.zeros(3, device=device, dtype=torch.float64)
    kl_sums = torch.zeros(2, device=device, dtype=torch.float64)
    samples = 0
    progress = tqdm(loader, desc=f'{args.experiment} training', unit='batch')
    for images, labels in progress:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        consistency = images.new_zeros(())
        if args.t1_dual_view or args.experiment in ('E3', 'E4'):
            clean_logits = model(images)
            clean_loss = loss_function(clean_logits, labels)
            if not torch.isfinite(clean_loss):
                raise RuntimeError('Non-finite clean-view loss; no optimizer update was applied')
            measured = clean_logits.detach().argmax(1)
            teacher = clean_logits.detach()
            (clean_loss * 0.5).backward()
            clean_value = clean_loss.item()
            del clean_loss, clean_logits
            if args.t1_dual_view:
                styled = augment_t1_appearance(images)
            else:
                styled = frequency_augment(images, args.frequency_probability, args.frequency_strength)
            styled_logits = model(styled)
            styled_loss = loss_function(styled_logits, labels)
            pixel_kl = pixel_consistency(teacher, styled_logits)
            consistency = pixel_kl.mean()
            if args.t1_dual_view:
                foreground = labels != 0
                kl_sums[0] += (pixel_kl.detach() * ~foreground).sum(dtype=torch.float64)
                kl_sums[1] += (pixel_kl.detach() * foreground).sum(dtype=torch.float64)
            loss = styled_loss * 0.5 + args.consistency_weight * consistency
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite augmented-view loss; no optimizer update was applied')
            loss.backward()
            supervised_value = (clean_value + styled_loss.item()) * 0.5
            loss_value = supervised_value + args.consistency_weight * consistency.item()
        else:
            if args.t1_appearance:
                images = augment_t1_appearance(images)
            if args.experiment == 'E2':
                images = frequency_augment(images, args.frequency_probability, args.frequency_strength)
            logits = model(images)
            loss = loss_function(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite loss; no optimizer update was applied')
            loss.backward()
            measured = logits.detach().argmax(1)
            loss_value = supervised_value = loss.item()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), math.inf, error_if_nonfinite=True)
        optimizer.step()
        count = images.shape[0]
        samples += count
        totals['loss'] += loss_value * count
        totals['supervised'] += supervised_value * count
        totals['consistency'] += consistency.item() * count
        totals['grad_norm'] += grad_norm.item() * count
        predictions += torch.bincount(measured.reshape(-1), minlength=3)
        targets += torch.bincount(labels.reshape(-1), minlength=3)
        progress.set_postfix(loss=f'{loss_value:.4f}', grad=f'{grad_norm.item():.2f}')
    result = {key: value / samples for key, value in totals.items()}
    if args.t1_dual_view:
        for name, total, pixels in zip(('kl_background', 'kl_foreground'), kl_sums, (targets[0], targets[1:].sum())):
            result[name] = (total / pixels).item() if pixels.item() else None
    for value in (1, 2):
        result[f'prediction_fraction_{value}'] = (predictions[value] / predictions.sum()).item()
        result[f'target_fraction_{value}'] = (targets[value] / targets.sum()).item()
    return result


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', choices=['E0', 'E1', 'E2', 'E3', 'E4'], required=True)
    parser.add_argument('--data', type=Path, default=Path('processed_dataseta_v2'))
    parser.add_argument('--manifest', default='manifest_721.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--source-site', choices=['both', 'site1', 'site2'], default='both')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--samples-per-epoch', type=int, default=4096)
    parser.add_argument('--base-channels', type=int, default=16)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--frequency-probability', type=float, default=0.5)
    parser.add_argument('--frequency-strength', type=float, default=0.08)
    parser.add_argument('--consistency-weight', type=float, default=0.1)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--fine-fusion', action='store_true')
    parser.add_argument('--t1-dual-view', action='store_true',
                        help='Supervise clean and T1 appearance views; weight their KL with --consistency-weight')
    parser.add_argument('--t1-appearance', action='store_true', help='Augment normalized T1 contrast and smooth bias during training')
    parser.add_argument('--directional', action='store_true')
    parser.add_argument('--site1-share', type=float)
    parser.add_argument('--reference', type=Path, help='Mixed E0 baseline best.pt for constrained selection')
    args = parser.parse_args()
    if args.site1_share is not None and not 0 < args.site1_share < 1:
        parser.error('--site1-share must be strictly between zero and one')
    if args.fine_fusion or args.t1_appearance or args.t1_dual_view:
        if args.experiment != 'E0' or args.output is None:
            parser.error('Fine fusion and T1 appearance ablations require --experiment E0 and a separate --output')
    if args.directional or args.site1_share is not None or args.reference:
        if args.experiment != 'E0' or args.source_site != 'both' or args.output is None:
            parser.error('Mixed E0 ablations require --experiment E0 --source-site both and a separate --output')
    if min(args.epochs, args.batch_size, args.samples_per_epoch, args.base_channels) < 1:
        parser.error('Epochs, batch size, sample count and base channels must be positive')
    if args.experiment != 'E0' and args.batch_size < 2:
        parser.error('E1-E4 require batch size >= 2 to retain background examples')
    if args.base_channels % 4 or args.lr <= 0 or not math.isfinite(args.consistency_weight) or args.consistency_weight < 0:
        parser.error('Invalid base channels, learning rate or consistency weight')
    if not 0 <= args.frequency_probability <= 1 or not 0 <= args.frequency_strength <= 0.3:
        parser.error('Frequency probability must be in [0,1] and strength in [0,0.3]')
    if args.output is None:
        args.output = Path('runs') / f'dataseta_{args.experiment.lower()}_{args.source_site}'
    return args


def main():
    args = parse_arguments()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest = read_manifest(args.data, args.manifest)
    manifest_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode('utf-8')).hexdigest()
    selected = [case for case in manifest['cases'] if args.source_site == 'both' or case['site'] == args.source_site]
    train_cases = [case for case in selected if case['split'] == 'train']
    val_cases = [case for case in selected if case['split'] == 'val']
    if not train_cases or not val_cases:
        raise ValueError('Source site must have training and validation cases')
    dataset = DatasetASlices(args.data, train_cases, 256)
    loader = make_loader(dataset, args, train_cases)
    fusion_mode = 'directional' if args.experiment == 'E4' or args.directional else 'csca'
    model = HippocampusCHR(args.base_channels, fusion_mode, args.fine_fusion).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    settings = {'experiment': args.experiment, 'source_site': args.source_site, 'fusion_mode': fusion_mode,
                'manifest_hash': manifest_hash, 'epochs': args.epochs, 'batch_size': args.batch_size,
                'samples_per_epoch': args.samples_per_epoch, 'base_channels': args.base_channels,
                'lr': args.lr, 'seed': args.seed, 'device': device.type,
                'frequency_probability': args.frequency_probability, 'frequency_strength': args.frequency_strength,
                'consistency_weight': args.consistency_weight}
    if args.fine_fusion:
        settings['fine_fusion'] = True
    if args.t1_appearance:
        settings['t1_appearance'] = True
    if args.t1_dual_view:
        settings['t1_dual_view'] = True
    if args.site1_share is not None:
        settings['site1_share'] = args.site1_share
    reference = None
    if args.reference:
        baseline = torch.load(args.reference, map_location='cpu', weights_only=True)
        config = baseline['settings']
        if (config['manifest_hash'] != manifest_hash or config['source_site'] != 'both'
                or config['experiment'] != 'E0' or config['fusion_mode'] != 'csca'
                or config.get('fine_fusion') or config.get('t1_appearance') or config.get('t1_dual_view')
                or config.get('site1_share') is not None):
            raise ValueError('Reference must be a mixed E0 baseline on the same split')
        row = baseline['history'][-1]
        if row['all_dice_mean'] != baseline['best_dice'] or row['site2_hd95_undefined']:
            raise ValueError('Expected the best validation checkpoint with complete site2 HD95')
        reference = {key: row[key] for key in ('epoch', 'site1_dice_mean', 'site2_dice_mean', 'site2_hd95_mean_finite')}
        settings['reference'] = reference
        del baseline
    args.output.mkdir(parents=True, exist_ok=True)
    last = args.output / 'last.pt'
    if not args.resume and (last.exists() or (args.output / 'history.csv').exists()):
        raise FileExistsError(f'Experiment already exists: {args.output}; use --resume or a new --output')
    best, history, start = -1.0, [], 1
    guarded_best = reference['site1_dice_mean'] if reference else -1.0
    if args.resume:
        checkpoint = torch.load(last, map_location='cpu', weights_only=True)
        if checkpoint['settings'] != settings:
            raise ValueError('Resume settings or data manifest differ from checkpoint')
        if checkpoint['epoch'] >= args.epochs:
            raise ValueError('Training has reached the configured total epochs')
        model.load_state_dict(checkpoint['model'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        scheduler.load_state_dict(checkpoint['scheduler'])
        restore_random_state(checkpoint['random_state'])
        best, history, start = checkpoint['best_dice'], checkpoint['history'], checkpoint['epoch'] + 1
        guarded_best = checkpoint.get('guarded_best', guarded_best)
    for epoch in range(start, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]['lr']
        train_scores = train_epoch(model, loader, optimizer, args, device)
        scheduler.step()
        val_scores = summarize(validation(model, args.data, val_cases, device, args.batch_size))
        overall = val_scores['all']
        print(f"{args.experiment} epoch {epoch}: loss={train_scores['loss']:.4f}, "
              f"dice1={overall['dice1']:.4f}, dice2={overall['dice2']:.4f}, "
              f"mean={overall['dice_mean']:.4f}, hd95={overall['hd95_mean_finite']}, "
              f"undefined={overall['hd95_undefined']}", flush=True)
        row = {'epoch': epoch, 'learning_rate': learning_rate, **{f'train_{k}': v for k, v in train_scores.items()}}
        if isinstance(loader.sampler, SiteSampler) and (not history or 'train_site1_fraction' in history[0]):
            row['train_site1_fraction'] = loader.sampler.site1_count / args.samples_per_epoch
        for site, values in val_scores.items():
            row.update({f'{site}_{key}': value for key, value in values.items()})
        history.append(row)
        if reference:
            eligible = (not row['site2_hd95_undefined']
                        and row['site2_dice_mean'] >= reference['site2_dice_mean']
                        and row['site2_hd95_mean_finite'] <= reference['site2_hd95_mean_finite'])
            row['site2_eligible'] = eligible
            print(f"site2 eligible={eligible}, site1 Dice={row['site1_dice_mean']:.5f}", flush=True)
            guarded_improved = eligible and row['site1_dice_mean'] > guarded_best
            if guarded_improved:
                guarded_best = row['site1_dice_mean']
        improved = overall['dice_mean'] > best
        best = max(best, overall['dice_mean'])
        checkpoint = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                      'scheduler': scheduler.state_dict(), 'random_state': capture_random_state(),
                      'settings': settings, 'epoch': epoch, 'best_dice': best, 'history': history}
        if reference:
            checkpoint['guarded_best'] = guarded_best
            if guarded_improved:
                save_checkpoint(checkpoint, args.output / 'best_site1_guarded.pt')
        if improved:
            save_checkpoint(checkpoint, args.output / 'best.pt')
        save_checkpoint(checkpoint, last)
        write_history(args.output / 'history.csv', history)


if __name__ == '__main__':
    main()
