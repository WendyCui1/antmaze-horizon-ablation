"""Run a single ablation, a whole group, or all four jobs."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys

from horizon import TASK, TRAIN_STEPS, jobs

ALL = jobs('all')


def checkpoints(name, smoke):
    if smoke:
        return [1, 2]
    steps = list(range(100_000, TRAIN_STEPS, 100_000)) + [TRAIN_STEPS]
    if name.startswith('lac'):
        steps.extend([250_000, 350_000])
    return sorted(steps)


def summarize(root, names, smoke):
    rows = []
    for name in names:
        folder = root / name
        if not (folder/'DONE').exists():
            raise RuntimeError(f'Incomplete run: {folder}')
        meta = json.loads((folder/'config.json').read_text())
        if (meta['variant'], meta['seed'], meta['task'], meta['smoke']) != (name, 0, TASK, smoke):
            raise ValueError(f'Unexpected configuration: {folder}')
        groups = defaultdict(dict)
        with (folder/'episodes.csv').open() as f:
            for row in csv.DictReader(f):
                key = (int(row['step']), row['protocol'], int(row['task']))
                episode, hit = int(row['episode']), int(row['success'])
                if episode in groups[key] or hit not in (0, 1):
                    raise ValueError(f'Invalid episode: {row}')
                groups[key][episode] = hit
        for step in checkpoints(name, smoke):
            if not (folder / f'{step}.msgpack').is_file():
                raise RuntimeError(f'Missing {name} checkpoint {step}')
            for protocol in ('standard', 'fixed'):
                count = meta[protocol + '_episodes']
                if not count:
                    continue
                successes = 0
                for task in range(1, 6):
                    records = groups.pop((step, protocol, task), {})
                    if set(records) != set(range(count)):
                        raise ValueError(f'Incomplete {name} {step} {protocol} task {task}')
                    hits = sum(records.values())
                    successes += hits
                    rows.append([name, step, protocol, task, hits, count, 100*hits/count])
                rate = 100*successes/(count*5)
                rows.append([name, step, protocol, 'overall', successes, 5*count, rate])
                print(f'{name} {step} {protocol}: {rate:.2f}%')
        if groups:
            raise ValueError(f'Unexpected evaluation keys: {list(groups)}')
    dest = root / ('summary.csv' if names == ALL else f"summary-{'-'.join(names)}.csv")
    with dest.open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['variant','step','protocol','task','successes','episodes','success_pct'])
        writer.writerows(rows)
    print(dest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment', choices=['all','1','2','3',*ALL], default='all')
    p.add_argument('--dataset-dir', type=Path, default=Path('~/.ogbench/data'))
    p.add_argument('--output', type=Path, default=Path('runs/horizon-1m'))
    p.add_argument('--devices', type=int, default=1)
    p.add_argument('--episodes', type=int, default=15, help='Standard evaluation episodes per goal')
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument('--dry-run', action='store_true')
    modes.add_argument('--summary-only', action='store_true')
    args = p.parse_args()
    if args.episodes < 1 or args.devices < 1 or (8 if args.smoke else 256) % args.devices:
        p.error('Positive episodes and a device count dividing the batch are required.')
    root = args.output.expanduser().resolve() / ('smoke' if args.smoke else 'seed-0')
    path = args.dataset_dir.expanduser().resolve() / (TASK + '.npz')
    names = jobs(args.experiment)
    if args.summary_only:
        return summarize(root, names, args.smoke)
    if not args.dry_run and not path.is_file():
        p.error(f'Expected the OGBench training file at {path}')
    if args.worker:
        from experiment import train
        name, = names
        return train(name, root/name, path, args.smoke, args.devices, args.episodes, checkpoints(name, args.smoke))
    for name in names:
        steps = checkpoints(name, args.smoke)
        print(f'{name} | {TASK} | seed 0 | {steps} | {root/name}', flush=True)
        if args.dry_run:
            continue
        if (root/name).exists():
            p.error(f'Output exists: {root/name}. Use --summary-only or a fresh --output.')
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker',
               '--experiment', name, '--dataset-dir', str(path.parent), '--output', str(args.output),
               '--devices', str(args.devices), '--episodes', str(args.episodes)]
        if args.smoke:
            cmd.append('--smoke')
        subprocess.run(cmd, check=True)
    if not args.dry_run:
        summarize(root, names, args.smoke)


if __name__ == '__main__':
    main()
