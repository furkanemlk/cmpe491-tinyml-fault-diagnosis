"""Run isolated CPU workers, preserving every prediction and split."""
import argparse
import datetime
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path)
    parser.add_argument('--out', type=Path, default=Path('runs/first_comparison'))
    parser.add_argument('--seeds', type=int, nargs='+', default=[11, 22, 33])
    parser.add_argument('--samples', type=int, nargs='+', default=[10, 0], help='0 = all target training windows')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--paper-bias-epochs', action='store_true', help='Use 300 for bias-only, as paper; not equal-epoch comparison')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--strategy')
    parser.add_argument('--seed-dir', type=Path)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--sample-count', type=int)
    parser.add_argument('--result', type=Path)
    args = parser.parse_args()
    from bearing_tl.experiment import prepare_seed, run_worker
    import torch
    if args.worker:
        return run_worker(args.seed_dir, args.strategy, args.seed, args.sample_count, args.epochs, args.result)
    if not args.data:
        parser.error('--data is required')
    if args.out.exists():
        parser.error('Output exists. Choose a fresh --out directory to preserve past results.')
    args.out.mkdir(parents=True)
    root = Path(__file__).resolve().parents[1]
    code_hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for folder in ('src', 'scripts') for p in sorted((root / folder).rglob('*.py'))}
    (args.out / 'config.json').write_text(json.dumps({
        'data': str(args.data.resolve()), 'data_sha256': hashlib.sha256(args.data.read_bytes()).hexdigest(),
        'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'seeds': args.seeds, 'samples': args.samples, 'epochs': args.epochs,
        'paper_bias_epochs': args.paper_bias_epochs,
        'python': sys.version, 'torch': torch.__version__, 'platform': platform.platform(),
        'device': 'cpu', 'torch_threads': 1,
        'code_sha256': code_hashes,
        'data_metadata': json.loads(args.data.with_suffix('.json').read_text()),
        'scope': 'Initial reimplementation and heuristic candidate comparison. No novelty or hardware validation claim.'
    }, indent=2))
    strategies = ['none', 'dense_wb', 'conv_wb', 'dense_bias', 'conv_bias', 'random', 'selected']
    for seed in args.seeds:
        seed_dir = args.out / f'seed_{seed}'
        prepare_seed(args.data, seed_dir, seed)
        for samples in args.samples:
            for strategy in strategies:
                epochs = 300 if args.paper_bias_epochs and strategy.endswith('_bias') else args.epochs
                result = seed_dir / f'{strategy}_n{samples}.json'
                subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker',
                                '--seed-dir', str(seed_dir), '--strategy', strategy, '--seed', str(seed),
                                '--sample-count', str(samples), '--epochs', str(epochs), '--result', str(result)], check=True)
    print(f'Completed. Results: {args.out}', flush=True)


if __name__ == '__main__':
    main()
