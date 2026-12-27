"""Dataset entry scripts with a native sleep execution path."""
import argparse
import json
from pathlib import Path

from .data import digest, inspect_data, relocate_manifest, write
from .protocol import DATASETS, settings


def execute(job):
    if job['dataset'] == 'SLEEP':
        from .sleep_train import run
    else:
        from .train import run
    run(job)


def main(dataset):
    parser = argparse.ArgumentParser(description=f'{dataset}: LBCL main method only')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('describe', help='Display protocol; no data/model loading')
    p = sub.add_parser('prepare', help='Prepare your own historical prefiltered MAT exports')
    p.add_argument('--raw-dir', required=True)
    p.add_argument('--output', required=True)
    p = sub.add_parser('check', help='Verify an externally supplied accepted feature manifest')
    p.add_argument('--data-dir', required=True)
    p = sub.add_parser('run', help='Execute one previously planned job')
    p.add_argument('--job', required=True)
    for name in ('plan', 'train'):
        p = sub.add_parser(name, help='Save one job only' if name == 'plan' else 'Explicitly train one seed')
        p.add_argument('--data-dir', required=True)
        p.add_argument('--model-dir', required=True)
        p.add_argument('--output', required=True)
        p.add_argument('--seed', type=int, choices=range(5), default=0)
    args = parser.parse_args()
    if args.command == 'describe':
        print(json.dumps(dict(dataset=dataset, **DATASETS[dataset], **settings(dataset)), indent=2))
    elif args.command == 'prepare':
        if dataset == 'SLEEP':
            from .sleep_prepare import prepare
        else:
            from .prepare import prepare
        prepare(dataset, args.raw_dir, args.output)
    elif args.command == 'check':
        manifest, _ = inspect_data(args.data_dir, dataset)
        print(json.dumps(dict(state='passed', dataset=dataset, subjects=len(manifest['subjects']))))
    elif args.command == 'run':
        job = json.loads(Path(args.job).read_text(encoding='utf-8'))
        if job.get('dataset') != dataset:
            raise ValueError('Job dataset does not match the entry script')
        if Path(job['output']).exists():
            raise FileExistsError('Output already exists')
        inspect_data(job['data'], dataset)
        execute(job)
    else:
        output = Path(args.output).resolve()
        if output.exists():
            raise FileExistsError('Output already exists; use a new directory')
        model = Path(args.model_dir).resolve()
        if not model.is_dir() or not (model / 'config.json').is_file():
            raise FileNotFoundError('Provide your local Qwen2.5-1.5B-Instruct model directory')
        cfg = json.loads((model / 'config.json').read_text(encoding='utf-8'))
        if cfg.get('model_type') != 'qwen2' or cfg.get('hidden_size') != 1536 or cfg.get('num_hidden_layers') != 28:
            raise ValueError('This main-method release targets the Qwen2.5-1.5B architecture')
        # Relocation rewrites paths only; input subject JSON files and their hashes remain untouched.
        staging = output.parent / (output.name + '_input_manifest')
        if staging.exists():
            raise FileExistsError('Input-manifest staging directory already exists')
        relocate_manifest(args.data_dir, dataset, staging)
        job = dict(settings(dataset), dataset=dataset, seed=args.seed, name=f'{dataset}_LBCL_seed{args.seed}',
                   data=str(staging), data_sha256=digest(staging / 'manifest.json'),
                   backbone=str(model), output=str(output), gate=False)
        job_path = output.parent / (output.name + '_job.json')
        if job_path.exists():
            raise FileExistsError('Job file already exists')
        write(job_path, job)
        if args.command == 'plan':
            print(json.dumps(dict(training_started=False, job=str(job_path)), indent=2))
            return
        execute(job)
