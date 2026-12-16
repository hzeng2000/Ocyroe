"""Prepare a named dataset or the draft-training prompt mixture."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common.config import ROOT, load_config
from data.agents import prepare_swe
from data.benchmarks import SOURCES, prepare_benchmark
from data.training import prepare_training

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--cache', type=Path, required=True)
sub = parser.add_subparsers(dest='action', required=True)
for dataset in SOURCES:
    sub.add_parser(dataset)
sub.add_parser('swe-bench')
train = sub.add_parser('training')
train.add_argument('--recipe', type=Path, default=ROOT / 'ae/configs/training/sources.toml')
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=True)
if args.action in SOURCES:
    rows = prepare_benchmark(args.output, args.cache, args.action)
elif args.action == 'swe-bench':
    rows = prepare_swe(args.output, args.cache)
else:
    settings = load_config(args.recipe)['preparation']
    rows = prepare_training(args.output, args.cache, settings)
print(f'Prepared {args.action}: {len(rows)} records in {args.output}')
