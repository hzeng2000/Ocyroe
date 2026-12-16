"""Train the draft backbone and GRU on generated target trajectories."""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from common.config import ROOT, load_config
from ocyroe.training.data import initialize
from ocyroe.training.capture import Teacher
from ocyroe.training.fit import train

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--config', type=Path, required=True, help='Target model configuration')
parser.add_argument('--recipe', type=Path, default=ROOT/'ae/configs/training/domino.toml',
    help='Training recipe')
parser.add_argument('--initial-draft', type=Path, required=True, help='Draft checkpoint to initialize training')
parser.add_argument('--trajectories', type=Path, nargs='+', required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--gpu', type=int, required=True)
parser.add_argument('--teacher-url', nargs='+', required=True, help='SGLang capture server URL(s)')
parser.add_argument('--store-address', default='127.0.0.1:50051')
parser.add_argument('--metadata-url', default='http://127.0.0.1:8080/metadata')
parser.add_argument('--stop-after', type=int)
args = parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
args.output.mkdir(parents=True, exist_ok=True)
(args.output/'failure_train.txt').unlink(missing_ok=True)
try:
    cfg = dict(load_config(args.recipe)['training'],
        target=load_config(args.config)['server']['model_path'])
    cfg['initial_head'] = str(args.initial_draft.expanduser().resolve())
    draft = json.loads((args.initial_draft/'config.json').read_text())
    cfg.update(block_size=draft['block_size'],
        target_layers=draft['dflash_config']['target_layer_ids'],
        shift_label=draft['dflash_config']['shift_label'])
    cfg = initialize(args.output, cfg, args.trajectories)
    print('Training trajectories:', cfg['trajectories'], flush=True)
    if (args.output/'draft/complete.json').exists():
        print('Training already complete.', flush=True)
    else:
        with Teacher(cfg, args.teacher_url, args.store_address, args.metadata_url) as teacher:
            train(args.output, teacher, args.stop_after)
except BaseException:
    (args.output/'failure_train.txt').write_text(traceback.format_exc())
    raise
