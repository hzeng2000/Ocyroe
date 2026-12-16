"""Expose a DeepSpec DFlash backbone for SGLang tree verification."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    source = args.draft.resolve()
    if args.output.resolve() == source:
        raise ValueError('Output must differ from the source checkpoint directory')
    assert (source / 'model.safetensors').is_file(), 'Source model.safetensors is missing'
    config = json.loads((source / 'config.json').read_text())
    config['architectures'] = ['DFlashDraftModel']
    config['sample_from_anchor'] = True
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    weights = args.output / 'model.safetensors'
    weights.unlink(missing_ok=True)
    weights.symlink_to(source / 'model.safetensors')


if __name__ == '__main__':
    main()
