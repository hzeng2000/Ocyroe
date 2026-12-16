"""Initialize a GRU conditional head on a DeepSpec DFlash backbone."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from safetensors.torch import load_file, save_file
import torch
from transformers import AutoConfig

from ocyroe.io import digest, write_json
from ocyroe.training.backbone import DominoDraftModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--draft', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--block-size', type=int, default=16)
    parser.add_argument('--seed', type=int, default=20261031)
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    config = AutoConfig.from_pretrained(args.draft, local_files_only=True)
    config.architectures = ['DFlashDraftModel']
    config.block_size = args.block_size
    config.emb_dim = 256
    config.dflash_config = dict(projector_type='domino', mask_token_id=config.mask_token_id,
        shift_label=True, target_layer_ids=config.target_layer_ids,
        pure_draft_prefix_len=1, gru_hidden_dim=1024, emb_dim=256)
    model = DominoDraftModel(config).to(torch.bfloat16)
    # A zero residual projection initially preserves the backbone's logits.
    torch.nn.init.zeros_(model.embed_proj[-1].weight)
    state = load_file(str(args.draft/'model.safetensors'))
    state.pop('embed_tokens.weight', None)
    state.pop('lm_head.weight', None)
    state.update({k: v for k, v in model.state_dict().items()
                  if k.startswith(('prefix_gru.', 'embed_proj.'))})
    model.load_state_dict(state, strict=True)
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output/'model.safetensors.tmp'
    try:
        save_file(model.state_dict(), str(temporary))
        temporary.replace(args.output/'model.safetensors')
    finally:
        temporary.unlink(missing_ok=True)
    config.save_pretrained(args.output)
    write_json(args.output/'initialization.json', dict(source=str(args.draft.resolve()),
        source_hashes={name: digest(args.draft/name) for name in ['config.json', 'model.safetensors']},
        block_size=args.block_size, seed=args.seed))
    print(f'Initialized draft: {args.output}', flush=True)


if __name__ == '__main__':
    main()
