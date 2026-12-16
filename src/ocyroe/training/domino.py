"""Complete-trajectory distillation of the Domino draft backbone and GRU."""

import json
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoConfig

from .backbone import DominoDraftModel, packed_forward
from .chunking import checkpointed_chunk_reduce


class DraftModel(nn.Module):
    def __init__(self, settings):
        super().__init__()
        self.settings = settings
        initial, target = Path(settings['initial_head']), Path(settings['target'])
        config = AutoConfig.from_pretrained(initial, local_files_only=True)
        config._attn_implementation = settings['training_attention']
        self.head = DominoDraftModel(config).to(torch.bfloat16)
        state = load_file(str(initial/'model.safetensors'))
        state = {k.removeprefix('logit_head.') if k.startswith(('logit_head.prefix_gru.', 'logit_head.embed_proj.')) else k: v for k, v in state.items()}
        self.head.load_state_dict(state, strict=True)
        index_path = target/'model.safetensors.index.json'
        if index_path.exists():
            index = json.loads(index_path.read_text())['weight_map']
        else:
            with safe_open(str(target/'model.safetensors'), framework='pt') as stream:
                index = {name: 'model.safetensors' for name in stream.keys()}

        def weight(name):
            with safe_open(str(target/index[name]), framework='pt') as stream:
                return stream.get_tensor(name).to(torch.bfloat16)

        target_config = AutoConfig.from_pretrained(target, local_files_only=True).get_text_config()
        embedding_name = ('model.language_model.embed_tokens.weight'
                          if 'model.language_model.embed_tokens.weight' in index
                          else 'model.embed_tokens.weight')
        self.embedding = nn.Embedding.from_pretrained(weight(embedding_name), freeze=True)
        self.projection = nn.Linear(config.hidden_size, config.vocab_size, bias=False, device='meta')
        self.projection.weight = (self.embedding.weight if target_config.tie_word_embeddings
                                  else nn.Parameter(weight('lm_head.weight'), requires_grad=False))

    def hidden(self, cache):
        hidden = packed_forward(self.head, self.embedding, cache)
        return hidden.reshape(-1, self.settings['block_size'], hidden.shape[-1])

    def logits(self, hidden, previous):
        base = self.projection(hidden)
        final = self.head.apply_logits_head(base[None], hidden_states=hidden[None],
            prev_token_embeddings=self.embedding(previous)[None])[0]
        return base, final

    def objective(self, cache, base_weight=None):
        """Distillation loss; base_weight overrides the fixed auxiliary share lambda / (1 + lambda)."""
        hidden = self.hidden(cache)
        cfg = self.settings
        onehot = cfg.get('supervision', 'soft') == 'onehot'

        def terms(h, prev, teacher_ids, probability, labels, valid):
            base, final = self.logits(h, prev)
            p = probability/probability.sum(-1, keepdim=True).clamp_min(1e-9)
            weights = (cfg['depth_decay'] ** torch.arange(cfg['block_size'], device=h.device))*valid
            log_final, log_base = F.log_softmax(final.float(), -1), F.log_softmax(base.float(), -1)
            ce = -(log_final.gather(-1, teacher_ids)*p).sum(-1)
            entropy = -(p*p.clamp_min(1e-30).log()).sum(-1)
            if onehot:
                target = labels.clamp(min=0).unsqueeze(-1)
                final_loss = -log_final.gather(-1, target).squeeze(-1)
                base_loss = -log_base.gather(-1, target).squeeze(-1)
            else:
                final_loss, base_loss = ce, -(log_base.gather(-1, teacher_ids)*p).sum(-1)
            if base_weight is None:
                loss = (final_loss + cfg['auxiliary_weight']*base_loss)/(1 + cfg['auxiliary_weight'])
            else:
                loss = (1 - base_weight)*final_loss + base_weight*base_loss
            return (loss*weights).sum(), weights.sum(), ((ce-entropy)*weights).sum()

        total = checkpointed_chunk_reduce(terms, hidden, cache['previous_ids'], cache['target_ids'],
            cache['target_probability'], cache['labels'], cache['valid'], chunk_size=cfg['objective_chunk_blocks'])
        return total[0]/total[1].clamp_min(1e-12), dict(weight=float(total[1].detach()),
            kl_sum=float(total[2].detach())), hidden

    def export(self, destination):
        destination = Path(destination)
        destination.mkdir(parents=True, exist_ok=True)
        weights, config = destination/'model.safetensors.tmp', destination/'config.json.tmp'
        try:
            save_file({k: v.detach().cpu().to(torch.bfloat16).contiguous()
                for k, v in self.head.state_dict().items()}, str(weights))
            config.write_bytes((Path(self.settings['initial_head'])/'config.json').read_bytes())
            weights.replace(destination/'model.safetensors')
            config.replace(destination/'config.json')
        finally:
            weights.unlink(missing_ok=True)
            config.unlink(missing_ok=True)


def to_cuda(cache):
    return {k: v.cuda(non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in cache.items()}
