"""Domino-compatible draft weights and independent packed training blocks.

The backbone follows the DFlash/Domino architecture and uses the Qwen3
layers from Transformers. State names match the released Domino checkpoints.
"""

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from transformers.integrations.flex_attention import compile_friendly_flex_attention
from transformers.models.qwen3.modeling_qwen3 import Qwen3MLP, Qwen3RMSNorm, Qwen3RotaryEmbedding, rotate_half


class DraftAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-.5
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads*self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads*self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads*self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads*self.head_dim, config.hidden_size, bias=config.attention_bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(self, hidden, context, rotary, mask):
        batch, queries = hidden.shape[:2]
        length = context.shape[1]+queries
        q = self.q_norm(self.q_proj(hidden).view(batch, queries, -1, self.head_dim)).transpose(1, 2)
        k = torch.cat([self.k_proj(context), self.k_proj(hidden)], dim=1).view(batch, length, -1, self.head_dim)
        v = torch.cat([self.v_proj(context), self.v_proj(hidden)], dim=1).view(batch, length, -1, self.head_dim)
        k, v = self.k_norm(k).transpose(1, 2), v.transpose(1, 2)
        cos, sin = (x.unsqueeze(1) for x in rotary)
        q = q*cos[..., -queries:, :] + rotate_half(q)*sin[..., -queries:, :]
        k = k*cos + rotate_half(k)*sin
        if self.config._attn_implementation == 'flex_attention':
            output = compile_friendly_flex_attention(q, k, v, block_mask=mask, enable_gqa=True,
                scale=self.scaling, kernel_options={'BACKEND': 'TRITON'})
        else:
            output = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                enable_gqa=True, scale=self.scaling)
        return self.o_proj(output.transpose(1, 2).reshape(batch, queries, -1))


class DraftLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self_attn = DraftAttention(config)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden, context, rotary, mask):
        hidden = hidden + self.self_attn(self.input_layernorm(hidden), context, rotary, mask)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class DominoDraftModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        if any(kind != 'full_attention' for kind in config.layer_types):
            raise ValueError('This Domino training backend expects full-attention draft layers')
        draft = config.dflash_config
        self.block_size = config.block_size
        self.mask_token_id = draft['mask_token_id']
        self.shift_label = draft['shift_label']
        self.suffix_start = draft['pure_draft_prefix_len'] + (0 if self.shift_label else 1)
        self.layers = nn.ModuleList([DraftLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(len(draft['target_layer_ids'])*config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.prefix_gru = nn.GRU(config.hidden_size, draft['gru_hidden_dim'], batch_first=True, bias=False)
        self.embed_proj = nn.Sequential(nn.Linear(config.hidden_size+draft['gru_hidden_dim'], draft['emb_dim'], bias=False),
            nn.SiLU(), nn.Linear(draft['emb_dim'], config.vocab_size, bias=False))

    def forward(self, positions, noise, features, mask):
        context = self.hidden_norm(self.fc(features))
        rotary = self.rotary_emb(noise, positions)
        hidden = noise
        for layer in self.layers:
            hidden = layer(hidden, context, rotary, mask)
        return self.norm(hidden)

    def apply_logits_head(self, base_logits, *, hidden_states, prev_token_embeddings):
        batch, blocks = hidden_states.shape[:2]
        inputs = prev_token_embeddings if self.shift_label else prev_token_embeddings[:, :, :-1]
        state = self.prefix_gru(inputs.reshape(batch*blocks, inputs.shape[2], -1))[0]
        state = state.reshape(batch, blocks, inputs.shape[2], -1)
        start = self.suffix_start if self.shift_label else self.suffix_start-1
        features = torch.cat([hidden_states[:, :, self.suffix_start:], state[:, :, start:]], dim=-1)
        return torch.cat([base_logits[:, :, :self.suffix_start],
            base_logits[:, :, self.suffix_start:]+self.embed_proj(features)], dim=2)


def packed_forward(head, embedding, cache):
    ids, anchors = cache['input_ids'][None], cache['anchors'][None]
    batch, length = ids.shape
    blocks, width = anchors.shape[1], head.block_size
    noise_ids = torch.full((batch, blocks, width), head.mask_token_id, dtype=torch.long, device=ids.device)
    noise_ids[:, :, 0] = ids.gather(1, anchors)
    noise = embedding(noise_ids.reshape(batch, -1))
    positions = torch.cat([torch.arange(length, device=ids.device)[None],
        (anchors[:, :, None]+torch.arange(width, device=ids.device)).reshape(batch, -1)], dim=1)

    def visible(b, h, q, kv):
        block = q//width
        safe_block = block.clamp(max=blocks-1)
        anchor = anchors[b, safe_block]
        context = (kv<length)&(kv<anchor)
        scratch = (kv>=length)&((kv-length)//width==block)
        return (context | scratch) & (block<blocks)

    if head.config._attn_implementation == 'flex_attention':
        mask = create_block_mask(visible, B=batch, H=None, Q_LEN=blocks*width,
            KV_LEN=length+blocks*width, device=ids.device)
    else:
        q = torch.arange(blocks*width, device=ids.device)[None, None, :, None]
        kv = torch.arange(length+blocks*width, device=ids.device)[None, None, None, :]
        mask = visible(0, 0, q, kv)
    return head(positions, noise, cache['features'][None], mask)
