"""Measure proposal and selection losses on a fixed draft candidate pool."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from ocyroe.io import read_jsonl, write_json
from ocyroe.training.data import trajectory
from ocyroe.training.domino import DraftModel
from dominotree_sglang.tree.frontier import FrontierTreeBuilder


def prefix_cache(cache, length):
    return DynamicCache((layer.keys[:, :, :length], layer.values[:, :, :length])
                        for layer in cache.layers)


def path_coverage(tokens, parents, reference, selected):
    node, covered = 0, []
    for token in reference:
        node = next((i for i in selected if parents[i] == node and tokens[i] == token), -2)
        covered.append(int(node >= 0))
    return covered


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision('highest')
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((Path(args.training)/'protocol.json').read_text())
    cfg.update(initial_head=args.draft or cfg['initial_head'], training_attention='sdpa')
    draft = DraftModel(cfg).cuda().eval()
    target = AutoModelForCausalLM.from_pretrained(cfg['target'], dtype=torch.bfloat16,
        attn_implementation='sdpa', local_files_only=True).cuda().eval()
    projection = target.lm_head.weight.float()

    def target_logits(states):
        return torch.nn.functional.linear(states.float(), projection)
    start = 0 if draft.head.shift_label else 1
    depth = cfg['block_size']-start
    builder = FrontierTreeBuilder(draft=draft.head, embed_tokens=draft.embedding,
        k_draft=depth, prefix_len=1, node_topk=8, corr_topm=64,
        budget=args.pool, width=args.budget, max_depth=depth,
        mask_token_id=draft.head.mask_token_id, device='cuda')
    index_path = Path(args.training)/'validation.jsonl'
    indexed = enumerate(read_jsonl(index_path))
    eligible = [(i, row) for i, row in indexed if row['tokens']-row['prompt_tokens'] >= depth + args.anchors]
    chosen = random.Random(args.seed).sample(eligible, args.trajectories)
    manifest = dict(vars(args), target=cfg['target'], draft=cfg['initial_head'],
        index_sha256=hashlib.sha256(index_path.read_bytes()).hexdigest(),
        eligible_trajectories=len(eligible), max_depth=depth, node_topk=8, corr_topm=64,
        frontier_width=args.budget, temperature=1.0, top_p=1.0,
        target_dtype='bfloat16', probability_projection_dtype='float32',
        builder_environment={key: value for key, value in os.environ.items() if key.startswith('DOMINOTREE_')},
        coverage='Sum of target path probabilities at each depth; root excluded.',
        selection='Top cumulative path probability, with ancestors included.',
        token_pruning='Target top-1 token at each reference-path position; base draft full-vocabulary probability and top-64 membership. Plot positions 2-16, where restricted correction applies.',
        tree_pruning='Per-node cumulative probabilities and draft selection in the fixed candidate pool.',
        sample_ids=[row['id'] for _, row in chosen])
    write_json(output/'protocol.json', manifest)
    captured = {}

    def hook(layer_id):
        def save(_module, _inputs, result):
            captured[layer_id] = result[0] if isinstance(result, tuple) else result
        return save

    begin = time.monotonic()
    with (output/'coverage.jsonl').open('w') as stream, (output/'pruning.jsonl').open('w') as pruning:
        for number, (index, meta) in enumerate(chosen):
            ids = torch.tensor(trajectory(meta), dtype=torch.long, device='cuda')
            anchors = sorted(random.Random(f'{args.seed}:{meta["id"]}').sample(
                range(meta['prompt_tokens'], len(ids)-depth), args.anchors))
            length = max(anchors)+depth
            handles = [target.model.layers[i].register_forward_hook(hook(i)) for i in cfg['target_layers']]
            features, target_hidden, cache = [], [], DynamicCache(config=target.config)
            for offset in range(0, length, 1024):
                result = target.model(ids[None, offset:min(offset+1024, length)], past_key_values=cache, use_cache=True)
                features.append(torch.cat([captured[i][0] for i in cfg['target_layers']], dim=-1))
                target_hidden.append(result.last_hidden_state[0])
            for handle in handles:
                handle.remove()
            captured.clear()
            features = torch.cat(features)
            target_hidden = torch.cat(target_hidden)
            hidden = draft.hidden(dict(input_ids=ids[:length], features=features,
                anchors=torch.tensor(anchors, device='cuda')))
            base = draft.projection(hidden)
            if number == 0:
                saved = torch.load(Path(args.training)/'validation_cache'/f'{index:06d}.pt',
                                   mmap=True, weights_only=True)
                positions = torch.linspace(0, length-1, 64).long()
                a = features[positions.cuda()].float()
                b = saved['features'][positions].cuda().float()
                cosine = float(torch.nn.functional.cosine_similarity(a, b, dim=-1).mean())
                del saved, a, b
                print('HF / stored SGLang feature cosine:', cosine, flush=True)
                assert cosine > .99
                manifest['feature_check_mean_cosine'] = cosine
            for j, anchor in enumerate(anchors):
                teacher = target_logits(target_hidden[anchor:anchor+depth])
                teacher_values, teacher_tokens = teacher.max(-1)
                teacher_probability = (teacher_values-teacher.logsumexp(-1)).exp()
                base_logits = base[j, start:]
                candidate_ids = base_logits.topk(builder.corr_topm, dim=-1).indices
                draft_probability = (base_logits.float().gather(-1, teacher_tokens[:, None]).squeeze(-1)
                                     -base_logits.float().logsumexp(-1)).exp()
                shortlisted = (candidate_ids == teacher_tokens[:, None]).any(-1)
                token_candidates = [dict(depth=d+1, token=token, draft=q, target=p, retained=kept)
                    for d,(token,q,p,kept) in enumerate(zip(teacher_tokens.tolist(),
                        draft_probability.tolist(),teacher_probability.tolist(),shortlisted.tolist()))]
                del teacher
                root = ids[anchor:anchor+1]
                _, state = draft.head.prefix_gru(draft.embedding(root)[None])
                tree, mask, aux = builder.build(hidden[j:j+1, start:], base[j:j+1, start:],
                                                state, root, return_aux=True)
                valid = torch.isfinite(aux['cum_logprobs'][0])
                n = int(valid.sum())
                tree = tree[:, :n]
                parents = aux['parents'][0, :n].tolist()
                depths = aux['depths'][0, :n]
                visible = torch.cat([torch.ones((n, anchor), dtype=torch.bool, device='cuda'),
                                     mask[0, :n, :n]], dim=1)
                attention = torch.zeros(visible.shape, dtype=torch.bfloat16, device='cuda')
                attention.masked_fill_(~visible, torch.finfo(torch.bfloat16).min)
                states = target.model(tree, attention_mask=attention[None, None],
                    position_ids=(anchor+depths)[None], past_key_values=prefix_cache(cache, anchor),
                    use_cache=True).last_hidden_state
                logp = torch.log_softmax(target_logits(states)[0], dim=-1)
                if number == 0 and j == 0:
                    leaf, path = int(depths.argmax()), []
                    while leaf >= 0:
                        path.append(leaf)
                        leaf = parents[leaf]
                    path.reverse()
                    sequential = target.model(tree[:, path], past_key_values=prefix_cache(cache, anchor),
                                              use_cache=True).last_hidden_state
                    sequential_p = target_logits(sequential)[0].softmax(-1)
                    tv = (sequential_p-logp[path].exp()).abs().sum(-1)/2
                    manifest['packed_vs_path_max_tv'] = float(tv.max())
                    print('Packed tree / causal path max TV:', float(tv.max()), flush=True)
                    # Preserve RoPE and other FP32 buffers across the diagnostic dtype round trip.
                    float_buffers = {name: buf.clone() for name, buf in target.named_buffers()
                                     if buf.dtype == torch.float32}
                    target.float()

                    def float_cache():
                        return DynamicCache((layer.keys[:, :, :anchor].float(), layer.values[:, :, :anchor].float())
                                            for layer in cache.layers)

                    packed_float = target.model(tree, attention_mask=attention[None, None].float(),
                        position_ids=(anchor+depths)[None], past_key_values=float_cache(), use_cache=True).last_hidden_state
                    path_float = target.model(tree[:, path], past_key_values=float_cache(), use_cache=True).last_hidden_state
                    float_tv = (target_logits(packed_float)[0, path].softmax(-1)-
                                target_logits(path_float)[0].softmax(-1)).abs().sum(-1)/2
                    manifest['fp32_packed_vs_path_max_tv'] = float(float_tv.max())
                    print('FP32 packed tree / causal path max TV:', float(float_tv.max()), flush=True)
                    assert float(float_tv.max()) < 1e-4
                    target.to(torch.bfloat16)
                    for name, buf in float_buffers.items():
                        target.get_buffer(name).data = buf
                    assert all(target.get_buffer(name).dtype == torch.float32 for name in float_buffers)
                    native = FrontierTreeBuilder(draft=draft.head, embed_tokens=draft.embedding,
                        k_draft=depth, prefix_len=1, node_topk=8, corr_topm=64, budget=args.budget,
                        max_depth=depth, mask_token_id=draft.head.mask_token_id, device='cuda')
                    native_tokens, _ = native.build(hidden[j:j+1, start:], base[j:j+1, start:], state, root)
                    assert torch.equal(native_tokens, tree[:, :args.budget+1])
                    manifest['native_tree_matches_draft_selection'] = True
                    del native, packed_float, path_float
                    del sequential, sequential_p
                edge = logp[torch.tensor(parents[1:], device='cuda'), tree[0, 1:]].tolist()
                target_scores = [0.]
                for i, value in enumerate(edge, 1):
                    assert 0 <= parents[i] < i
                    target_scores.append(target_scores[parents[i]]+value)
                scores = torch.tensor(target_scores, dtype=torch.float64)
                depth_cpu = depths.cpu()
                draft_scores = aux['cum_logprobs'][0, :n].cpu()
                draft_nodes = sorted(range(1, n), key=lambda i: (-float(draft_scores[i]), i))[:args.budget]
                target_nodes = sorted(range(1, n), key=lambda i: (-target_scores[i], i))[:args.budget]
                sets = dict(pool=list(range(1, n)), draft=draft_nodes, target=target_nodes)
                record = dict(id=meta['id'], group=meta['group'], anchor=anchor, pool_nodes=n-1)
                tokens = tree[0].tolist()
                reference = ids[anchor+1:anchor+1+depth].tolist()
                for name, nodes in sets.items():
                    assert all(parents[i] == 0 or parents[i] in nodes for i in nodes)
                    probability = scores[nodes].exp()
                    record[name] = [float(probability[depth_cpu[nodes] == d].sum()) for d in range(1, depth+1)]
                    record[name+'_reference'] = path_coverage(tokens, parents, reference, nodes)
                stream.write(json.dumps(record)+'\n')
                stream.flush()
                pruning.write(json.dumps(dict(id=meta['id'],anchor=anchor,
                    token_candidates=token_candidates,
                    tree=dict(tokens=tokens[1:],parents=parents[1:],depths=depths[1:].tolist(),
                        draft_logp=draft_scores[1:].tolist(),target_logp=target_scores[1:],
                        retained=[i in draft_nodes for i in range(1,n)])))+'\n')
                pruning.flush()
                if number == 0 and j == 0:
                    example = dict(tokens=tokens, parents=parents, depths=depths.tolist(),
                        draft_logp=draft_scores.tolist(), target_logp=target_scores,
                        draft_selected=draft_nodes, target_selected=target_nodes,
                        reference=reference, **record)
                    write_json(output/'example.json', example)
                del states, logp, attention, visible
            del cache, features, target_hidden, hidden, base, result
            print(f'{number+1}/{len(chosen)} trajectories; {(number+1)*args.anchors} histories; '
                  f'{time.monotonic()-begin:.1f}s', flush=True)
    manifest['elapsed_seconds'] = time.monotonic()-begin
    write_json(output/'protocol.json', manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', required=True, help='Training run containing the validation index')
    parser.add_argument('--draft', help='Draft checkpoint; defaults to the released initialization')
    parser.add_argument('--output', required=True)
    parser.add_argument('--trajectories', type=int, default=128)
    parser.add_argument('--anchors', type=int, default=8)
    parser.add_argument('--pool', type=int, default=256)
    parser.add_argument('--budget', type=int, default=32)
    parser.add_argument('--seed', type=int, default=20261201)
    run(parser.parse_args())
