"""Draft fitting with native-tree validation and resumable state."""

import json
import math
from pathlib import Path
import random
import signal
import time

from ..io import digest, read_jsonl, write_json, write_jsonl
from .data import plan, roots, verify


def validate(model, output, cfg, step):
    import torch
    from dominotree_sglang.tree.frontier import FrontierTreeBuilder
    from .domino import to_cuda
    start = 0 if model.head.shift_label else 1
    width = cfg['block_size']-start
    builder = FrontierTreeBuilder(draft=model.head, embed_tokens=model.embedding,
        k_draft=width, prefix_len=model.head.config.dflash_config['pure_draft_prefix_len'],
        node_topk=cfg['validation_node_topk'],
        corr_topm=cfg['validation_corr_topm'], budget=cfg['validation_tree_budget'],
        max_depth=width, mask_token_id=model.head.mask_token_id, device='cuda')
    weight = kl = advance = roots = 0
    model.eval()
    try:
        with torch.inference_mode():
            for path in sorted((output/'validation_cache').glob('*.pt')):
                cache = to_cuda(torch.load(path, weights_only=True, mmap=True))
                _, terms, hidden = model.objective(cache)
                weight += terms['weight']
                kl += terms['kl_sum']
                base = model.projection(hidden)
                for j in range(len(hidden)):
                    root = cache['previous_ids'][j, :1]
                    _, state = model.head.prefix_gru(model.embedding(root)[None])
                    tokens, _ = builder.build(hidden[j:j+1, start:], base[j:j+1, start:], state, root)
                    tokens = tokens[0].cpu().tolist()
                    parents = builder._states[1].S_out_parents[0].cpu().tolist()
                    active, matched = [0], 0
                    for label in cache['labels'][j, cache['valid'][j]].cpu().tolist():
                        active = [k for k, (p, t) in enumerate(zip(parents, tokens)) if k>0 and p in active and t==label]
                        if not active:
                            break
                        matched += 1
                    advance += matched+1
                    roots += 1
    finally:
        model.train()
    return dict(step=step, kl=kl/weight, native_tree_reference_advance=advance/roots, roots=roots)


def train(output, teacher, stop_after=None):
    import torch
    from .capture import teacher_targets
    from .state import BF16Optimizer, CheckpointManager
    from .domino import DraftModel
    output = Path(output)
    cfg = verify(output)
    destination = output/'draft'
    destination.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(cfg['seed'])
    random.seed(cfg['seed'])
    model = DraftModel(cfg).cuda().train()
    model.head.prefix_gru.flatten_parameters()
    optimizer = BF16Optimizer(model, lr=cfg['learning_rate'], weight_decay=0., max_grad_norm=1.)
    for group in optimizer.optimizer.param_groups:
        group.update(betas=(.9, .95), lr=cfg['learning_rate'], initial_lr=cfg['learning_rate'])
    warmup = max(1, int(cfg['warmup_ratio']*cfg['total_steps']))

    def factor(step):
        if step < warmup:
            return (step+1)/warmup
        progress = min(1., max(0., (step-warmup)/max(1, cfg['total_steps']-warmup)))
        return .5*(1+math.cos(math.pi*progress))

    optimizer.scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer.optimizer, factor)
    manager = CheckpointManager(str(destination/'checkpoints'),
        max_checkpoints=cfg['max_checkpoints'], best_metric='native_tree_reference_advance')
    step = cursor = stale = 0
    if manager.latest_path() is not None:
        state = manager.load()
        if state['protocol_sha256'] != digest(output/'protocol.json'):
            raise ValueError('Resume protocol differs')
        model.head.load_state_dict(state['model'], strict=True)
        optimizer.load_state_dict(state['optimizer'])
        step, cursor, stale = state['step'], state['next_seq'], state['stale']
        random.setstate(state['python_rng'])
        torch.set_rng_state(state['torch_rng'])
        torch.cuda.set_rng_state(state['cuda_rng'])
        model.head.prefix_gru.flatten_parameters()
        for name in ['training.jsonl', 'validation.jsonl']:
            path = destination/name
            if path.exists():
                write_jsonl(path, (r for r in read_jsonl(path) if r['step'] <= step))
    else:
        write_json(destination/'parameters.json', dict(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
            frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad)))

    rows = list(read_jsonl(output/'train.jsonl'))
    jobs = plan(cfg, rows)
    if stop_after is not None and step >= stop_after and cursor < len(jobs):
        return

    def save_state():
        write_json(destination/'saved_progress.json', dict(step=step, next_seq=cursor))
        manager.save(dict(model=model.head.state_dict(), optimizer=optimizer.state_dict(), step=step,
            next_seq=cursor, stale=stale, python_rng=random.getstate(), torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(), protocol_sha256=digest(output/'protocol.json')), step)

    def checkpoint():
        nonlocal stale
        result = validate(model, output, cfg, step)
        better = manager.is_better(result)
        stale = 0 if better else stale+1
        if better:
            model.export(destination/'best')
            manager.update_best(step, result)
        with (destination/'validation.jsonl').open('a') as stream:
            stream.write(json.dumps(result)+'\n')
        save_state()
        print('Validation', result, flush=True)

    for i, meta in enumerate(read_jsonl(output/'validation.jsonl')):
        path = output/'validation_cache'/f'{i:06d}.pt'
        if not path.exists():
            cache = teacher.capture(meta, roots(meta, -1, cfg['validation_anchors'], cfg['seed']))
            cache = teacher_targets(cache, model.projection, cfg)
            temporary = path.with_suffix('.tmp')
            torch.save({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in cache.items()}, temporary)
            temporary.replace(path)
            del cache
    if manager.latest_path() is None:
        checkpoint()
    captures = teacher.prefetch(jobs[cursor:], rows)
    stopped = [False]
    previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: stopped.__setitem__(0, True))
    scale = cfg['anchors_per_trajectory']*sum(cfg['depth_decay']**i for i in range(cfg['block_size']))*cfg['accumulation_trajectories']
    # 'linear_decay' anneals the base-head share of the loss from 1 to 0; 'fixed' keeps lambda / (1 + lambda).
    decay = cfg.get('auxiliary_schedule', 'fixed') == 'linear_decay'
    try:
        while cursor < len(jobs):
            end = min(cursor+cfg['accumulation_trajectories'], len(jobs))
            optimizer.model.zero_grad(set_to_none=True)
            batch_weight = batch_loss = blocks = 0
            teacher_wait = 0.
            start = time.monotonic()
            base_weight = 1 - min(1., step/max(1, cfg['total_steps']-1)) if decay else None
            for seq in range(cursor, end):
                waiting = time.monotonic()
                cache = next(captures)
                teacher_wait += time.monotonic()-waiting
                cache = teacher_targets(cache, model.projection, cfg)
                loss, terms, _ = model.objective(cache, base_weight)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite draft loss')
                (loss*(terms['weight']/scale)).backward()
                batch_weight += terms['weight']
                batch_loss += float(loss.detach())*terms['weight']
                blocks += len(cache['anchors'])
                del cache, loss
            for p in optimizer.model_params:
                if p.grad is not None:
                    p.grad.mul_(scale/batch_weight)
            lr = optimizer.get_learning_rate()
            grad = optimizer.step()
            step, cursor = step+1, end
            record = dict(step=step, next_seq=cursor, loss=batch_loss/batch_weight, gradient_norm=float(grad),
                learning_rate=lr, blocks=blocks, teacher_wait_seconds=teacher_wait, seconds=time.monotonic()-start)
            with (destination/'training.jsonl').open('a') as stream:
                stream.write(json.dumps(record)+'\n')
            write_json(destination/'status.json', record)
            should_stop = stopped[0] or (stop_after is not None and step>=stop_after)
            if step % cfg['validation_interval'] == 0 or cursor == len(jobs):
                checkpoint()
                if should_stop and cursor < len(jobs):
                    return
                if cursor >= len(rows) and stale >= cfg['early_stop_patience']:
                    break
            elif should_stop:
                save_state()
                return
    finally:
        try:
            captures.close()
        finally:
            signal.signal(signal.SIGTERM, previous_sigterm)
    write_json(destination/'complete.json', dict(step=step, next_seq=cursor, best_step=manager.best_step))
