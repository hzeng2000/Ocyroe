"""SGLang teacher capture through SpecForge's bounded Mooncake client."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from .data import roots, trajectory


class Teacher:
    def __init__(self, cfg, urls, master_address, metadata_url):
        from specforge.algorithms.common.providers import OfflineCaptureLayout
        from specforge.offline_capture import OfflineCaptureClient
        from specforge.runtime.data_plane.mooncake_store import MooncakeFeatureStore

        self.cfg = cfg
        self._pool = None
        target = json.loads((Path(cfg['target'])/'config.json').read_text())
        target = target.get('text_config', target)
        store = MooncakeFeatureStore(setup_kwargs=dict(
            local_hostname='127.0.0.1', metadata_server=metadata_url,
            master_server_addr=master_address, protocol='tcp', rdma_devices='',
            global_segment_size=0, local_buffer_size=0), retain_on_release=False)
        try:
            self.client = OfflineCaptureClient(urls, target_model_path=cfg['target'],
                capture_layers=cfg['target_layers'], target_hidden_size=target['hidden_size'],
                layout=OfflineCaptureLayout(capture_method='dflash', aux_feature='features',
                    last_hidden_feature='last_hidden_states', passthrough=()), store=store)
        except BaseException:
            store.close()
            raise

    def capture(self, meta, anchors):
        import torch
        ids = torch.tensor(trajectory(meta), dtype=torch.long)
        a = torch.tensor(anchors, dtype=torch.long)
        offsets = torch.arange(self.cfg['block_size'])
        positions = a[:, None]+offsets
        clipped = positions.clamp(max=len(ids)-1)
        labels = positions+int(self.cfg['shift_label'])
        valid = labels < len(ids)
        if not self.cfg['shift_label']:
            valid[:, 0] = False
        with self.client.capture_rows([ids.tolist()], sample_ids=[meta['id']]) as rows:
            tensors = rows[0]
            features = tensors['aux_hidden_states'][0]
            # Advanced indexing copies just the supervised rows before releasing
            # the full final-layer tensor and the remote store objects.
            target_hidden = tensors['last_hidden_states'][0, (labels-1).clamp(0, len(ids)-1)]
            cache = dict(id=meta['id'], input_ids=ids, features=features,
                target_hidden=target_hidden, anchors=a, previous_ids=ids[clipped],
                labels=ids[labels.clamp(max=len(ids)-1)], valid=valid, tokens=len(ids))
        # The tensors are now caller-owned CPU copies. End Mooncake's read
        # leases here so repeated captures do not accumulate remote objects.
        self.client.store.drain_pending_removals()
        return cache

    def prefetch(self, jobs, rows):
        count = self.cfg['prefetch_trajectories']
        if count < 1:
            raise ValueError('prefetch_trajectories must be at least 1')
        pending = deque()
        tasks = iter(jobs)
        pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='teacher-capture')
        self._pool = pool

        def submit():
            try:
                epoch, index = next(tasks)
            except StopIteration:
                return
            meta = rows[index]
            anchors = roots(meta, epoch, self.cfg['anchors_per_trajectory'], self.cfg['seed'])
            pending.append(pool.submit(self.capture, meta, anchors))

        try:
            for _ in range(count):
                submit()
            while pending:
                cache = pending.popleft().result()
                submit()
                yield cache
        finally:
            for future in pending:
                future.cancel()
            pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def teacher_targets(cache, projection, cfg):
    """Project sampled final hidden states with the frozen target LM head."""
    import torch
    from .domino import to_cuda
    cache = to_cuda(cache)
    hidden = cache.pop('target_hidden')
    indices, probabilities = [], []
    with torch.no_grad():
        for part in hidden.split(16):
            logits = projection(part).float()
            values, tokens = logits.topk(cfg['teacher_topk'], -1)
            indices.append(tokens)
            probabilities.append((values-logits.logsumexp(-1, keepdim=True)).exp())
    cache.update(target_ids=torch.cat(indices), target_probability=torch.cat(probabilities))
    return cache
