"""DDTree's independent-position draft tree with SGLang tree verification.

Algorithm reference: https://github.com/liranringel/ddtree/blob/
c96427a185677bf4133ed865dd1626a5041aef9b/ddtree.py
"""

import torch


def build_tree(logits, root, budget):
    """Select the highest-probability paths and return tokens and ancestry.

    Keeping ``budget`` paths at each depth suffices for the global top budget:
    every extension has probability at most that of its parent.
    """
    top_logp, top_token = top_candidates(logits, budget)
    return build_tree_from_topk(top_logp, top_token, root, budget)


def top_candidates(logits, budget):
    logits = logits.float()
    top, token = logits.topk(min(budget, logits.shape[-1]), dim=-1)
    return (top - logits.logsumexp(-1, keepdim=True)).double(), token


def build_tree_from_topk(logp, token, root, budget):
    """Select a tree from compact per-depth log probabilities and token IDs."""
    batch, depth, _ = logp.shape
    device = logp.device
    scores, tokens, parents = [], [], []
    frontier = torch.zeros((batch, 1), dtype=torch.float64, device=device)
    offset = 0
    for d in range(depth):
        candidates = frontier[:, :, None] + logp[:, d, None, :]
        flat = candidates.flatten(1)
        order = flat.argsort(dim=-1, descending=True, stable=True)[:, :budget]
        frontier = flat.gather(1, order)
        parent = order // token.shape[-1]
        parents.append(parent + offset if d else torch.full_like(parent, -1))
        tokens.append(token[:, d].gather(1, order % token.shape[-1]))
        scores.append(frontier)
        offset += 0 if d == 0 else scores[d - 1].shape[1]

    score = torch.cat(scores, dim=1)
    k = min(budget, score.shape[1])
    chosen = score.argsort(dim=-1, descending=True, stable=True)[:, :k]
    node_tokens = torch.cat(tokens, dim=1).gather(1, chosen)
    old_parent = torch.cat(parents, dim=1).gather(1, chosen)
    lookup = torch.zeros((batch, score.shape[1] + 1), dtype=torch.long, device=device)
    indices = torch.arange(1, k + 1, device=device).expand(batch, -1)
    lookup.scatter_(1, chosen + 1, indices)
    parent = torch.cat((torch.zeros_like(root[:, None]), lookup.gather(1, old_parent + 1)), dim=1)
    ancestry = torch.eye(k + 1, dtype=torch.bool, device=device).expand(batch, -1, -1).clone()
    ancestor = torch.arange(k + 1, device=device).expand(batch, -1)
    for _ in range(depth):
        ancestor = parent.gather(1, ancestor)
        ancestry.scatter_(2, ancestor[:, :, None], True)
    return torch.cat((root[:, None], node_tokens), dim=1), ancestry


def register_plugin():
    from dominotree_sglang import _build_spec_class
    from dominotree_sglang.worker import DominoTreeWorkerV2, assert_domino_server_args_supported
    from sglang.srt.runtime_context import get_spec
    from sglang.srt.speculative import dflash_utils
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    original_mask_policy = dflash_utils.resolve_dflash_verify_mask_policy

    def mask_policy(backend):
        name, custom = original_mask_policy(backend)
        return name, custom or get_spec().speculative_algorithm == 'DDTREE'

    dflash_utils.resolve_dflash_verify_mask_policy = mask_policy

    class DDTreeWorker(DominoTreeWorkerV2):
        _algo_name = 'DDTREE'

        def __init__(self, *args, **kwargs):
            server_args = kwargs.get('server_args') or args[0]
            assert_domino_server_args_supported(server_args, 'DOMINOTREE')
            super().__init__(*args, **kwargs)
            self.tree_builder = 'frontier'
            self._ddtree_graphs = {}
            self._ddtree_pool = None
            self._ddtree_stream = None

        def forward_batch_generation(self, batch, on_publish=None, grammar_barrier=None, pp_proxy_tensors=None):
            self._assert_request_supported(batch)
            if (batch.forward_mode.is_extend() or batch.is_extend_in_batch
                    or batch.forward_mode.is_idle() or batch.spec_info is None
                    or getattr(batch, 'sampling_info', None) is None):
                return self._chain_fallback(batch, on_publish, grammar_barrier, pp_proxy_tensors)
            return self._tree_decode_forward(batch, on_publish, pp_proxy_tensors)

        def _build_frontier_trees(self, draft_hidden, verified, bs, n, device):
            start = 0 if (getattr(self.draft_model.config, 'sample_from_anchor', False)
                          or getattr(self.draft_model, 'shift_label', False)) else 1
            lm_head = self.target_worker.model_runner.model.lm_head
            logits = self._tp_full_base_logits(draft_hidden[:, start:].to(lm_head.weight.dtype),
                                               lm_head, self._target_vocab_size)
            top_logp, top_token = top_candidates(logits[..., :self._target_vocab_size], n - 1)
            del logits
            if self.model_runner.server_args.disable_cuda_graph:
                return build_tree_from_topk(top_logp, top_token, verified, n - 1)
            if bs not in self._ddtree_graphs:
                logp, token, root = top_logp.clone(), top_token.clone(), verified.clone()
                if self._ddtree_pool is None:
                    self._ddtree_pool = torch.cuda.graph_pool_handle()
                    self._ddtree_stream = torch.cuda.Stream(device=device)
                stream = self._ddtree_stream
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    build_tree_from_topk(logp, token, root, n - 1)
                stream.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=self._ddtree_pool, stream=stream):
                    output = build_tree_from_topk(logp, token, root, n - 1)
                self._ddtree_graphs[bs] = logp, token, root, graph, output
            logp, token, root, graph, output = self._ddtree_graphs[bs]
            logp.copy_(top_logp)
            token.copy_(top_token)
            root.copy_(verified)
            graph.replay()
            return output

    @SpeculativeAlgorithm.register('DDTREE', supports_overlap=False, spec_class=_build_spec_class('DOMINO'))
    def create_worker(server_args):
        return DDTreeWorker
