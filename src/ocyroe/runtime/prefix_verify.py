"""Batched shared-prefix/tree-suffix attention with page-one KV storage."""
import logging

import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper, packbits
from sglang.srt.layers.attention.flashinfer_backend import _safe_merge_state, fast_prefill_plan
from sglang.kernels.ops.speculative.pack_verify_mask import pack_verify_mask_into

logger = logging.getLogger(__name__)


class SharedPrefixVerifyWrapper:
    def __init__(self, workspace, layout="NHD", *, verify_nodes, **kwargs):
        assert layout == "NHD"
        graph = kwargs.get("use_cuda_graph", False)
        self.verify_nodes = verify_nodes
        self.prefix = self._wrapper(workspace, graph, False, kwargs)
        self.suffix = self._wrapper(workspace, graph, True, kwargs)
        logger.info("Prefix/suffix verification enabled: page1, graph=%s", graph)

    def _wrapper(self, workspace, graph, masked, kwargs):
        opts = dict(backend="fa2", use_cuda_graph=graph)
        if graph:
            batch = kwargs["qo_indptr_buf"].numel() - 1
            n = self.verify_nodes
            device = workspace.device
            indices = (torch.zeros(batch * n, dtype=torch.int32, device=device) if masked
                       else kwargs["paged_kv_indices_buf"])
            opts.update(qo_indptr_buf=torch.zeros(batch + 1, dtype=torch.int32, device=device),
                        paged_kv_indptr_buf=torch.zeros(batch + 1, dtype=torch.int32, device=device),
                        paged_kv_indices_buf=indices,
                        paged_kv_last_page_len_buf=torch.ones(batch, dtype=torch.int32, device=device))
            if masked:
                opts.update(custom_mask_buf=torch.zeros(batch * ((n*n + 7)//8), dtype=torch.uint8, device=device),
                            mask_indptr_buf=torch.zeros(batch + 1, dtype=torch.int32, device=device))
        return BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", **opts)

    def begin_forward(self, qo_indptr, kv_indptr, indices, last, heads, kv_heads, dim, page_size, **kwargs):
        assert page_size == 1
        assert kwargs.get("prefix_len_ptr") is None
        mask = kwargs["custom_mask"]
        assert mask is not None and mask.dtype == torch.bool
        batch, n = last.numel(), self.verify_nodes
        # Reuse scheduler lengths; graph capture can fall back to the KV layout.
        prefix_lens = kwargs.pop("prefix_lens_cpu", None)
        if prefix_lens is not None:
            kptr = torch.zeros(batch + 1, dtype=torch.int32)
            kptr[1:] = torch.cumsum(prefix_lens.to(torch.int32) + n, dim=0)
        else:
            kptr = kv_indptr.to(device="cpu", dtype=torch.int32)
        qptr = torch.arange(batch + 1, dtype=torch.int32) * n
        prefix_indices, suffix_indices, trees = [], [], []
        for start, stop in zip(kptr[:-1].tolist(), kptr[1:].tolist()):
            length = stop - start - n
            prefix_indices.append(indices[start:stop-n])
            suffix_indices.append(indices[stop-n:stop])
            # Full masks are concatenated per request; graph capture may pad the tail.
            trees.append(mask[n*start:n*stop].view(n, length+n)[:, length:].reshape(-1))
        opts = dict(kwargs)
        opts.pop("custom_mask")
        end = torch.ones(batch, dtype=torch.int32)
        prefix = prefix_indices[0] if batch == 1 else torch.cat(prefix_indices)
        suffix = suffix_indices[0] if batch == 1 else torch.cat(suffix_indices)
        tree = trees[0] if batch == 1 else torch.cat(trees)
        self._plan(self.prefix, qptr, kptr - qptr, prefix, end,
                   heads, kv_heads, dim, None, opts)
        self._plan(self.suffix, qptr, qptr, suffix, end,
                   heads, kv_heads, dim, tree, opts)

    def _plan(self, wrapper, qptr, kptr, indices, end, heads, kv_heads, dim, mask, opts):
        if mask is not None and wrapper.is_cuda_graph_enabled and wrapper._cached_module is not None:
            # Each graph keeps a fixed suffix shape; only indices and mask bits change.
            wrapper._paged_kv_indices_buf[:indices.numel()].copy_(indices)
            pack_verify_mask_into(mask, wrapper._paged_kv_indptr_buf, wrapper._mask_indptr_buf,
                                  wrapper._custom_mask_buf, batch_size=len(end),
                                  query_width=self.verify_nodes, max_kv_len=self.verify_nodes)
        elif wrapper.is_cuda_graph_enabled and wrapper._cached_module is not None:
            lengths = kptr[1:] - kptr[:-1]
            fast_prefill_plan(wrapper, qptr, kptr,
                              indices, end, heads, kv_heads, dim, 1,
                              custom_mask=mask, causal=False, qo_indptr_host=qptr,
                              kv_indptr_host=kptr, kv_lens_host=lengths,
                              max_q_len=self.verify_nodes, max_kv_len=int(lengths.max()),
                              uniform_verify_width=self.verify_nodes, **opts)
        else:
            mask_args = (dict(packed_custom_mask=packbits(mask, bitorder="little"))
                         if mask is not None and len(end) == 1 else dict(custom_mask=mask))
            wrapper.plan(qptr, kptr, indices, end, heads, kv_heads, dim, 1,
                         causal=False, disable_split_kv=mask is not None, **mask_args, **opts)

    def forward(self, q, kv, **kwargs):
        assert kwargs.get("window_left", -1) in (-1, None)
        # Mask-free prefix must be noncausal: every tree node sees all committed
        # tokens. Tree ancestry in suffix is controlled by its custom mask.
        opts = dict(kwargs, causal=False)
        a, la = self.prefix.forward_return_lse(q, kv, **opts)
        b, lb = self.suffix.forward_return_lse(q, kv, **opts)
        out = _safe_merge_state(a, la, b, lb)[0]
        return out
