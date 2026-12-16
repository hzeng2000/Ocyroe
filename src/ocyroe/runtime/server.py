"""SGLang entry point with prefix/suffix tree verification."""
import os
import sys

import torch
import sglang.srt.layers.attention.flashinfer_backend as backend
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.spec_info import SpecInputType
from ocyroe.runtime.prefix_verify import SharedPrefixVerifyWrapper

Original = backend.BatchPrefillWithPagedKVCacheWrapper


class PartitionedVerify(Original):
    def __init__(self, workspace, layout='NHD', **kwargs):
        super().__init__(workspace, layout, **kwargs)
        self.verify_nodes = get_spec().speculative_num_draft_tokens
        self.partitioned = None
        self.partition_active = False
        self.prefix_lens_cpu = None
        self._window_left = -1
        self._partition_eligible = False
        self.partition_args = (workspace, layout, kwargs)

    def begin_forward(self, qo, ki, indices, last, heads, kv_heads, dim, page_size, **kwargs):
        mask = kwargs.get('custom_mask')
        self.partition_active = (self._partition_eligible and self.verify_nodes is not None
                                 and mask is not None and mask.dtype == torch.bool)
        if not self.partition_active:
            return super().begin_forward(qo, ki, indices, last, heads, kv_heads, dim, page_size, **kwargs)
        if self.partitioned is None:
            work, layout, options = self.partition_args
            self.partitioned = SharedPrefixVerifyWrapper(work, layout, verify_nodes=self.verify_nodes, **options)
        return self.partitioned.begin_forward(qo, ki, indices, last, heads, kv_heads, dim, page_size,
                                              prefix_lens_cpu=self.prefix_lens_cpu, **kwargs)

    def forward(self, q, kv, **kwargs):
        if self.partition_active:
            return self.partitioned.forward(q, kv, **kwargs)
        return super().forward(q, kv, **kwargs)


class PartitionedIndices(backend.FlashInferIndicesUpdaterPrefill):
    def call_begin_forward(self, wrapper_ragged, wrapper_paged, req_pool_indices,
                           paged_kernel_lens, paged_kernel_lens_sum, seq_lens, prefix_lens,
                           kv_start_idx, kv_indptr, qo_indptr, use_ragged, spec_info,
                           use_sliding_window_kv_pool=False, fixed_split_size=None,
                           multi_item_params=None, cross_attention_custom_mask=None,
                           seq_lens_cpu=None, custom_kv_indices=None, window=None, *, plan):
        wrapper_paged.prefix_lens_cpu = seq_lens_cpu
        wrapper_paged._partition_eligible = (
            spec_info is not None
            and spec_info.spec_input_type in (SpecInputType.EAGLE_VERIFY, SpecInputType.DFLASH_VERIFY)
            and not use_ragged and not use_sliding_window_kv_pool
            and (window is None or window.window_left < 0)
            and not (multi_item_params is not None and multi_item_params.is_enabled())
            and cross_attention_custom_mask is None
        )
        return super().call_begin_forward(
            wrapper_ragged, wrapper_paged, req_pool_indices, paged_kernel_lens,
            paged_kernel_lens_sum, seq_lens, prefix_lens, kv_start_idx, kv_indptr,
            qo_indptr, use_ragged, spec_info, use_sliding_window_kv_pool=use_sliding_window_kv_pool,
            fixed_split_size=fixed_split_size, multi_item_params=multi_item_params,
            cross_attention_custom_mask=cross_attention_custom_mask, seq_lens_cpu=seq_lens_cpu,
            custom_kv_indices=custom_kv_indices, window=window, plan=plan)


if not getattr(backend, '_ocyroe_partitioned_verify', False):
    backend.FlashInferIndicesUpdaterPrefill = PartitionedIndices
    backend.BatchPrefillWithPagedKVCacheWrapper = PartitionedVerify
    backend._ocyroe_partitioned_verify = True

if __name__ == '__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
