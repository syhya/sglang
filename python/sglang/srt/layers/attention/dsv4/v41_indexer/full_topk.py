"""The full top-k of the ratio-1/2 index layers outside the candidate scheme:
DeepGEMM prefill on SM90 and SM100+, DeepGEMM decode on SM100+, torch elsewhere."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.ops.attention.deep_select import (
    is_deep_select_supported,
    topk_page_transform,
)
from sglang.kernels.ops.attention.dsa.litetopk_prefill import fp4_indexer_topk
from sglang.kernels.ops.attention.dsv4.fp4_indexer import prefill_indexer_prefix
from sglang.kernels.ops.attention.dsv4.index_logits import (
    deep_gemm_fp4_paged_mqa_logits,
    flat_index_logits_widen_to_fp8,
)
from sglang.srt.layers.attention.dsv4.dsv41_sparse import DeepseekV41Indexer
from sglang.srt.layers.linear import ReplicatedLinear

from .scoring import (
    PrefillIndexPlan,
    decode_scores,
    dense_prefill_topk,
    get_deep_gemm_decode_data,
    get_deep_gemm_prefill_data,
    prefill_index_plan,
    prefill_requests,
    select_decode,
    sharded_dense_prefill_topk,
    write_prefill,
)
from .selector import TopKSelector
from .types import (
    DecodeInputs,
    PrefillInputs,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .scoring import DeepGEMMPrefillData


def _lite_topk_wins(num_rows: int, max_len: int) -> bool:
    """Whether LiteTopK beats the dense path on a chunk of ``num_rows`` query rows scored by this rank."""
    # LiteTopK needs rows x keys to fill the GPU: with few rows a CTA per 4 rows scans the whole key range and the
    # dense path wins. Rows of at most 6144 keys make every block dense (no sampling), where LiteTopK wins at any size.
    return (num_rows >= 512 and num_rows * max_len >= 1 << 26) or max_len <= 6144


# Bypassing overridden projections or selector methods can drop side effects.
_LINEAR = ReplicatedLinear.forward
_WEIGHTS = DeepseekV41Indexer.head_weights_raw
_RAGGED = TopKSelector.ragged
_OFFSETS = TopKSelector.zero_offsets


def _can_skip_projections(inputs: PrefillInputs) -> bool:
    indexer = inputs.indexer
    return (
        type(indexer) is DeepseekV41Indexer
        and indexer.n_local_heads == indexer.n_heads
        and getattr(indexer.head_weights_raw, "__func__", None) is _WEIGHTS
        and not torch.nn.modules.module._global_forward_pre_hooks
        and not torch.nn.modules.module._global_forward_hooks
        and all(
            type(layer) is ReplicatedLinear
            and getattr(layer.forward, "__func__", None) is _LINEAR
            and "apply" not in getattr(layer.quant_method, "__dict__", {})
            and not layer._forward_pre_hooks
            and not layer._forward_hooks
            for layer in (indexer.wq_b, indexer.weights_proj)
        )
    )


class FullTopKIndexer:
    def __init__(
        self,
        *,
        token_to_kv_pool: DeepSeekV4TokenToKVPool,
        req_to_token: torch.Tensor,
        use_deep_gemm_prefill: bool,
        use_deep_gemm_decode: bool,
        selector: TopKSelector,
        use_prefill_lite_topk: bool = False,
    ):
        self.token_to_kv_pool = token_to_kv_pool
        self.req_to_token = req_to_token
        self.use_deep_gemm_prefill = use_deep_gemm_prefill
        self.use_prefill_lite_topk = use_prefill_lite_topk
        self.use_deep_gemm_decode = use_deep_gemm_decode
        self.selector = selector
        # DeepSelect's paged decode fuses its own selection, so FlashInfer skips it.
        self.use_deep_select_decode = (
            selector.backend.is_sgl_kernel()
            and not use_deep_gemm_decode
            and is_deep_select_supported()
        )

    def topk_prefill(self, inputs: PrefillInputs) -> None:
        if self.use_deep_gemm_prefill:
            self._deep_gemm_prefill(inputs)
        else:
            self._torch_prefill(inputs)

    def topk_decode(self, inputs: DecodeInputs) -> None:
        if self.use_deep_gemm_decode:
            self._deep_gemm_decode(inputs)
        else:
            self._torch_decode(inputs)

    def _try_causal_prefix(self, inputs: PrefillInputs) -> bool:
        # Hopper's fp32 ragged top-k v2 with zero offsets returns the prefix
        # without reading scores when *every* full context (including cache) fits.
        plans, lengths = inputs.index_plans, inputs.seq_lens_cpu
        ratio = inputs.compress_ratio
        if plans is None or not isinstance(lengths, list):
            return False
        if type(ratio) is not int or ratio not in (1, 2):
            return False
        k = inputs.indexer.index_topk
        if type(k) is not int or k not in (512, 1024):
            return False
        for length in lengths:
            if type(length) is not int or not 0 <= length // ratio <= k:
                return False

        raw, pages = inputs.out_raw_indices, inputs.out_page_indices
        selector = self.selector
        if (
            torch.compiler.is_compiling()
            or inputs.row_shard is not None
            or self.use_prefill_lite_topk
            or type(selector) is not TopKSelector
            or not selector.backend.is_sgl_kernel()
            or getattr(selector.ragged, "__func__", None) is not _RAGGED
            or getattr(selector.zero_offsets, "__func__", None) is not _OFFSETS
            or not raw.is_cuda
            or raw.ndim != 2
            or raw.shape[1] != k
            or inputs.positions.ndim != 1
            or inputs.positions.device != raw.device
            or not flat_index_logits_widen_to_fp8()
            or self.token_to_kv_pool.layer_transfer_counter is not None
            or torch.cuda.is_current_stream_capturing()
            or not _can_skip_projections(inputs)
        ):
            return False

        # Only multi-request page writes need new per-row starts. Preserve
        # existing plans (including None) and share the scorer's unmodified plan.
        plan = plans.get(ratio)
        if not inputs.k_slots.numel() or (plan is None and ratio in plans):
            inputs.reset_outputs()
            return True
        if plan is not None and not isinstance(plan, PrefillIndexPlan):
            return False
        if plan is None and pages is not None and len(lengths) > 1:
            plan = prefill_index_plan(inputs)
            plans[ratio] = plan
        return prefill_indexer_prefix(
            inputs.positions,
            ratio,
            inputs.k_slots,
            raw,
            pages,
            compress_lens=plan.compress_lens if plan is not None else None,
            request_starts=plan.request_starts if plan is not None else None,
        )

    def _deep_gemm_prefill(self, inputs: PrefillInputs) -> None:
        if self._try_causal_prefix(inputs):
            return

        inputs.reset_outputs()
        data = get_deep_gemm_prefill_data(inputs)
        if data is None:
            return
        out = inputs.out_raw_indices[: data.num_rows]
        shard = inputs.row_shard
        if self.use_prefill_lite_topk and _lite_topk_wins(
            data.num_rows if shard is None else shard.rows_per_rank(data.num_rows),
            max(data.lens_per_request),
        ):
            if shard is None:
                self._prefill_lite_topk(inputs, data, out)
            else:
                local = out.new_full(
                    (shard.rows_per_rank(data.num_rows), out.shape[1]), -1
                )
                local_data = data.narrow(shard.local_rows(data.num_rows))
                self._prefill_lite_topk(
                    inputs, local_data, local[: local_data.num_rows]
                )
                out.copy_(shard.gather(local, data.num_rows))
            data.write_page_indices(inputs)
            return
        kv = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, data.k_slots
        )
        if shard is None:
            dense_prefill_topk(data, kv, out=out, selector=self.selector)
        else:
            sharded_dense_prefill_topk(
                data, kv, out=out, shard=shard, selector=self.selector
            )
        data.write_page_indices(inputs)

    def _prefill_lite_topk(
        self,
        inputs: PrefillInputs,
        data: DeepGEMMPrefillData,
        out: torch.Tensor,
    ) -> None:
        """Request-local compressed positions into ``out`` from the fp4 indexer + bf16 top-k."""
        # The indexer's scale tensor map needs a multiple of 4 keys: pad with slot 0, past every row's range.
        slots = data.k_slots
        pad = -slots.shape[0] % 4
        if pad:
            slots = torch.cat([slots, slots[:1].expand(pad)])
        kv_fp4, kv_sf = self.token_to_kv_pool.get_low_ratio_index_k_fp4(
            inputs.layer_id, slots
        )
        fp4_indexer_topk(
            data.q_fp4,
            data.q_sf,
            data.weights.to(torch.bfloat16),
            kv_fp4,
            kv_sf,
            data.request_starts,
            data.request_starts + data.compress_lens,
            out.shape[1],
            out=out,
        )

    def _torch_prefill(self, inputs: PrefillInputs) -> None:
        requests = prefill_requests(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
        )
        for request, chunks in requests:
            for chunk in chunks:
                _, idx = self.selector.dense(chunk.scores, request.k)
                write_prefill(inputs, request, chunk, idx)

    def _deep_gemm_decode(self, inputs: DecodeInputs) -> None:
        data = get_deep_gemm_decode_data(inputs, self.token_to_kv_pool)
        metadata = inputs.paged_metadata
        if isinstance(metadata.deep_gemm_metadata, list):
            topk_plans = metadata.topk_metadata_chunks
            assert not metadata.use_topk_v2 or topk_plans is not None
            for chunk_idx, (rows, plan) in enumerate(metadata.row_chunks()):
                q, lens, table, indices = data.paged_logits_args(metadata, rows)
                logits = deep_gemm_fp4_paged_mqa_logits(
                    q,
                    data.k_cache,
                    data.weights[rows],
                    lens,
                    table,
                    plan,
                    metadata.max_compressed_seq_len,
                    indices=indices,
                )
                # TODO(dark): add bf16 topk
                self.selector.paged_from_metadata(
                    logits,
                    metadata,
                    inputs.out_page_indices,
                    rows=rows,
                    plan=topk_plans[chunk_idx] if topk_plans is not None else None,
                )
            return
        q, lens, table, indices = data.paged_logits_args(metadata)
        logits = deep_gemm_fp4_paged_mqa_logits(
            q,
            data.k_cache,
            data.weights,
            lens,
            table,
            metadata.deep_gemm_metadata,
            metadata.max_compressed_seq_len,
            indices=indices,
        )
        # TODO(dark): add bf16 topk
        self.selector.paged_from_metadata(logits, metadata, inputs.out_page_indices)

    def _torch_decode(self, inputs: DecodeInputs) -> None:
        d = decode_scores(
            inputs=inputs,
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            compute_topk_plan=(
                self.selector.needs_topk_plan and not self.use_deep_select_decode
            ),
        )
        if d is None:
            return
        if self.use_deep_select_decode:
            metadata = inputs.paged_metadata
            topk_page_transform(
                d.scores,
                inputs.indexer.index_topk,
                page_table=metadata.page_table[: d.bs],
                page_size=metadata.compressed_page_size,
                end=d.lens.to(torch.int32),
                sorted_index=False,
                output_idx=inputs.out_page_indices[: d.bs],
            )
            return
        select_decode(inputs, d, inputs.indexer.index_topk, selector=self.selector)
