import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.attention.dsv4.fp4_indexer import (
    flat_selection_slots,
    fp4_index_logits_decode,
    fp4_index_logits_paged,
    prefill_indexer_prefix,
)
from sglang.kernels.ops.attention.dsv4.topk import (
    plan_topk_v2,
    topk_transform_paged_v2,
)
from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def index_topk(q, weights, req, req_table, lens, table, capacity, paged):
    """Measure scoring and top-k only; exclude final index sorting, KV slot
    mapping, and selection writeback from both implementations.
    """
    if paged:
        plan = plan_topk_v2(lens)
        scores = fp4_index_logits_paged(
            q, weights, req, req_table, lens, table, 64, capacity, 1
        )
        indices = torch.empty((q.shape[0], 512), dtype=torch.int32, device=q.device)
        topk_transform_paged_v2(scores, lens, None, indices, 1, plan)
        return indices
    positions = torch.arange(capacity, device=q.device)
    slots = req_table[req[:, None], positions[None, :]].long()
    slots.masked_fill_(positions[None, :] >= lens[:, None], 0)
    scores = fp4_index_logits_decode(q, weights, slots, lens, table, 64)
    return scores.topk(512, dim=-1, sorted=False).indices


@marker.parametrize("batch", [1, 4, 64], [4])
@marker.parametrize(
    "length,capacity",
    [(8192, 8192), (8192, 1048580), (32768, 1048580)],
    [(8192, 1048580)],
)
@marker.benchmark("impl", ["slots", "paged"])
def benchmark(batch, length, capacity, impl):
    if torch.cuda.get_device_capability()[0] != 9:
        marker.skip("Hopper decode indexer")
    q = torch.randn(batch, 32, 128, device="cuda", dtype=torch.bfloat16)
    weights = torch.randn(batch, 32, device="cuda", dtype=torch.bfloat16)
    keys = torch.randn(batch * length, 128, device="cuda", dtype=torch.bfloat16)
    locations = torch.arange(batch * length, device="cuda", dtype=torch.int64)
    table = torch.empty(batch * length // 64, 64 * 68, device="cuda", dtype=torch.uint8)
    store_fp4_index_k_cache(keys, table, locations, page_size=64, rne=True)
    req = torch.arange(batch, device="cuda", dtype=torch.int32)
    req_table = torch.full((batch, capacity), -1, device="cuda", dtype=torch.int32)
    req_table[:, :length] = locations.view(batch, length).to(torch.int32)
    lens = torch.full((batch,), length, device="cuda", dtype=torch.int32)
    return marker.do_bench(
        index_topk,
        input_args=(q, weights, req, req_table, lens, table, capacity, impl == "paged"),
        # Rotate layer-specific KV and query operands. The request mapping is
        # shared between layers, as in serving; cloning its unused 1M capacity
        # would incorrectly reduce the rotation count for the visible KV.
        graph_clone_args=(0, 1, 2, 4, 5),
        disable_log_bandwidth=True,
    )


@marker.parametrize("requests", [1, 4], [1, 4])
@marker.parametrize("pages", [False, True], [False, True])
@marker.benchmark("impl", ["separate", "fused"], gate=["fused"])
def benchmark_prefix(requests, pages, impl):
    if torch.cuda.get_device_capability()[0] != 9:
        marker.skip("Hopper eager prefill")
    rows = requests * 1024
    positions = torch.arange(1024, device="cuda").repeat(requests)
    starts = torch.arange(requests, dtype=torch.int32, device="cuda")
    starts = starts.repeat_interleave(1024) * 512
    lengths = ((positions + 1) // 2).int()
    slots = torch.randperm(requests * 512, device="cuda")
    raw = torch.empty((rows, 512), dtype=torch.int32, device="cuda")
    out = torch.empty_like(raw) if pages else None

    def run():
        if impl == "separate":
            cols = torch.arange(512, dtype=torch.int32, device="cuda")
            raw.fill_(-1)
            torch.where(cols < lengths[:, None], cols, raw, out=raw)
            if pages:
                flat_selection_slots(raw, starts, slots, out)
        else:
            use_plan = pages and requests > 1
            written = prefill_indexer_prefix(
                positions,
                2,
                slots,
                raw,
                out,
                compress_lens=lengths if use_plan else None,
                request_starts=starts if use_plan else None,
            )
            assert written

    return marker.do_bench(run, use_cuda_graph=False, disable_log_bandwidth=True)


if __name__ == "__main__":
    benchmark.run()
    benchmark_prefix.run()
