# SPDX-License-Identifier: Apache-2.0
"""Compare both WO-B activation producers through the TMA scale conversion."""

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.quantization.fp8_kernel import (
    sglang_per_token_group_quant_fp8,
)
from sglang.kernels.ops.quantization.per_token_group_quant import (
    per_token_group_quant_bmm,
)
from sglang.srt.layers import deep_gemm_wrapper
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=15, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def _materialized(x):
    q, scale = sglang_per_token_group_quant_fp8(x.flatten(1), 32, scale_ue8m0=True)
    return q, deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(scale)


@marker.parametrize("tokens", [5, 6, 12, 24, 48, 96, 192, 384], [5, 6, 24, 96])
@marker.benchmark("impl", ["materialized", "strided"], gate=["strided"])
def benchmark(tokens, impl):
    if not current_arch().is_sm(9, 0) or not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        marker.skip("Requires Hopper DeepGEMM")
    x = create_random(8, tokens, 1024).transpose(0, 1)
    fn = _materialized if impl == "materialized" else per_token_group_quant_bmm
    return marker.do_bench(fn, input_args=(x,))


if __name__ == "__main__":
    benchmark.run()
