"""Importing this module alone leaves vLLM's registry unchanged."""

import os
from functools import cache


def load_plugin():
    """vLLM discovers installed plugins by default. Require explicit opt-in."""
    if os.environ.get("TILEOPS_DEMO") == "1":
        register()


@cache
def register():
    """Install one replacement per interpreter, before constructing model layers."""
    import torch
    from vllm.model_executor.layers.activation import SiluAndMul

    @SiluAndMul.register_oot
    class TileOpsSiluAndMul(SiluAndMul):
        report_first_call = os.getenv("TILEOPS_DEMO_TRACE") == "1"
        observed = False

        def __init__(self, *, compile_native=True):
            super().__init__(compile_native=compile_native)
            from tileops.elementwise import SiLUAndMulFwdOp

            self.tile_op = SiLUAndMulFwdOp()

        def forward_cuda(self, x):
            # Narrow inference example for NVIDIA GPUs and ordinary packed gates.
            if (
                torch.version.hip is not None
                or not x.is_cuda
                or x.dtype not in (torch.float16, torch.bfloat16)
                or x.ndim not in (2, 3)
                or not x.is_contiguous()
                or x.numel() == 0
                or x.shape[-1] % 2 != 0
                or torch.is_grad_enabled()
            ):
                return super().forward_cuda(x)
            y = self.tile_op(x.reshape(-1, x.shape[-1]))
            if self.report_first_call and not self.observed and not torch.compiler.is_compiling():
                type(self).observed = True
                print(
                    f"[tileops_demo pid={os.getpid()}] SiLUAndMulFwdOp {tuple(x.shape)}", flush=True
                )
            return y.reshape(*x.shape[:-1], x.shape[-1] // 2)

    return TileOpsSiluAndMul
