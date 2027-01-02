from typing import Any

from lumen.config import Patch


class CompilerConfig:
    """The compiler's settings (``lumen.config.compiler``): one set every
    device's compiler reads, each backend the flags it has a use for."""

    merge_dots: bool = True
    flash_attention: bool = True
    fused_linear_cross_entropy_num_chunks: int = 8
    memory_limit: int = 0
    dump_to: str | None = None
    preserve_precision: bool = False
    use_triton_backend: bool = False
    fuse: bool = True
    autotune: bool = True
    horizontal_fusion: bool = True
    multi_output_fusion: bool = True
    split_k: bool = True
    linear_reordering: bool = False
    normalization_diamonds: bool = True
    fused_linear_cross_entropy: bool = True
    deterministic: bool = False
    cuda_graphs: bool = True
    reduction_epilogues: bool = True
    contraction_epilogues: bool = True
    online_softmax: bool = True
    fast_math: bool = False
    neural_engine: bool = False
    row_cache: int = 8
    prefetch_weights: bool = True
    first_bucket_bytes: int = 1048576
    max_bucket_bytes: int = 26214400

    def reset(self) -> None:
        """Every setting back to its default."""

    def patch(self, **values: Any) -> Patch:
        """The settings in ``values`` set while in use, as a ``with`` block or a
        function decorator, each restored on the way out:
        ``lumen.config.compiler.patch(linear_reordering=True)``."""
