"""Scoped compatibility for Torch 2.7's scalar broadcast indices in Triton 3.3."""

from importlib.metadata import version
from typing import Any, cast


def configure_compiler() -> None:
    """Apply the Torch 2.7/Triton 3.3 compatibility patch only when required."""
    if not version("torch").startswith("2.7."):
        return
    try:
        if not version("triton").startswith("3.3."):
            return
        import torch._inductor.config
        import triton.language as tl
        from triton.language import semantic
        from triton.language.core import (
            _shape_check_impl,
            _unwrap_iterable,
            builtin,
        )
    except ImportError:
        return
    to_tensor: Any = getattr(semantic, "to_tensor", None)

    @builtin
    def tensor_broadcast_to(value: Any, *shape: Any, _builder: Any = None) -> Any:
        """Coerce a scalar index to a tensor before requesting a dense broadcast."""
        checked = _shape_check_impl(_unwrap_iterable(shape))
        return semantic.broadcast_impl_shape(to_tensor(value, _builder), checked, _builder)

    torch._inductor.config.compile_threads = 1
    cast(Any, tl).broadcast_to = tensor_broadcast_to
