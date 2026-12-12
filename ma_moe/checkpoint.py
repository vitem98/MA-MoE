"""Tensor checkpoint loading with support for historical numeric NumPy metadata."""
import numpy as np
from numpy._core.multiarray import scalar as numpy_scalar
import torch


def _legacy_scalar(dtype, value):
    dtype = np.dtype(dtype)
    if dtype.kind not in 'biufc':
        raise ValueError('Only numeric NumPy scalar metadata is supported')
    return numpy_scalar(dtype, value)


# NumPy 1.x checkpoints use this global path; NumPy 2.x renamed its core module.
_legacy_scalar.__module__ = 'numpy.core.multiarray'
_legacy_scalar.__name__ = 'scalar'


def _legacy_encode(value, encoding):
    if encoding.lower() not in {"latin1", "latin-1"}:
        raise ValueError("Only legacy Latin-1 byte encoding is supported")
    return value.encode("latin1")


_legacy_encode.__module__ = '_codecs'
_legacy_encode.__name__ = 'encode'


def load_checkpoint(path):
    """Keep weights_only enabled; permit only the legacy numeric metadata types.

    The pinned PyTorch 2.4 release has add/get/clear_safe_globals but no
    safe_globals context manager. Restore the caller's allowlist after loading.
    This helper is used on the main thread before data-loader workers start.
    """
    previous = list(torch.serialization.get_safe_globals())
    allowed = [_legacy_scalar, _legacy_encode, numpy_scalar, np.dtype,
               type(np.dtype(np.float64)), type(np.dtype(np.float32))]
    try:
        torch.serialization.add_safe_globals(allowed)
        return torch.load(path, map_location='cpu', weights_only=True)
    finally:
        torch.serialization.clear_safe_globals()
        torch.serialization.add_safe_globals(previous)
