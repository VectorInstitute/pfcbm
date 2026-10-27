"""Pytest configuration for the pfcbm test suite.

On machines where the CUDA runtime is not available (CI, CPU-only dev boxes,
or external-drive setups) ``import torch`` fails with a missing-library error
before any torch API is called. This conftest pre-populates ``sys.modules``
with lightweight stubs so that modules that import torch at the top level can
be collected and those parts of their code that do NOT call into torch can be
tested without a GPU or CUDA installation.

The stubs are inserted only when the real torch cannot be loaded. Environments
where torch works normally are unaffected.
"""

from __future__ import annotations

import sys
import types


def _stub(name: str) -> types.ModuleType:
    mod = types.ModuleType(name)
    sys.modules[name] = mod
    return mod


try:
    import torch  # noqa: F401  — attempt real import first
except (ImportError, OSError):
    # Build enough of the torch namespace to satisfy top-level imports in
    # pfcbm without triggering CUDA initialisation.
    _torch = _stub("torch")
    _torch.__version__ = "stub"
    _torch.Tensor = object  # used in annotations only (guarded by __future__)
    _torch.device = str

    # torch._C is the C extension that requires libcudnn; stub it out.
    _torch_C = _stub("torch._C")
    _torch._C = _torch_C

    # torch.nn and torch.nn.functional are imported at module level in
    # pfcbm.data.pseudo_keypoints.
    _torch_nn = _stub("torch.nn")
    _torch.nn = _torch_nn
    _torch_nn_F = _stub("torch.nn.functional")
    _torch_nn.functional = _torch_nn_F
