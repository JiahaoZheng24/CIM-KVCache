"""
SpinQuant adapter for the CIM-KVCache experiments.

Two-stage pipeline:

  Stage 1 (one-time, ~1-2h on a single A6000): run SpinQuant's
  `optimize_rotation.py` on Llama-3.2-1B-Instruct to learn R1 (hidden x hidden)
  and R2 (head_dim x head_dim, per layer) against a W8A8 quantization loss on
  wikitext. Outputs R.bin under SPINQUANT_R_PATH (set in config.py).

  Stage 2 (every sweep): we load the model fresh, untie lm_head if needed,
  fuse layer norms into following Linears, then apply the learned rotations
  via SpinQuant's reference `rotate_model`. Finally register an R4 online
  Hadamard hook on each down_proj input (same as our QuaRot adapter).

The CIM hooks (weight noise + per-channel DAC/ADC quant) then run on top of
the rotated model. Calibration MUST happen after apply_spinquant() because
the activation distribution changes completely after rotation.
"""

import os
import sys
import math
import types
import torch
import torch.nn as nn

# SpinQuant repo expected at ./SpinQuant (cloned alongside this file)
_SQ_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "SpinQuant")


def _ensure_spinquant_on_path():
    if _SQ_DIR not in sys.path:
        if not os.path.isdir(_SQ_DIR):
            raise RuntimeError(
                f"SpinQuant not found at {_SQ_DIR}. Clone with:\n"
                "  cd <repository root> && "
                "git clone https://github.com/facebookresearch/SpinQuant.git"
            )
        sys.path.insert(0, _SQ_DIR)


def _make_args(rotation_path: str, fp32_had: bool = True):
    """Minimal stand-in for SpinQuant's argparse Namespace."""
    args = types.SimpleNamespace()
    args.rotate_mode = "hadamard"
    args.optimized_rotation_path = rotation_path
    args.fp32_had = fp32_had
    # Quantization disabled: we drive quant via our own CIM hooks downstream.
    args.w_bits = 16
    args.a_bits = 16
    args.k_bits = 16
    args.v_bits = 16
    return args


class _DownProjHadamardHook:
    """R4: forward_pre_hook that applies fast Hadamard to down_proj input."""
    def __init__(self, module: nn.Linear, fp32: bool = True):
        from fast_hadamard_transform import hadamard_transform
        self._module = module
        self._fp32 = fp32
        self._hadamard = hadamard_transform
        n = module.in_features
        assert (n & (n - 1)) == 0, f"down_proj in_features={n} not pow2"
        self._scale = 1.0 / math.sqrt(n)
        self._handle = module.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, module, input):
        x = input[0]
        in_dtype = x.dtype
        if self._fp32:
            x = x.float()
        x = self._hadamard(x.contiguous(), self._scale)
        return (x.to(in_dtype),) + tuple(input[1:])

    def remove(self):
        self._handle.remove()


def apply_spinquant(model, rotation_path: str, fp32_had: bool = True):
    """
    Apply SpinQuant rotations (R1+R2 from rotation_path) and register R4 online
    Hadamard on each down_proj. Returns list of R4 hooks.
    """
    if not os.path.isfile(rotation_path):
        raise RuntimeError(
            f"SpinQuant R.bin not found at {rotation_path}. Train it first via "
            f"scripts/optimize_rotation_1gpu.sh (in this repo)."
        )

    _ensure_spinquant_on_path()
    from utils import fuse_norm_utils  # SpinQuant/utils/fuse_norm_utils.py
    from eval_utils import rotation_utils as sq_rotation_utils

    args = _make_args(rotation_path, fp32_had=fp32_had)
    orig_device = next(model.parameters()).device

    # Llama-3.2-1B/3B use tied word embeddings — SpinQuant's reference path
    # also untiees them (they comment "Spinquant is not compatible with
    # tie_word_embeddings"). Reproduce that here for the same reason.
    if getattr(model.config, "tie_word_embeddings", False) or (
        model.lm_head.weight.data_ptr()
        == model.model.embed_tokens.weight.data_ptr()
    ):
        model.lm_head.weight = nn.Parameter(
            model.model.embed_tokens.weight.detach().clone()
        )
        model.config.tie_word_embeddings = False
        print("SpinQuant: untied lm_head from embed_tokens")

    fuse_norm_utils.fuse_layer_norms(model)
    sq_rotation_utils.rotate_model(model, args)

    # SpinQuant's rotate_model offloads to CPU mid-rotation. Put everything
    # (params + buffers) back on the original device so forward() works.
    model.to(orig_device)

    # R4: online Hadamard on every down_proj input.
    r4_hooks = []
    n_down = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.endswith("down_proj"):
            r4_hooks.append(_DownProjHadamardHook(module, fp32=fp32_had))
            n_down += 1
    print(f"SpinQuant: loaded R from {rotation_path}, applied R1+R2, "
          f"registered R4 on {n_down} down_proj layers")
    return r4_hooks
