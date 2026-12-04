"""
QuaRot adapter for the CIM-KVCache experiments.

QuaRot (spcl/QuaRot) rotates the Llama residual stream and V→o_proj path with
orthogonal (Hadamard) matrices. This algebraically redistributes per-channel
activation outliers across all channels, so static per-channel input quantization
(our CIM DAC model) stops dying on o_proj / down_proj.

We use QuaRot's reference implementation for the heavy lifting:
  - fuse_layer_norms(model): folds RMSNorm scales into following Linears so the
    norms become unit-scale and commute with rotations.
  - rotate_model(model, args): applies R1 (residual) + R2 (V→o) offline rotations
    to all relevant Linear weights.
  - R4 (down_proj input online Hadamard): we register a forward_pre_hook on each
    down_proj that applies the fast Hadamard transform to its input. We DON'T
    use QuaRot's ActQuantWrapper because we still want CIM hooks (not QuaRot's
    fake quant) to do the activation quantization downstream.

The CIM hook on down_proj sees the rotated input and quantizes that — so
calibration MUST run AFTER apply_quarot() to capture the new distribution.
"""

import os
import sys
import math
import types
import torch
import torch.nn as nn

# QuaRot repo expected at ./QuaRot (cloned alongside this file)
_QUAROT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "QuaRot", "fake_quant")


def _ensure_quarot_on_path():
    if _QUAROT_DIR not in sys.path:
        if not os.path.isdir(_QUAROT_DIR):
            raise RuntimeError(
                f"QuaRot not found at {_QUAROT_DIR}. Clone with:\n"
                "  cd <repository root> && "
                "git clone https://github.com/spcl/QuaRot.git"
            )
        sys.path.insert(0, _QUAROT_DIR)


def _make_args(rotate_mode: str = "hadamard", fp32_had: bool = True):
    """Minimal stand-in for QuaRot's argparse Namespace."""
    args = types.SimpleNamespace()
    args.rotate_mode = rotate_mode      # "hadamard" or "random"
    args.fp32_had = fp32_had            # do online Hadamard in fp32 for stability
    return args


class _DownProjHadamardHook:
    """
    Registers a forward_pre_hook on a down_proj Linear that rotates the input
    with a fast Hadamard transform (R4 in the QuaRot paper).
    """
    def __init__(self, module: nn.Linear, fp32: bool = True):
        from fast_hadamard_transform import hadamard_transform
        self._module = module
        self._fp32 = fp32
        self._hadamard = hadamard_transform
        n = module.in_features
        if (n & (n - 1)) == 0:
            # in_features is a power of 2 (e.g. Llama-3.2-3B: 8192=2^13) —
            # single orthonormal fast Hadamard, scale 1/sqrt(n).
            self._had_K = None
            self._K = 1
            self._scale = 1.0 / math.sqrt(n)
        else:
            # Non-pow2 (e.g. Llama-3.1-8B: 14336=2^9*28). QuaRot's rotate_model
            # already rotated the down_proj WEIGHT with the get_hadK-decomposed
            # Hadamard (apply_exact_had_to_linear, had_dim=-1): a 2^k fast
            # transform on the n//K block + a K x K hardcoded Hadamard matmul,
            # normalized by 1/sqrt(n). The online input hook MUST use the SAME
            # decomposition (matmul_hadU_cuda) or it won't cancel the weight
            # rotation. get_hadK(14336) -> K=28 (28|14336, 14336/28=512=2^9).
            import hadamard_utils  # QuaRot/fake_quant, on sys.path by now
            hadK, K = hadamard_utils.get_hadK(n)
            self._had_K = hadK
            self._K = K
            self._matmul_hadU_cuda = hadamard_utils.matmul_hadU_cuda
            self._scale = None  # normalization handled inside matmul_hadU_cuda
        self._n = n
        self._handle = module.register_forward_pre_hook(self._pre_hook)

    def _pre_hook(self, module, input):
        x = input[0]
        in_dtype = x.dtype
        if self._fp32:
            x = x.float()
        if self._had_K is None:
            x = self._hadamard(x.contiguous(), self._scale)
        else:
            # matmul_hadU_cuda applies the get_hadK decomposition AND the
            # 1/sqrt(n) normalization internally (matches the weight side).
            x = self._matmul_hadU_cuda(x.contiguous(), self._had_K, self._K)
        return (x.to(in_dtype),) + tuple(input[1:])

    def remove(self):
        self._handle.remove()


def _per_head_hadamard_r2(model):
    """
    GQA-aware R2: apply the SAME head_dim x head_dim Hadamard matrix to
    v_proj output (in num_key_value_heads blocks) and o_proj input (in
    num_attention_heads blocks). Mathematically equivalent under repeat_kv:
    V_new = block_diag_kv(H) @ V → attn_out_new = block_diag_q(H) @ attn_out
    → o_proj_new = o_proj @ block_diag_q(H)^T cancels the rotation.

    QuaRot's stock rotate_ov_proj uses a full Hadamard on o_proj input (which
    pairs with an online hook they don't expose in rotate_model) — it doesn't
    pair cleanly with per-head V on GQA. This function bypasses that.
    """
    from fast_hadamard_transform import hadamard_transform
    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    assert (head_dim & (head_dim - 1)) == 0, f"head_dim={head_dim} not pow2"
    scale = 1.0 / math.sqrt(head_dim)

    n_layers = 0
    for layer in model.model.layers:
        v = layer.self_attn.v_proj
        o = layer.self_attn.o_proj
        # v_proj output (rows): [out=num_kv*head_dim, in=hidden]
        # reshape rows into per-head blocks, apply H on last dim.
        with torch.no_grad():
            W = v.weight.data
            dev, dtype = W.device, W.dtype
            W32 = W.float()
            n_kv = W32.shape[0] // head_dim
            W32 = W32.view(n_kv, head_dim, -1).transpose(1, 2).contiguous()
            W32 = hadamard_transform(W32, scale).transpose(1, 2).contiguous()
            v.weight.data = W32.view(n_kv * head_dim, -1).to(device=dev, dtype=dtype)

            # Qwen2.5 has a v_proj BIAS (Llama does not). R2 rotates the v_proj
            # OUTPUT space, so its bias — which lives in that same per-head output
            # space — must get the IDENTICAL per-head Hadamard, else the rotation
            # no longer cancels against o_proj and the block emits garbage.
            # (Llama: v.bias is None -> skipped. This is the key Qwen R2 fix.)
            if v.bias is not None:
                b32 = v.bias.data.float().view(n_kv, head_dim)
                b32 = hadamard_transform(b32, scale)
                v.bias.data = b32.reshape(n_kv * head_dim).to(device=dev, dtype=dtype)

            # o_proj input (cols): [out=hidden, in=num_q*head_dim]
            W = o.weight.data
            dev, dtype = W.device, W.dtype
            W32 = W.float()
            n_q = W32.shape[1] // head_dim
            W32 = W32.view(-1, n_q, head_dim).contiguous()
            W32 = hadamard_transform(W32, scale).contiguous()
            o.weight.data = W32.view(-1, n_q * head_dim).to(device=dev, dtype=dtype)
        n_layers += 1
    print(f"QuaRot: applied GQA-aware per-head R2 on {n_layers} layers "
          f"(head_dim={head_dim}, num_kv={cfg.num_key_value_heads}, "
          f"num_q={cfg.num_attention_heads})")


def _adapt_qwen_for_quarot(model):
    """Make a Qwen2 model look like Llama to QuaRot's Llama-only rotation path.

    QuaRot's rotation_utils/model_utils hard-dispatch on model type
    (isinstance(model, LlamaForCausalLM)) and fuse only `LlamaRMSNorm`; anything
    else raises "Unknown model type". Qwen2's submodule layout is IDENTICAL to
    Llama (model.model.layers, self_attn.{q,k,v,o}_proj with bias on q/k/v,
    {input,post_attention}_layernorm, mlp.{gate,up,down}_proj, model.norm), so the
    Llama branches work unchanged once we (1) swap every Qwen2RMSNorm for a
    functionally-identical LlamaRMSNorm (same forward: x*rsqrt(mean(x^2)+eps)*w),
    and (2) register Qwen2ForCausalLM under model_utils.LLAMA_MODEL so the
    isinstance / model_type checks pass. The one genuine architectural
    difference — Qwen's q/k/v BIAS — is handled by R1 (input-side rotation leaves
    the output bias correct) + our R2 v_proj-bias rotation in _per_head_hadamard_r2.
    Returns the number of RMSNorm modules converted (0 => not a Qwen model)."""
    import transformers
    from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaForCausalLM
    qwen2 = getattr(transformers.models, "qwen2", None)
    if qwen2 is None or not isinstance(model, qwen2.modeling_qwen2.Qwen2ForCausalLM):
        return 0
    Qwen2RMSNorm = qwen2.modeling_qwen2.Qwen2RMSNorm
    n = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if isinstance(child, Qwen2RMSNorm):
                eps = getattr(child, "variance_epsilon", 1e-6)
                ln = LlamaRMSNorm(child.weight.shape[0], eps=eps)
                ln.weight.data = child.weight.data.clone()
                ln.to(child.weight.device, child.weight.dtype)
                setattr(mod, name, ln)
                n += 1
    # Register Qwen under LLAMA_MODEL so isinstance()/model_type dispatch treats
    # it as Llama (submodule names already match). Patch on the imported module.
    import model_utils
    if not isinstance(model_utils.LLAMA_MODEL, tuple):
        model_utils.LLAMA_MODEL = (model_utils.LLAMA_MODEL,
                                   qwen2.modeling_qwen2.Qwen2ForCausalLM)
    print(f"QuaRot: adapted Qwen2 for the Llama rotation path "
          f"(converted {n} Qwen2RMSNorm -> LlamaRMSNorm; q/k/v bias handled by "
          f"R1 input-side + R2 v_proj-bias fix)")
    return n


def apply_quarot(model, fp32_had: bool = True, use_gqa_r2: bool = True):
    """
    Rotate `model` in-place (R1 + R2 + R4 online Hadamard on down_proj). Weight
    changes are NOT reversible — load a fresh model if you need the original.

    use_gqa_r2=True (default): bypass QuaRot's stock `rotate_ov_proj` (which
    pairs per-head V with a FULL Hadamard on o_proj input — relies on an
    online hook QuaRot adds elsewhere, and breaks under GQA anyway). Run our
    own GQA-aware R2 instead: per-head head_dim×head_dim Hadamard on both
    v_proj output and o_proj input, mathematically clean for MHA and GQA.
    """
    _ensure_quarot_on_path()
    import rotation_utils
    import utils as quarot_utils

    # Qwen2 (e.g. Qwen2.5-14B): adapt to QuaRot's Llama-only path BEFORE any
    # model_type dispatch (fuse_layer_norms/rotate_model call get_model_type).
    # No-op for Llama. See _adapt_qwen_for_quarot for the QKV-bias handling.
    _adapt_qwen_for_quarot(model)

    # Always disable QuaRot's broken rotate_ov_proj — we run our own R2 below.
    if use_gqa_r2:
        rotation_utils.rotate_ov_proj = lambda *a, **kw: None

    args = _make_args(rotate_mode="hadamard", fp32_had=fp32_had)

    # QuaRot internally moves the model to CPU to save GPU memory during the
    # rotation, but doesn't restore the device. Capture the original target
    # device so we can put the whole model back at the end.
    orig_device = next(model.parameters()).device

    # Llama-3.2-1B / 3B use tied word embeddings (lm_head.weight is the same
    # tensor as model.embed_tokens.weight). QuaRot rotates them separately —
    # if they share storage, the second rotation overwrites the first and the
    # model produces garbage (PPL ~2M). Untie before rotating.
    if getattr(model.config, "tie_word_embeddings", False) or (
        model.lm_head.weight.data_ptr()
        == model.model.embed_tokens.weight.data_ptr()
    ):
        model.lm_head.weight = nn.Parameter(
            model.model.embed_tokens.weight.detach().clone()
        )
        model.config.tie_word_embeddings = False
        print("QuaRot: untied lm_head from embed_tokens for independent rotation")

    # R1 prep: fold RMSNorm scales into following Linears.
    rotation_utils.fuse_layer_norms(model)

    # R1 + R2: apply offline rotations to all relevant Linear weights.
    rotation_utils.rotate_model(model, args)

    try:
        quarot_utils.cleanup_memory(verbos=False)
    except Exception:
        pass

    # Move everything (params + non-persistent buffers like rotary inv_freq)
    # back onto the original device. Without this, forward() crashes with a
    # cuda/cpu device mismatch inside rotary_emb.
    model.to(orig_device)

    # R2 (GQA-aware): per-head Hadamard on v_proj output and o_proj input,
    # using the same head_dim×head_dim H on both sides so the rotation
    # algebraically cancels under repeat_kv (works for both MHA and GQA).
    if use_gqa_r2:
        _per_head_hadamard_r2(model)

    # R4: online Hadamard on every down_proj input.
    r4_hooks = []
    n_down = 0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and name.endswith("down_proj"):
            r4_hooks.append(_DownProjHadamardHook(module, fp32=fp32_had))
            n_down += 1
    print(f"QuaRot: rotated model (R1+R2), registered R4 online Hadamard on "
          f"{n_down} down_proj layers")
    return r4_hooks
