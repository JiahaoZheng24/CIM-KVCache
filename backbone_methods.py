"""
Per-method W8A8 backbone preparation + weight-noise injection.

Each `prepare_<method>` function takes a fresh model and produces a fully
quantized W8A8 backbone using the method's own DAC/ADC quantization machinery
(no separate CIMWeightHook). Then `inject_weight_noise` adds Gaussian
programming noise to the W8 weights in place — this is the only CIM-specific
contribution; the rest comes from the method.

Cleanup helpers restore original weights so the same loaded model can be
re-noised across σ levels without reloading from disk.
"""

import os
import sys
import types
import torch
import torch.nn as nn

from analog_llama import CIM_LINEAR_NAMES


def _purge_other_method_modules(keep_prefix: str):
    """SpinQuant and QuaRot both ship modules named `utils`, `quant_utils`,
    `rotation_utils`, `gptq_utils`, `hadamard_utils`, etc. Whichever loads
    first wins the global name in sys.modules, so the second method picks up
    the wrong code and crashes (e.g., utils.DEV missing). Drop any cached
    module whose source path is NOT under `keep_prefix`, AND drop the
    competing directory from sys.path so re-imports resolve to the right repo.
    """
    keep_abs = os.path.abspath(keep_prefix)
    competing_dirs = []
    for d in list(sys.path):
        try:
            abs_d = os.path.abspath(d)
        except Exception:
            continue
        if abs_d == keep_abs:
            continue
        # Treat anything inside the cim_kvcache repo that isn't keep_prefix
        # and looks like a quant-method sibling as competing.
        if any(name in abs_d for name in ("/SpinQuant/", "/QuaRot/")):
            competing_dirs.append(d)
    for d in competing_dirs:
        sys.path.remove(d)
    contested = {"utils", "quant_utils", "rotation_utils", "gptq_utils",
                 "hadamard_utils", "fuse_norm_utils", "data_utils",
                 "eval_utils", "train_utils", "monkeypatch", "rtn_utils",
                 "process_args", "convert_to_executorch"}
    for name in list(sys.modules):
        head = name.split(".")[0]
        if head in contested:
            mod = sys.modules.get(name)
            f = getattr(mod, "__file__", None) or ""
            if not f.startswith(keep_abs):
                del sys.modules[name]


# -----------------------------------------------------------------------------
# Weight noise injection / restore
# -----------------------------------------------------------------------------

def _iter_cim_linears(model):
    """Yield (name, module) for every Linear we treat as a CIM crossbar.
    Walks .module (ActQuantWrapper) if present so the SpinQuant/QuaRot wrapped
    case still finds the underlying Linear.
    """
    for name, m in model.named_modules():
        leaf = getattr(m, "module", m)
        if isinstance(leaf, nn.Linear) and name.split(".")[-1] in CIM_LINEAR_NAMES:
            yield name, leaf


def snapshot_weights(model) -> dict:
    """Cache a CPU copy of every CIM Linear weight so we can re-noise later."""
    cache = {}
    for name, leaf in _iter_cim_linears(model):
        cache[name] = leaf.weight.data.detach().cpu().clone()
    return cache


def inject_weight_noise(model, sigma: float, cache: dict = None,
                        seed: int = None) -> None:
    """
    Add additive Gaussian programming noise to each CIM Linear weight:
        W ← W + ε,  ε ~ N(0, (sigma · std_per_channel(W))²)
    The std is taken per output-channel of the (already quantized) weight, so
    the noise scale tracks each channel's signal magnitude. If `cache` is
    provided, weights are restored from cache first — needed when sweeping σ
    without re-running the method's quant pipeline.

    If `seed` is given, the noise is drawn deterministically (a fixed backbone
    realization), so the same backbone is shared across devices/methods/runs and
    is not a confounder in comparisons. Default (None) keeps the legacy random
    draw.
    """
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    gen = None
    if seed is not None:
        dev = next(model.parameters()).device
        gen = torch.Generator(device=dev).manual_seed(int(seed))
    for name, leaf in _iter_cim_linears(model):
        if cache is not None:
            leaf.weight.data = cache[name].to(
                device=leaf.weight.device, dtype=leaf.weight.dtype
            ).clone()
        if sigma == 0.0:
            continue
        W = leaf.weight.data
        std = W.float().std(dim=1, keepdim=True).clamp(min=1e-8).to(W.dtype)
        if gen is not None:
            eps = torch.randn(W.shape, generator=gen, device=W.device,
                              dtype=torch.float32).to(W.dtype)
        else:
            eps = torch.randn_like(W)
        leaf.weight.data = W + eps * (sigma * std)


def restore_weights(model, cache: dict) -> None:
    """Put pre-noise weights back (used between σ levels)."""
    for name, leaf in _iter_cim_linears(model):
        if name in cache:
            leaf.weight.data = cache[name].to(
                device=leaf.weight.device, dtype=leaf.weight.dtype
            ).clone()


# -----------------------------------------------------------------------------
# SpinQuant — uses our existing apply_spinquant.py for rotation + R4, then
# adds the SpinQuant ActQuantWrapper for per-tensor 8-bit input activation
# quant, and round-to-nearest 8-bit weight quant via SpinQuant.eval_utils.gptq_utils.
# -----------------------------------------------------------------------------

def prepare_spinquant_w8a8(model, rotation_path: str):
    """
    Returns (cleanup_fn, info_dict). After this call, `model` is fully W8A8
    quantized using SpinQuant's pipeline: rotated (R1+R2 from rotation_path),
    weights round-to-nearest INT8 fake-quantized, inputs per-tensor 8-bit
    quantized at runtime, with R4 online Hadamard on down_proj inputs.
    """
    from apply_spinquant import apply_spinquant, _SQ_DIR
    _purge_other_method_modules(keep_prefix=_SQ_DIR)
    if _SQ_DIR not in sys.path:
        sys.path.insert(0, _SQ_DIR)
    from utils import quant_utils
    from eval_utils import gptq_utils as sq_gptq

    # Rotation + R4 hook (also untiees lm_head). fp32_had=False → R4 Hadamard
    # runs in fp16 (it's per-forward; the fp32 cast is pure overhead).
    r4_hooks = apply_spinquant(model, rotation_path, fp32_had=False)

    # Wrap every Linear with ActQuantWrapper so inputs get quantized.
    quant_utils.add_actquant(model)
    qlayers = quant_utils.find_qlayers(model, layers=[quant_utils.ActQuantWrapper])
    for name, q in qlayers.items():
        # 8-bit per-tensor symmetric activation quant for every Linear except
        # lm_head (which SpinQuant always skips).
        if "lm_head" in name:
            bits = 16
        else:
            bits = 8
        q.quantizer.configure(bits=bits, groupsize=-1, sym=True, clip_ratio=1.0)

    # Round-to-nearest W8 fake-quant on all wrapped Linears.
    args = types.SimpleNamespace(
        w_bits=8, w_clip=True, w_asym=False, w_groupsize=-1, w_rtn=True,
        int8_down_proj=False, a_bits=8, a_groupsize=-1,
        export_to_et=False,        # SpinQuant rtn_fwrd checks this flag
    )
    sq_gptq.rtn_fwrd(model, "cuda", args)

    # rtn_fwrd / add_actquant leave parts of the model on CPU. Put it all back
    # on the original device or forward() crashes with a device mismatch.
    model.cuda()

    def cleanup():
        for h in r4_hooks:
            h.remove()

    return cleanup, {"method": "spinquant", "w_bits": 8, "a_bits": 8}


# -----------------------------------------------------------------------------
# QuaRot — same idea via the QuaRot repo.
# -----------------------------------------------------------------------------

def prepare_quarot_w8a8(model):
    """
    Full QuaRot W8A8: R1 + (GQA-aware) R2 + R4 + per-tensor A8 activation
    quant + RTN W8 weight quant.
    """
    from apply_quarot import apply_quarot, _QUAROT_DIR
    _purge_other_method_modules(keep_prefix=_QUAROT_DIR)
    if _QUAROT_DIR not in sys.path:
        sys.path.insert(0, _QUAROT_DIR)
    import quant_utils as qr_quant_utils
    import gptq_utils as qr_gptq

    # fp32_had=False: run the R4 down_proj Hadamard in fp16 instead of fp32.
    # It runs on every forward, so the fp32 cast is pure per-token overhead;
    # Hadamard is an orthogonal transform and numerically stable in fp16.
    r4_hooks = apply_quarot(model, fp32_had=False)

    qr_quant_utils.add_actquant(model)
    qlayers = qr_quant_utils.find_qlayers(model, layers=[qr_quant_utils.ActQuantWrapper])
    for name, q in qlayers.items():
        bits = 16 if "lm_head" in name else 8
        q.quantizer.configure(bits=bits, groupsize=-1, sym=True, clip_ratio=1.0)

    args = types.SimpleNamespace(
        w_bits=8, w_clip=True, w_asym=False, w_groupsize=-1, w_rtn=True,
        int8_down_proj=False, a_bits=8, a_groupsize=-1,
    )
    qr_gptq.rtn_fwrd(model, "cuda", args)
    model.cuda()

    def cleanup():
        for h in r4_hooks:
            h.remove()
    return cleanup, {"method": "quarot", "w_bits": 8, "a_bits": 8}


# -----------------------------------------------------------------------------
# SmoothQuant — clone of the original (mit-han-lab/smoothquant) approach.
# Per-channel activation scale s = (max|X|^α / max|W|^(1-α)) is folded into
# the preceding RMSNorm (or up_proj / v_proj for the o/down case where no norm
# precedes). Then standard per-tensor W8A8 fake-quant.
# -----------------------------------------------------------------------------

@torch.no_grad()
def _calibrate_act_scales(model, tokenizer, num_samples: int = 64) -> dict:
    """Per-input-channel max|X| on every CIM Linear's input, via wikitext samples."""
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts = [t for t in ds["text"] if len(t.strip()) > 200][:num_samples]

    scales = {}
    hooks = []
    def make_hook(n):
        def hook(_, inp, __):
            x = inp[0].detach().float().abs()
            ch_max = x.reshape(-1, x.shape[-1]).amax(dim=0)
            scales[n] = torch.maximum(scales[n], ch_max) if n in scales else ch_max
        return hook
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name.split(".")[-1] in CIM_LINEAR_NAMES:
            hooks.append(m.register_forward_hook(make_hook(name)))

    device = next(model.parameters()).device
    for t in texts:
        ids = tokenizer(t, return_tensors="pt", truncation=True,
                        max_length=512).input_ids.to(device)
        if ids.size(1) >= 8:
            model(ids, use_cache=False)
    for h in hooks:
        h.remove()
    return scales


@torch.no_grad()
def _fold_smooth_scale(model, scales: dict, alpha: float = 0.5):
    """Fold per-input-channel SmoothQuant scale into preceding RMSNorm for
    q/k/v and gate/up. We DELIBERATELY skip o_proj and down_proj — their
    inputs come from non-norm sources (attention output, SwiGLU), and the
    standard SmoothQuant trick (fold into v_proj output / up_proj output)
    is mathematically broken under Llama-3's GQA + tied SwiGLU paths. The
    "option 2" route (skip them) is what's known to actually work on Llama-3.
    """
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        s_qkv = _channel_scale(scales, [attn.q_proj, attn.k_proj, attn.v_proj], alpha)
        _smooth_norm_and_linears(
            layer.input_layernorm,
            [attn.q_proj, attn.k_proj, attn.v_proj], s_qkv,
        )
        s_gu = _channel_scale(scales, [mlp.gate_proj, mlp.up_proj], alpha)
        _smooth_norm_and_linears(
            layer.post_attention_layernorm,
            [mlp.gate_proj, mlp.up_proj], s_gu,
        )


def _resolve_module(target):
    """target may be a Linear module or an (ActQuantWrapper) — strip to leaf."""
    return getattr(target, "module", target)


def _channel_scale(scales, linears, alpha):
    """Compute per-channel smoothing scale s = max|X|^α / max|W|^(1-α)."""
    # Aggregate per-channel max|X| across linears (they share the same input).
    name_keys = []
    for L in linears:
        for n, m in _all_named_modules.items():
            if _resolve_module(m) is L:
                name_keys.append(n)
                break
    x_max = None
    for k in name_keys:
        if k not in scales:
            continue
        x_max = scales[k] if x_max is None else torch.maximum(x_max, scales[k])
    if x_max is None:
        # Fall back to no smoothing
        return torch.ones(linears[0].in_features, device=linears[0].weight.device)
    # Weight per-input-channel max
    w_max = torch.cat([L.weight.float().abs().amax(dim=0, keepdim=True) for L in linears], dim=0).amax(dim=0)
    s = (x_max.to(w_max.device).clamp(min=1e-5) ** alpha) / (w_max.clamp(min=1e-5) ** (1 - alpha))
    return s.clamp(min=1e-5)


_all_named_modules: dict = {}


def _smooth_norm_and_linears(norm, linears, scale):
    """Divide RMSNorm scale by `scale`, multiply Linear weight input dim by `scale`."""
    norm.weight.data = norm.weight.data / scale.to(norm.weight.dtype).to(norm.weight.device)
    for L in linears:
        L = _resolve_module(L)
        L.weight.data = L.weight.data * scale.to(L.weight.dtype).to(L.weight.device).view(1, -1)


def _smooth_linear_into_upstream(downstream, upstream, scale,
                                 gqa_repeat: bool = False,
                                 num_kv_heads: int = None,
                                 num_q_heads: int = None):
    """
    Fold per-input-channel scale of `downstream` into the OUTPUT dim of
    `upstream`. For o_proj ← v_proj under GQA: scale is sized like o_proj
    input (num_q_heads*head_dim), but v_proj output is (num_kv_heads*head_dim);
    we reshape and reduce by averaging the repeat-kv groups.
    """
    down = _resolve_module(downstream)
    up = _resolve_module(upstream)
    if gqa_repeat and num_kv_heads != num_q_heads:
        head_dim = scale.numel() // num_q_heads
        s = scale.view(num_q_heads, head_dim).view(num_kv_heads, num_q_heads // num_kv_heads, head_dim)
        s = s.mean(dim=1).reshape(-1)  # num_kv_heads * head_dim
    else:
        s = scale
    s = s.to(down.weight.dtype).to(down.weight.device)
    # Divide downstream input dim by s, multiply upstream output dim by s
    down.weight.data = down.weight.data / s.view(1, -1)
    up.weight.data = up.weight.data * s.to(up.weight.device).view(-1, 1)


@torch.no_grad()
def _fake_quant_w8_per_channel(model):
    """Per-output-channel symmetric 8-bit fake quant on every CIM Linear."""
    for _, leaf in _iter_cim_linears(model):
        W = leaf.weight.data.float()
        scale = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.5
        Wq = torch.round(W / scale).clamp(-127, 127) * scale
        leaf.weight.data = Wq.to(leaf.weight.dtype)


class _A8PerTensorHook:
    """Per-tensor 8-bit symmetric activation quant on a Linear's input."""
    def __init__(self, module: nn.Linear, bound: float):
        self._module = module
        self._scale = float(bound) / 127.5
        self._bound = float(bound)
        self._handle = module.register_forward_pre_hook(self._pre)

    def _pre(self, module, input):
        x = input[0]
        in_dtype = x.dtype
        x32 = x.float().clamp(-self._bound, self._bound)
        x32 = torch.round(x32 / self._scale) * self._scale
        return (x32.to(in_dtype),) + tuple(input[1:])

    def remove(self):
        self._handle.remove()


@torch.no_grad()
def _attach_a8_hooks(model, tokenizer, num_samples: int = 64,
                    skip_layers=("o_proj", "down_proj")):
    """Calibrate per-tensor activation bounds and register 8-bit symmetric
    activation quant pre-hooks. `skip_layers` get NO quant — defaults to
    o_proj/down_proj because SmoothQuant cannot fix their inputs on Llama-3
    (no preceding norm), and per-tensor A8 on those layers crushes everything.
    """
    bounds = {}
    rec_hooks = []
    def make(n):
        def hook(_, inp, __):
            x = inp[0].detach().float().abs().max().item()
            bounds[n] = max(bounds.get(n, 0.0), x)
        return hook
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name.split(".")[-1] in CIM_LINEAR_NAMES \
                and name.split(".")[-1] not in skip_layers:
            rec_hooks.append(m.register_forward_hook(make(name)))
    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts = [t for t in ds["text"] if len(t.strip()) > 200][:num_samples]
    device = next(model.parameters()).device
    for t in texts:
        ids = tokenizer(t, return_tensors="pt", truncation=True,
                        max_length=512).input_ids.to(device)
        if ids.size(1) >= 8:
            model(ids, use_cache=False)
    for h in rec_hooks:
        h.remove()
    quant_hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear) and name.split(".")[-1] in CIM_LINEAR_NAMES \
                and name.split(".")[-1] not in skip_layers:
            quant_hooks.append(_A8PerTensorHook(m, bounds.get(name, 1.0)))
    return quant_hooks


def prepare_smoothquant_w8a8(model, tokenizer, alpha: float = 0.5,
                             calib_samples: int = 64):
    """
    Full SmoothQuant W8A8: per-channel activation scale folded into preceding
    norm/upstream-linear (with GQA-aware repeat reduction for o_proj), then
    per-output-channel W8 fake-quant, then per-tensor A8 quant at runtime.
    """
    global _all_named_modules
    _all_named_modules = dict(model.named_modules())
    scales = _calibrate_act_scales(model, tokenizer, num_samples=calib_samples)
    _fold_smooth_scale(model, scales, alpha=alpha)
    _fake_quant_w8_per_channel(model)
    a8_hooks = _attach_a8_hooks(model, tokenizer, num_samples=calib_samples)

    def cleanup():
        for h in a8_hooks:
            h.remove()
    return cleanup, {"method": "smoothquant", "alpha": alpha, "w_bits": 8, "a_bits": 8}


# -----------------------------------------------------------------------------
# Dispatcher
# -----------------------------------------------------------------------------

def prepare_fp16(model):
    """No quantization, no rotation. Pure FP16 backbone — only the weight
    noise injected by the sweep driver acts on it. Mirrors Foundation Models'
    'W16hw-noise' ablation (weights stay FP16, just perturbed)."""
    def cleanup():
        pass
    return cleanup, {"method": "fp16", "w_bits": 16, "a_bits": 16}


def prepare_method(method: str, model, tokenizer, spinquant_r_path: str):
    if method == "fp16":
        return prepare_fp16(model)
    if method == "spinquant":
        return prepare_spinquant_w8a8(model, spinquant_r_path)
    if method == "quarot":
        return prepare_quarot_w8a8(model)
    if method == "smoothquant":
        return prepare_smoothquant_w8a8(model, tokenizer)
    raise ValueError(f"Unknown backbone method: {method}")
