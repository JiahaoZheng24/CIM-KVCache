import os
import torch

# Faithful KV-quant baselines (KIVI / KVQuant) ported from the official repos,
# adapted to this k_proj/v_proj hook interface. The simplified "kivi"/"kvquant"
# paths below come from early exploration; the paper's baselines use the
# *_faithful methods, which call into this module.
from baselines_kv import (kivi_fakequant, kvquant_fakequant, metadata_overhead)


# --------------------------------------------------------------------------- #
# NeFT device noise model (Qin et al., "NeFT: Negative Feedback Training",
# github.com/YifanQin-ND/NeFT_CIM). Additive Gaussian on stored values; the
# mid-magnitude band (0.25, 0.75)·max|·| gets s_rate× more noise (intermediate
# conductance states are noisier), and `variation` is power-normalized across
# devices so it is comparable. RRAM1 (s_rate=1) reduces to uniform additive
# noise. Used for BOTH the rotation crossbar (Q) and the KV storage cells.
# --------------------------------------------------------------------------- #
_NEFT_S_FACTOR = {"RRAM1": 1, "FeFET2": 2, "RRAM4": 4, "FeFET6": 6}


def _neft_cell_factor(weight_bit: int, device_bit: int = 2) -> float:
    """NeFT sqrt(var1)/var2 scalar: a weight_bit value spread over
    weight_bit//device_bit cells of device_bit each accumulates per-cell
    conductance noise weighted by place value. Falls back to 1-bit cells when
    weight_bit is not divisible by device_bit (e.g. the 3-bit codebook)."""
    if weight_bit % device_bit != 0:
        device_bit = 1
    n = max(1, weight_bit // device_bit)
    var1 = sum(2 ** (2 * i * device_bit) for i in range(n))
    var2 = sum(2 ** (i * device_bit) for i in range(n))
    return (var1 ** 0.5) / var2


def _neft_apply(x: torch.Tensor, variation: float, device: str,
                weight_bit: int, device_bit: int = 2) -> torch.Tensor:
    """Add NeFT device noise to x and return x + noise. full-scale = per-tensor
    max|x|; mid-band (0.25,0.75)·scale gets s_rate× noise; power-normalized so
    `variation` is comparable across devices."""
    if variation <= 0:
        return x
    s_rate = _NEFT_S_FACTOR.get(device, 1)
    var = variation / ((s_rate ** 2) * 0.4 + 0.6) ** 0.5
    scale = x.abs().max().clamp(min=1e-8)
    std = _neft_cell_factor(weight_bit, device_bit) * scale * var
    r = x.abs() / scale
    mask = ((r > 0.25) & (r < 0.75)).to(x.dtype)
    noise = torch.randn_like(x) * std
    return x + noise * (mask * s_rate + (1.0 - mask))


def _load_calibration_texts(tokenizer, num_samples: int, seq_len: int = 512, device=None):
    """
    Load real text samples from lambada for calibration.
    Returns list of tokenized input_ids tensors.
    """
    from datasets import load_dataset      # lazy: keeps the pure-math helpers
    dataset = load_dataset("lambada", split="validation", trust_remote_code=True)
    texts = [ex["text"] for ex in dataset.select(range(min(num_samples, len(dataset))))]
    result = []
    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=seq_len)
        input_ids = enc["input_ids"].to(device)
        if input_ids.shape[1] > 1:
            result.append(input_ids)
    return result


def calibrate_kv_bounds_per_channel(model, tokenizer, num_samples: int = 64,
                                    targets=("k_proj", "v_proj")) -> dict:
    """
    Per-output-channel abs-max calibration of k_proj / v_proj outputs.
    Returns {layer_full_name: bound_tensor[C]} for static per-channel KV quant.
    """
    print(f"Running per-channel KV calibration ({num_samples} samples)...")
    bounds = {}
    hooks = []

    def make_hook(name):
        def hook_fn(module, inp, out):
            x = out.detach().float().abs()
            ch = x.reshape(-1, x.shape[-1]).amax(dim=0)  # [C]
            bounds[name] = torch.maximum(bounds[name], ch) if name in bounds else ch
        return hook_fn

    for name, module in model.named_modules():
        if name.split(".")[-1] in targets:
            hooks.append(module.register_forward_hook(make_hook(name)))

    device = next(model.parameters()).device
    for input_ids in _load_calibration_texts(tokenizer, num_samples, device=device):
        model(input_ids, use_cache=False)
    for h in hooks:
        h.remove()
    print(f"Calibrated per-channel KV bounds for {len(bounds)} layers")
    return bounds


def _quant_per_channel(x: torch.Tensor, bound: torch.Tensor, bits: int) -> torch.Tensor:
    """Static per-channel symmetric quant. bound: [C] (last-dim channels)."""
    qmax = 2 ** (bits - 1) - 0.5
    in_dtype = x.dtype
    x32 = x.float()
    b = bound.to(x32.device).float().clamp(min=1e-8)
    scale = b / qmax
    q = torch.round(torch.minimum(torch.maximum(x32, -b), b) / scale) * scale
    return q.to(in_dtype)


def _quant_per_token(x: torch.Tensor, bits: int) -> torch.Tensor:
    """Dynamic per-token symmetric quant: one scale per (…, token), over channels."""
    qmax = 2 ** (bits - 1) - 0.5
    in_dtype = x.dtype
    x32 = x.float()
    b = x32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)  # [...,1]
    scale = b / qmax
    q = torch.round(x32 / scale) * scale
    return q.to(in_dtype)


# --------------------------------------------------------------------------- #
# TurboQuant (arXiv 2504.19874), faithful (complete) version. Per-token
# Randomized Hadamard rotation within head_dim → L2-normalize onto the unit
# sphere (store the per-vector norm) → quantize the coordinates with a DATA-FREE
# theoretical codebook. After rotation+L2-norm each coordinate (scaled by √d to
# unit variance) follows the exact finite-d marginal of a coordinate of a uniform
# random unit vector, density ∝ (1-x²/d)^((d-3)/2); the optimal scalar quantizer
# is the Lloyd-Max codebook of THAT density — a function of (head_dim, bits) only,
# no data. This restores TurboQuant's analytical optimality (the per-token
# std-standardization variant broke it) and is valid at head_dim=64 (we fit the
# exact marginal, not the large-d Gaussian limit). No QJL inner-product residual.
#
# Implemented as a fake-quant post-hook: rotate → normalize → quant → de-norm →
# un-rotate, returning k̂/v̂ in the ORIGINAL space, so attention math is unchanged
# and it composes with the QuaRot backbone. Two ablation axes are kept for the
# A/B: normalize ∈ {l2 (faithful), std (the old per-token variant)};
# codebook ∈ {theoretical (data-free), calibrated (fit on real coords)}.
# --------------------------------------------------------------------------- #

def _hadamard_orthogonal(d: int, seed: int = 0) -> torch.Tensor:
    """Randomized Hadamard M = (H ⊙ s)/√d, orthogonal (M^T M = I). d power of 2."""
    H = torch.ones(1, 1)
    while H.shape[0] < d:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    H = H[:d, :d]
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (d,), generator=g).float() * 2 - 1)  # Rademacher
    return (H * s.unsqueeze(0)) / (d ** 0.5)


def _tq_quant_coords(u: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """Nearest-level lookup against a sorted Lloyd-Max codebook."""
    bnd = 0.5 * (levels[1:] + levels[:-1]).to(u.device)
    idx = torch.bucketize(u, bnd)
    return levels.to(u.device)[idx]


# --- QJL: 1-bit quantized-JL de-biasing of the residual (TurboQuant stage 2) ---
# The MSE codebook (_tq_quant_coords) is distortion-optimal but BIASED for inner
# products, which is what attention scores q·k are -> retrieval suffers. TurboQuant's
# second stage stores a 1-bit SIGN sketch of the residual r = z - z_mse under a
# fixed Gaussian JL map S (m x d). For s ~ N(0,I_d): E[(s·q) sign(s·r)] =
# sqrt(2/pi)·<q,r>/||r||, so <q,r> ≈ sqrt(pi/2)·(||r||/m)·<Sq, sign(Sr)>, an
# UNBIASED estimator. It is LINEAR in q, hence equals <q, r_hat> with
#   r_hat = sqrt(pi/2)·(||r||/m)·S^T sign(S r)   (a d-vec depending only on the key)
# so we reconstruct z_hat = z_mse + r_hat in coord space and run normal attention
# (numerically identical to score-level QJL) -- NO attention-kernel surgery. S is
# data-free (fixed seed) and the sketch is 1-bit -> K stays zero-data and the
# de-biasing lives in a binary, crossbar-native representation.
_QJL_CACHE = {}
def _qjl_matrix(m: int, d: int, seed: int = 0) -> torch.Tensor:
    k = (m, d, seed)
    if k not in _QJL_CACHE:
        g = torch.Generator().manual_seed(1234567 + seed)
        _QJL_CACHE[k] = torch.randn(m, d, generator=g)        # iid N(0,1) JL map
    return _QJL_CACHE[k]

_SQRT_HALF_PI = (3.141592653589793 / 2) ** 0.5
def _qjl_residual(z: torch.Tensor, z_mse: torch.Tensor, m: int) -> torch.Tensor:
    """Unbiased QJL reconstruction of the residual r = z - z_mse (last dim = d)."""
    d = z.shape[-1]
    S = _qjl_matrix(m, d).to(z.device, z.dtype)
    r = z - z_mse
    sketch = torch.sign(r @ S.t())                            # [..., m] 1-bit sign
    rnorm = r.norm(dim=-1, keepdim=True).clamp(min=1e-12)     # [..., 1] stored scalar
    c = _SQRT_HALF_PI * rnorm / m
    return c * (sketch @ S)                                   # c · S^T sign(S r)


def _dac_quantize(x: torch.Tensor, bits: int, dim: int = -1) -> torch.Tensor:
    """Symmetric uniform mid-tread fake-quant of the analog-MVM INPUT (the DAC on
    the crossbar wordlines). scale = per-`dim` amax / qmax. bits<=0 → no-op
    (pass-through, so the default reproduces the prior digital-matmul behaviour)."""
    if not bits or bits <= 0:
        return x
    qmax = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=dim, keepdim=True).clamp(min=1e-8) / qmax
    return torch.clamp(torch.round(x / scale), -qmax, qmax) * scale


def _fit_lloyd_max(samples: torch.Tensor, bits: int, iters: int = 50,
                   max_fit: int = 4_000_000) -> torch.Tensor:
    """Fit a 2^bits-level Lloyd-Max (1-D k-means) codebook to `samples`."""
    s = samples.float().flatten()
    if s.numel() > max_fit:                                 # cap for torch.quantile
        idx = torch.randint(0, s.numel(), (max_fit,))
        s = s[idx]
    K = 2 ** bits
    edges = torch.quantile(s, torch.linspace(0, 1, K + 1))
    levels = 0.5 * (edges[:-1] + edges[1:])
    for _ in range(iters):
        bnd = 0.5 * (levels[1:] + levels[:-1])
        idx = torch.bucketize(s, bnd)
        sums = torch.zeros(K).scatter_add_(0, idx, s)
        cnts = torch.zeros(K).scatter_add_(0, idx, torch.ones_like(s))
        levels = torch.where(cnts > 0, sums / cnts.clamp(min=1), levels)
    return torch.sort(levels)[0]


def _theoretical_coords(head_dim: int, n_samples: int = 400_000,
                        seed: int = 0) -> torch.Tensor:
    """Synthetic coordinates from the EXACT post-(rotation+L2-norm) marginal of a
    coordinate of a uniform random unit vector, scaled by √d to unit variance:
    u = √d · g/‖g‖, g ~ N(0, I_d). Exact for any d (no large-d Gaussian
    approximation), data-free — depends only on head_dim."""
    g = torch.Generator().manual_seed(seed)
    n_vec = max(1, n_samples // head_dim)
    x = torch.randn(n_vec, head_dim, generator=g)
    u = x / x.norm(dim=1, keepdim=True).clamp(min=1e-8) * (head_dim ** 0.5)
    return u.flatten()


def theoretical_codebook(head_dim: int, bits: int, seed: int = 0,
                         cache_dir: str = "codebooks") -> torch.Tensor:
    """Data-free TurboQuant codebook for (head_dim, bits): a 2^bits Lloyd-Max
    codebook fit to the exact unit-sphere coordinate marginal (_theoretical_coords).
    No model data → the faithful, data-free TurboQuant quantizer; identical for K
    and V (the ideal distribution is the same). Cached to disk by (d, bits)."""
    path = os.path.join(cache_dir, f"theoretical_d{head_dim}_b{bits}.pt")
    if os.path.exists(path):
        return torch.load(path)
    torch.manual_seed(seed)                  # make _fit_lloyd_max subsample det.
    levels = _fit_lloyd_max(_theoretical_coords(head_dim, seed=seed), bits)
    try:
        os.makedirs(cache_dir, exist_ok=True)
        torch.save(levels, path)
    except OSError:
        pass
    return levels


def _dist_stats(emp: torch.Tensor, ref: torch.Tensor, n_bins: int = 100) -> dict:
    """Distribution diagnostic: empirical std, excess kurtosis (0 = Gaussian),
    and histogram KL(emp ‖ theory). Quantifies how far real K/V coordinates are
    from the ideal unit-sphere marginal the data-free codebook assumes."""
    emp = emp.float(); ref = ref.float()
    lo = min(emp.min().item(), ref.min().item())
    hi = max(emp.max().item(), ref.max().item())
    he = torch.histc(emp, bins=n_bins, min=lo, max=hi); he = he / he.sum().clamp(min=1)
    hr = torch.histc(ref, bins=n_bins, min=lo, max=hi); hr = hr / hr.sum().clamp(min=1)
    eps = 1e-8
    kl = (he * ((he + eps).log() - (hr + eps).log())).sum().item()
    m, s = emp.mean(), emp.std().clamp(min=1e-8)
    kurt = (((emp - m) / s) ** 4).mean().item() - 3.0
    return {"std": emp.std().item(), "excess_kurtosis": kurt, "kl_to_theory": kl}


def calibrate_turboquant_codebooks(model, tokenizer, bits_list, head_dim=None,
                                   num_samples: int = 16, seed: int = 0,
                                   per_layer_cap: int = 200_000,
                                   normalize: str = "l2",
                                   codebook_mode: str = "theoretical",
                                   diagnostic: bool = True):
    """Build the TurboQuant rotation M + per-bit codebooks. Two axes:
      normalize     : "l2"  — faithful: rotate → L2-normalize onto unit sphere
                              (coords scaled by √d to unit variance).
                      "std" — old variant: subtract mean, divide std per token.
      codebook_mode : "theoretical" — data-free Lloyd-Max of the exact unit-sphere
                              marginal (theoretical_codebook); same for K and V.
                      "calibrated"  — Lloyd-Max fit on the REAL rotated coords
                              (separate K / V), under the chosen normalize.
                      "half"        — K data-free theoretical, V calibrated. The
                              rotation Gaussianizes K (kurt~0, KL~0) so its data-
                              free codebook is already lossless; V stays heavy-
                              tailed (kurt~2.2) so only V is calibrated. Keeps K
                              fully data-free, pays calibration only where it helps.
                      "half_pl"     — like "half" but V gets a SEPARATE calibrated
                              codebook PER LAYER (V's tail varies by depth). K stays
                              the single data-free table. Returns levels_v as a
                              {layer_name: levels} dict instead of one tensor.
    A forward pass over `num_samples` texts is still run (cheap) to collect the
    real coords for the empirical-vs-theory distribution diagnostic, regardless of
    codebook_mode. Returns (M, {bits: (levels_k, levels_v)}, diagnostic)."""
    # Seed all calibration RNG (codebook subsampling in the hook + _fit_lloyd_max)
    # so the codebook is IDENTICAL across processes/devices; otherwise σ=0 (pure
    # quantization) differs across jobs and confounds device comparisons.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cfg = model.config
    if head_dim is None:
        head_dim = getattr(cfg, "head_dim", None) or \
            cfg.hidden_size // cfg.num_attention_heads
    M = _hadamard_orthogonal(head_dim, seed)
    sqd = head_dim ** 0.5
    kbuf, vbuf = [], []
    # "half_pl": collect V coords PER LAYER (keyed by module name) so each layer
    # gets its own Lloyd-Max V codebook. K and all other modes are unaffected →
    # existing half/calibrated σ=0 codebooks stay bit-identical.
    per_layer_v = (codebook_mode == "half_pl")
    vbuf_pl: dict = {}
    # De-bias (KV_DEBIAS=1): subtract the module's WEIGHT BIAS (k/v_proj.bias — an
    # EXACT, data-independent per-channel constant) before rotate/normalize, so the
    # codebook is fit on the SAME de-biased coords the injector will quantize. Qwen
    # has q/k/v bias → this removes the offset that swamps TurboQuant's per-vector
    # L2 norm; Llama has bias=None → no-op → bit-identical to before. Superior to a
    # CALIBRATED mean (our earlier failed attempt): the bias is exact, so there is no
    # calibration-vs-eval mismatch and no single extra pass is needed (the bias is a
    # module attribute, available inside the hook).
    debias = os.environ.get("KV_DEBIAS", "0") == "1"

    def make_hook(is_key, name):
        buf = kbuf if is_key else vbuf
        def hook(mod, inp, out):
            o_full = out.float()
            if debias and getattr(mod, "bias", None) is not None:
                o_full = o_full - mod.bias.detach().float()    # subtract weight bias
            *lead, C = out.shape
            nh = C // head_dim
            y = o_full.reshape(*lead, nh, head_dim) @ M.to(out.device, torch.float32)
            if normalize == "l2":                          # faithful: unit sphere
                z = (y / y.norm(dim=-1, keepdim=True).clamp(min=1e-8) * sqd).flatten()
            else:                                          # old per-token standardize
                mu = y.mean(dim=-1, keepdim=True)
                sig = y.std(dim=-1, keepdim=True).clamp(min=1e-8)
                z = ((y - mu) / sig).flatten()
            if z.numel() > per_layer_cap:
                z = z[torch.randint(0, z.numel(), (per_layer_cap,), device=z.device)]
            if per_layer_v and not is_key:
                vbuf_pl.setdefault(name, []).append(z.detach().cpu())
            else:
                buf.append(z.detach().cpu())
        return hook

    hooks = []
    for n, m in model.named_modules():
        leaf = n.split(".")[-1]
        if leaf == "k_proj":
            hooks.append(m.register_forward_hook(make_hook(True, n)))
        elif leaf == "v_proj":
            hooks.append(m.register_forward_hook(make_hook(False, n)))
    texts = _load_calibration_texts(tokenizer, num_samples, seq_len=512,
                                    device=next(model.parameters()).device)
    with torch.no_grad():
        for ids in texts:
            model(ids)
    for h in hooks:
        h.remove()
    if debias:
        print("[KV_DEBIAS] codebook + diagnostic fit on WEIGHT-BIAS-de-biased coords.")
    means = {}                                             # bias read directly at inference

    K_coords = torch.cat(kbuf)
    # In half_pl the V coords live per-layer; pool them only for the diagnostic.
    V_coords = torch.cat(vbuf) if vbuf else \
        torch.cat([t for parts in vbuf_pl.values() for t in parts])
    codebooks = {}
    for b in bits_list:
        if codebook_mode == "theoretical":
            lt = theoretical_codebook(head_dim, b, seed=seed)
            codebooks[b] = (lt, lt.clone())                # data-free; K == V
        elif codebook_mode == "half":                      # K data-free, V calibrated
            codebooks[b] = (theoretical_codebook(head_dim, b, seed=seed),
                            _fit_lloyd_max(V_coords, b))
        elif codebook_mode == "half_pl":                   # K data-free, V per-layer
            v_pl = {name: _fit_lloyd_max(torch.cat(parts), b)
                    for name, parts in vbuf_pl.items()}
            codebooks[b] = (theoretical_codebook(head_dim, b, seed=seed), v_pl)
        else:
            codebooks[b] = (_fit_lloyd_max(K_coords, b), _fit_lloyd_max(V_coords, b))

    diag = {}
    if diagnostic:
        ref = _theoretical_coords(head_dim, seed=seed)
        diag = {"normalize": normalize, "codebook_mode": codebook_mode,
                "K": _dist_stats(K_coords, ref), "V": _dist_stats(V_coords, ref)}
        print(f"[TurboQuant dist diagnostic | normalize={normalize}] "
              f"K: std={diag['K']['std']:.3f} kurt={diag['K']['excess_kurtosis']:+.2f} "
              f"KL={diag['K']['kl_to_theory']:.4f} | "
              f"V: std={diag['V']['std']:.3f} kurt={diag['V']['excess_kurtosis']:+.2f} "
              f"KL={diag['V']['kl_to_theory']:.4f}  (KL→0 = matches data-free theory)")
    print(f"TurboQuant codebooks: bits={list(bits_list)} normalize={normalize} "
          f"codebook={codebook_mode} (K {K_coords.numel()} / V {V_coords.numel()} coords"
          f"{', DE-BIASED' if debias else ''})")
    return M, codebooks, diag, means            # means = pass-1 raw per-channel means


def _turboquant(x: torch.Tensor, M: torch.Tensor, head_dim: int,
                levels: torch.Tensor, noise: float = 0.0, q_noise: float = 0.0,
                noise_model: str = "uniform", device: str = "RRAM1",
                bits: int = 8, normalize: str = "l2",
                dac_bits: int = 0, accum_noise: float = 0.0,
                qjl_m: int = 0, is_key: bool = False,
                debias_mean: torch.Tensor = None) -> torch.Tensor:
    """Fake-quant a k_proj/v_proj output with TurboQuant. Returns x̂ in original
    space. Pipeline: per-token rotate → normalize → quant(levels) → de-norm →
    un-rotate.

    normalize="l2" (faithful): divide by the per-token L2 norm and scale by √d so
      coords have unit variance on the sphere; the stored scalar is the norm.
      `levels` is the data-free theoretical codebook (same for K and V).
    normalize="std" (old variant): subtract mean, divide std; stored scalars are
      (μ,σ). `levels` is the calibrated codebook.

    Analog KV-storage noise (`noise`=σ): the stored quantity is the quantized
    coordinate zhat (a codebook level). CIM read model: quant → +Gaussian(σ·
    full_scale) → re-quant, full_scale = max|levels| (codebook ADC full-scale).
    Normalization makes the coord space common across tokens/channels, so one
    full-scale matches the per-channel σ convention used by cim_perchannel."""
    in_dtype = x.dtype
    lead = x.shape[:-1]
    C = x.shape[-1]
    nh = C // head_dim
    sqd = head_dim ** 0.5
    # De-bias (KV_DEBIAS=1): `debias_mean` is the module's EXACT weight bias
    # (k/v_proj.bias), a data-independent per-channel constant. Subtract it BEFORE
    # rotate/normalize/quant so the symmetric sphere codebook spends its resolution
    # on the discriminative content, not on the bias offset that would swamp the
    # per-vector L2 norm; add it back after un-rotation → faithful k̂. Because the
    # bias is exact (not a calibrated estimate) there is no calib-vs-eval mismatch.
    # Qwen has q/k/v bias → removes the offset; Llama bias=None → dbm=None → no-op.
    # CIM: a static data-free per-channel offset (SRAM metadata), not a dynamic
    # zero-point like KIVI/KVQuant → keeps symmetric per-vector structure mappable.
    if debias_mean is not None:
        x = x.float() - debias_mean.to(x.device, torch.float32)
    Md = M.to(x.device, torch.float32)
    # Rotation crossbar (Q) device noise: one noisy Md reused for BOTH rotate
    # and un-rotate (same physical differential crossbar -> correlated). Q is
    # binary (±1/√d), so all entries sit at full-scale magnitude (edge states);
    # device type barely differentiates Q noise -- the device story lives in the
    # KV storage below.
    if q_noise > 0:
        if noise_model == "neft":
            Md = _neft_apply(Md, q_noise, device, weight_bit=1)
        else:
            Md = Md + torch.randn_like(Md) * (q_noise * Md.abs().max().clamp(min=1e-8))
    xr = x.float().reshape(*lead, nh, head_dim)
    # E1 forward read on the Q crossbar = analog MVM. Two non-idealities beyond
    # the conductance (q_noise) modeled above: (1) DAC on the wordline inputs
    # (finite input precision), (2) accumulation/integration noise on the column
    # current. The MVM's "ADC" is the downstream codebook quantizer (_tq_quant_
    # coords), so no separate output ADC here. Both default off → digital matmul.
    xr = _dac_quantize(xr, dac_bits, dim=-1)
    y = xr @ Md                                             # rotate within head_dim
    if accum_noise > 0:
        afs = y.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        y = y + torch.randn_like(y) * (accum_noise * afs)
    if normalize == "l2":                                  # faithful: unit sphere
        norm = y.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        z = y / norm * sqd
    else:                                                  # old per-token standardize
        mu = y.mean(dim=-1, keepdim=True)
        sig = y.std(dim=-1, keepdim=True).clamp(min=1e-8)
        z = (y - mu) / sig
    zhat = _tq_quant_coords(z, levels)
    # QJL stage 2 (K only): sketch the residual from the CLEAN quantized code,
    # so the 1-bit sketch is captured before any KV-storage read noise on the
    # MSE code (the sketch lives in its own 1-bit-robust cells).
    rhat = _qjl_residual(z, zhat, qjl_m) if (qjl_m > 0 and is_key) else None
    if noise > 0:                                           # KV storage read noise (z-space)
        if noise_model == "neft":
            zn = _neft_apply(zhat, noise, device, weight_bit=bits)
        else:
            fs = levels.abs().max().to(zhat.device, torch.float32).clamp(min=1e-8)
            zn = zhat + torch.randn_like(zhat) * (noise * fs)
        zhat = _tq_quant_coords(zn, levels)                # ADC re-reads noisy level
    if rhat is not None:
        zhat = zhat + rhat                                  # add unbiased QJL residual
    if normalize == "l2":
        yhat = zhat * norm / sqd                            # de-normalize
    else:
        yhat = zhat * sig + mu                              # de-standardize
    xhat = yhat @ Md.T                                      # un-rotate (same noisy Md)
    out = xhat.reshape(*lead, C)
    if debias_mean is not None:                             # restore the offset
        out = out + debias_mean.to(out.device, torch.float32)
    return out.to(in_dtype)


class KVCacheQuantHook:
    """
    Compare KV-cache quantization *schemes* on k_proj / v_proj outputs. All run
    on the same backbone; only the scheme differs:

      cim_perchannel : per-channel K + per-channel V (static calibrated bounds)
      kivi           : per-channel K + per-token V
      kvquant        : per-channel K + per-token V + dense-sparse (top-p% of
                       |x| kept in fp16, rest quantized)
      turboquant     : per-token head_dim rotation + standardize + Lloyd-Max
                       non-uniform codebook calibrated on the real post-rotation
                       distribution (separate K/V). Pass tq_M + tq_codebooks
                       (M, (levels_k, levels_v)) from calibrate_turboquant_codebooks.

    Per-channel K uses static calibrated bounds (matches a fixed per-channel
    ADC bound and works under autoregressive decode where a forward sees only
    new tokens). Per-token V is computed dynamically per forward. An optional
    additive `noise` models analog KV-storage read noise (quant → +Gaussian(σ·
    bound) → re-quant).
    """

    def __init__(self, model, method: str, k_bounds: dict, v_bounds: dict,
                 bits: int = 8, sparse_frac: float = 0.01, noise: float = 0.0,
                 tq_M=None, tq_codebooks=None, q_noise: float = 0.0,
                 noise_model: str = "uniform", device: str = "RRAM1",
                 normalize: str = "l2", dac_bits: int = 0,
                 accum_noise: float = 0.0, kvq_luts=None, tq_means=None):
        assert method in ("cim_perchannel", "kivi", "kvquant", "turboquant",
                          "kivi_faithful", "kvquant_faithful")
        self.model = model
        self.method = method
        self.k_bounds = k_bounds
        self.v_bounds = v_bounds
        self.bits = bits
        self.sparse_frac = sparse_frac
        # Analog KV-storage noise (additive). σ is relative to the same bound
        # used for that branch's quantization (per-channel bound for K and for
        # per-channel V; per-token amax for per-token V). Applied as a CIM read
        # model: quant → add Gaussian(σ·bound) → re-quant (ADC re-reads the
        # noisy stored level). noise=0 → pure quantization (original behaviour).
        self.noise = noise                # KV storage read noise (σ)
        # q_noise: rotation-crossbar (Q) device noise (turboquant only).
        # noise_model: "uniform" (RRAM1-equivalent) | "neft" (state-dependent).
        # device: NeFT device type RRAM1 / FeFET2 / RRAM4 / FeFET6 (s_rate).
        self.q_noise = q_noise
        self.noise_model = noise_model
        self.device = device
        self.normalize = normalize        # turboquant coord normalize: l2 | std
        # Rotation-crossbar (Q) analog-MVM non-idealities (turboquant only):
        #   dac_bits    : input DAC precision on the wordlines (0 = ideal/digital)
        #   accum_noise : σ of column-current/integration noise (relative to the
        #                 per-vector MVM-output amax). Both default off → the prior
        #                 digital-matmul behaviour, so existing results are intact.
        self.dac_bits = dac_bits
        self.accum_noise = accum_noise
        self._hooks = []
        # iso-hardware ablation (KV_ISO_HW=1): strip the fp16 side-channels a CIM
        # crossbar cannot store — KIVI's recent-token fp16 residual and KVQuant's
        # fp16 sparse outliers — so every baseline is compared at what the RRAM
        # array actually holds (uniform `bits`-bit only). Default off → faithful.
        self._iso_hw = os.environ.get("KV_ISO_HW", "0") == "1"
        # TurboQuant QJL stage-2 sketch dimension (KV_QJL_M, 0 = off). >0 turns on
        # the 1-bit QJL residual de-biasing on the K (score) path in _turboquant.
        self.qjl_m = int(os.environ.get("KV_QJL_M", "0"))
        # De-bias ablation (KV_DEBIAS=1): subtract the calibrated per-layer per-
        # channel mean before rotate/quant (helps bias models like Qwen). Needs
        # tq_means from calibrate_turboquant_codebooks. Default off → unchanged.
        self._debias = os.environ.get("KV_DEBIAS", "0") == "1"
        self._tq_means = tq_means
        # post-RoPE K quantization (KV_POSTROPE=1, turboquant only): the design-A
        # hardware rotates AFTER RoPE (M and RoPE don't commute), so K is quantized
        # in the M·RoPE space; the default eval path quantizes k_proj output = PRE
        # RoPE (design B). This flag relocates the K fake-quant to AFTER
        # apply_rotary_pos_emb to measure design A end-to-end (V has no RoPE →
        # unchanged, stays on the v_proj hook). Sanity run only (Llama, no bias).
        self._postrope = os.environ.get("KV_POSTROPE", "0") == "1"
        self._rope_orig = None       # saved apply_rotary_pos_emb for restore
        self._rope_mod = None

        if method == "turboquant":
            cfg = model.config
            self.head_dim = getattr(cfg, "head_dim", None) or \
                cfg.hidden_size // cfg.num_attention_heads
            if tq_M is None or tq_codebooks is None:
                raise ValueError("turboquant requires tq_M and tq_codebooks "
                                 "(from calibrate_turboquant_codebooks)")
            self._M = tq_M
            self._lk, self._lv = tq_codebooks            # calibrated K / V levels

        # Faithful KIVI / KVQuant baselines (baselines_kv.py). KIVI is tuning-free
        # (dynamic, no calibration); KVQuant needs the offline nuq LUTs for `bits`.
        self._kvq_luts = kvq_luts                        # dict(k_lut,v_lut,k_hi,k_lo)
        if method in ("kivi_faithful", "kvquant_faithful"):
            cfg = model.config
            self.head_dim = getattr(cfg, "head_dim", None) or \
                cfg.hidden_size // cfg.num_attention_heads
            if method == "kvquant_faithful" and kvq_luts is None:
                raise ValueError("kvquant_faithful requires kvq_luts "
                                 "(from calibrate_kvquant)")

    def _dense_sparse(self, x, quantized):
        """Keep the top sparse_frac of |x| elements in fp16, rest quantized."""
        if self.sparse_frac <= 0:
            return quantized
        flat = x.abs().flatten().float()
        k = max(1, int(flat.numel() * self.sparse_frac))
        thresh = torch.kthvalue(flat, flat.numel() - k + 1).values
        mask = x.abs() >= thresh
        return torch.where(mask, x, quantized)

    def _make_hook(self, name, is_key):
        bound = (self.k_bounds if is_key else self.v_bounds).get(name)

        if self.method == "turboquant":
            if is_key:
                levels = self._lk
            elif isinstance(self._lv, dict):     # half_pl: per-layer V codebook
                levels = self._lv[name]
            else:
                levels = self._lv
            def hook_fn(module, inp, out):
                # De-bias with the module's EXACT weight bias (KV_DEBIAS=1). Read at
                # call time straight off the module; None for Llama (no bias) → no-op.
                dbm = module.bias if (self._debias and
                                      getattr(module, "bias", None) is not None) else None
                return _turboquant(out, self._M, self.head_dim, levels,
                                   noise=self.noise, q_noise=self.q_noise,
                                   noise_model=self.noise_model,
                                   device=self.device, bits=self.bits,
                                   normalize=self.normalize,
                                   dac_bits=self.dac_bits,
                                   accum_noise=self.accum_noise,
                                   qjl_m=self.qjl_m, is_key=is_key,
                                   debias_mean=dbm)
            return hook_fn

        if self.method == "kivi_faithful":
            residual = 0 if self._iso_hw else 128        # iso-hw: no fp16 residual
            # KV storage noise on the stored codes (mirrors _turboquant's model);
            # only the uniform/Gaussian device model is wired for this baseline.
            if self.noise > 0 and self.noise_model != "uniform":
                raise ValueError("kivi_faithful storage noise supports only "
                                 f"noise_model='uniform', got {self.noise_model!r}")
            def hook_fn(module, inp, out):
                return kivi_fakequant(out, self.head_dim, self.bits, is_key,
                                      residual=residual,
                                      noise_sigma=self.noise)
            return hook_fn

        if self.method == "kvquant_faithful":
            if self.noise > 0:
                raise ValueError("storage-noise injection is not implemented for "
                                 "kvquant_faithful; its sparse fp16 outlier "
                                 "structure is already incompatible with dense "
                                 "NVM (see iso-hw ablation). Refusing to run a "
                                 "silent sigma=0 sweep.")
            lut = self._kvq_luts["k_lut"] if is_key else self._kvq_luts["v_lut"]
            k_range = (self._kvq_luts["k_hi"], self._kvq_luts["k_lo"]) if is_key else None
            keep_out = not self._iso_hw                  # iso-hw: no fp16 outliers
            def hook_fn(module, inp, out):
                return kvquant_fakequant(out, self.head_dim, self.bits, is_key,
                                         lut=lut, k_range=k_range,
                                         keep_outliers=keep_out)
            return hook_fn

        per_channel = is_key or self.method == "cim_perchannel"

        def hook_fn(module, inp, out):
            if per_channel:                  # K (all) + V (cim): per-channel
                q = _quant_per_channel(out, bound, self.bits)
            else:                            # V (kivi/kvquant): per-token
                q = _quant_per_token(out, self.bits)
            if self.noise > 0:
                if self.noise_model == "neft":
                    # NeFT state-dependent storage noise (global full-scale).
                    qn = _neft_apply(q.float(), self.noise, self.device,
                                     weight_bit=self.bits)
                else:
                    # uniform: std = σ × bound used for this branch's quant
                    if per_channel:
                        nb = bound.to(q.device).float().clamp(min=1e-8)
                    else:
                        nb = out.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
                    qn = q.float() + torch.randn_like(q.float()) * (self.noise * nb)
                # ADC re-reads the noisy stored level → re-quantize
                if per_channel:
                    q = _quant_per_channel(qn, bound, self.bits)
                else:
                    q = _quant_per_token(qn, self.bits)
                q = q.to(out.dtype)
            if self.method == "kvquant":
                q = self._dense_sparse(out, q)
            return q
        return hook_fn

    def register(self):
        postrope_k = self._postrope and self.method == "turboquant"
        count = 0
        for name, module in self.model.named_modules():
            leaf = name.split(".")[-1]
            if leaf == "k_proj":
                if postrope_k:
                    continue                 # K handled post-RoPE via rope patch
                self._hooks.append(module.register_forward_hook(self._make_hook(name, True)))
                count += 1
            elif leaf == "v_proj":
                self._hooks.append(module.register_forward_hook(self._make_hook(name, False)))
                count += 1
        if postrope_k:
            self._patch_rope()               # relocate K fake-quant to after RoPE
        norm_tag = f", normalize={self.normalize}" if self.method == "turboquant" else ""
        pr_tag = ", POST-ROPE-K" if postrope_k else ""
        print(f"Registered KVCacheQuantHook[{self.method}] on {count} layers "
              f"({self.bits}-bit, sparse={self.sparse_frac if self.method=='kvquant' else 0}{norm_tag}{pr_tag}, "
              f"model={self.noise_model}, device={self.device}, "
              f"kv_noise={self.noise*100:.3f}%, q_noise={self.q_noise*100:.3f}%)")

    def _patch_rope(self):
        """Wrap the model's apply_rotary_pos_emb so K is fake-quantized in the
        POST-RoPE (M·RoPE) space = design A. Version-agnostic: we call the original
        (whatever its signature) and post-process only its k_embed output; q is
        untouched, V has no RoPE. Restored in remove()."""
        import importlib
        rope_mod = None
        for _, m in self.model.named_modules():
            if m.__class__.__name__.endswith("Attention"):
                cand = importlib.import_module(m.__class__.__module__)
                if hasattr(cand, "apply_rotary_pos_emb"):
                    rope_mod = cand
                    break
        if rope_mod is None:
            raise RuntimeError("KV_POSTROPE: could not locate apply_rotary_pos_emb "
                               "on the model's attention module")
        orig = rope_mod.apply_rotary_pos_emb
        M, hd, levels_k = self._M, self.head_dim, self._lk
        noise, q_noise = self.noise, self.q_noise
        nm, dev, bits = self.noise_model, self.device, self.bits
        norm, dac, accum = self.normalize, self.dac_bits, self.accum_noise

        def patched(*args, **kwargs):
            q_embed, k_embed = orig(*args, **kwargs)
            # k_embed: [batch, num_kv_heads, seq, head_dim]; last dim = head_dim →
            # _turboquant sees nh=1 and rotates/quantizes each head_dim vector.
            k_hat = _turboquant(k_embed, M, hd, levels_k, noise=noise,
                                q_noise=q_noise, noise_model=nm, device=dev,
                                bits=bits, normalize=norm, dac_bits=dac,
                                accum_noise=accum, qjl_m=0, is_key=True,
                                debias_mean=None)
            return q_embed, k_hat

        rope_mod.apply_rotary_pos_emb = patched
        self._rope_mod, self._rope_orig = rope_mod, orig
        print(f"[KV_POSTROPE] patched {rope_mod.__name__}.apply_rotary_pos_emb "
              f"(K quantized POST-RoPE = design A; V unchanged)")

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        if self._rope_orig is not None:      # restore patched apply_rotary_pos_emb
            self._rope_mod.apply_rotary_pos_emb = self._rope_orig
            self._rope_orig = self._rope_mod = None
            print("[KV_POSTROPE] restored apply_rotary_pos_emb")
        print(f"Removed KVCacheQuantHook[{self.method}]")
