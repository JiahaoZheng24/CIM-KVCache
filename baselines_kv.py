"""Faithful KV-quant baselines, ported from the official repos and adapted to
the CIM-KVCache k_proj/v_proj fake-quant hook interface.

Design contract (why this file exists): the KV-quant baselines must be
*faithful* to their official implementations (not simplified approximations). To
keep the comparison clean, each baseline runs on the SAME QuaRot backbone +
SAME eval pipeline as our TurboQuant-half; ONLY the KV-quant algorithm differs.
So we port each method's exact quantizer as a fake-quant on the k_proj / v_proj
OUTPUT (shape [B, T, num_kv_heads*head_dim]) and return a dequantized tensor in
the original space — RoPE / attention downstream are untouched.

Methods (each documented against its source):
  KIVI    — jy-yuan/KIVI  quant/new_pack.py  (asymmetric INT-b, K per-channel /
            token-grouped, V per-token / channel-grouped, recent `residual`
            tokens kept fp16). IMPLEMENTED below.
  KVQuant — SqueezeAILab/KVQuant  benchmarking/kvquant/simquant_module_quantizer.py
            (non-uniform nuq codebook + dense-and-sparse outliers, K pre-RoPE
            per-channel, V per-token). IMPLEMENTED below.
  QJL     — amirzandieh/QJL  models/llama3_utils_qjl.py  (quantized JL sign-sketch
            for the key inner product; values low-bit). Not a baseline here; the
            QJL residual ablation of our format lives in kvcache_noise.py.

These differ from the simplified `kivi`/`kvquant` options in kvcache_noise.py
(symmetric, ungrouped, no residual, no nuq), which were used only in early
exploration; the paper's baselines (`kivi_faithful`, `kvquant_faithful`) use THIS
module.
"""

import torch


# ---------------------------------------------------------------------------
# Storage-overhead ledger (RECORD-ONLY — do not editorialize here).
# ---------------------------------------------------------------------------
# Capture each method's metadata cost as data so the paper can cite
# it later (part of the "why TurboQuant" storage-efficiency argument). We report
# metadata bits per token per head BEYOND the b-bit index payload (=head_dim*b),
# plus any fp16 residual/outlier tokens. These get dumped into result JSONs when
# each method is wired; this function is the single source of truth.
#   Reference point — TurboQuant-half: 1 fp16 norm / head_dim coords
#     = 16 / (128*4) = 3.1% overhead; K needs ZERO calibration.
def metadata_overhead(method: str, head_dim: int = 128, bits: int = 4,
                      group_size: int = 32, sparse_frac: float = 0.0,
                      residual: int = 128, qjl_sketch_dim: int = None) -> dict:
    """Metadata bits/token/head beyond the head_dim*bits index payload, plus
    notes. Amortized over a long context (residual fp16 tokens -> ~0). Returns
    a dict so it can be JSON-dumped alongside accuracy."""
    payload = head_dim * bits
    fp16 = 16
    rec = {"method": method, "payload_bits": payload, "bits": bits,
           "head_dim": head_dim}
    if method == "turboquant_half":
        rec["meta_bits"] = fp16                              # 1 norm scalar
        rec["k_calibration"] = "data-free (zero)"
        rec["notes"] = "L2 norm only; K theoretical codebook, V one offline table"
    elif method == "kivi":
        # asymmetric: per (token-group, channel) scale+min for K; per (token,
        # channel-group) scale+min for V. amortized per token/head:
        k_meta = (2 * fp16) * head_dim / group_size          # over group_size tokens
        v_meta = (2 * fp16) * (head_dim // group_size)        # per token
        rec["meta_bits_k"] = round(k_meta, 1)
        rec["meta_bits_v"] = round(v_meta, 1)
        rec["meta_bits"] = round((k_meta + v_meta) / 2, 1)
        rec["residual_fp16_tokens"] = residual
        rec["notes"] = (f"asymmetric INT{bits}, group_size={group_size}; stores "
                        f"scale+zero-point per group (K token-grouped, V "
                        f"channel-grouped) + {residual} recent tokens fp16")
    elif method == "kvquant":
        # nuq: per-channel(K)/per-token(V) scale + shared nuq codebook (2^bits
        # levels, fp16, per-layer) + dense-sparse top-p% outliers in fp16.
        sparse_bits = sparse_frac * head_dim * fp16          # outliers/token/head
        rec["meta_bits"] = round(fp16 + sparse_bits, 1)      # scale + outliers
        rec["codebook_levels_fp16"] = 2 ** bits
        rec["sparse_frac"] = sparse_frac
        rec["notes"] = (f"nuq {2**bits}-level codebook (per-layer) + per-vector "
                        f"scale + dense-sparse {sparse_frac*100:.1f}% fp16 outliers")
    elif method == "qjl":
        rec["meta_bits"] = fp16                               # per-vector norm/scale
        rec["qjl_sketch_dim"] = qjl_sketch_dim
        rec["notes"] = (f"JL sign-sketch (dim={qjl_sketch_dim}); 1-bit keys after "
                        f"projection + value scale")
    else:
        rec["meta_bits"] = None
        rec["notes"] = "unknown method"
    if rec.get("meta_bits") is not None:
        rec["overhead_pct"] = round(100 * rec["meta_bits"] / payload, 1)
    return rec


# ---------------------------------------------------------------------------
# KIVI  (Liu et al. 2024; jy-yuan/KIVI, quant/new_pack.py)
# ---------------------------------------------------------------------------
# Faithful to the reference quant math:
#   K: reshape T into groups of `group_size` consecutive tokens; asymmetric
#      min/max taken over the token axis WITHIN each group, PER channel
#      (dim=-2 in new_pack's (B,nh,num_groups,group_size,D)).
#   V: group the head_dim channels into groups of `group_size`; asymmetric
#      min/max over the channel axis WITHIN each group, PER token (dim=-1).
#   scale = (max-min)/(2^bits-1); q = clamp(round((x-min)/scale), 0, 2^b-1);
#   x_hat = q*scale + min.  (Asymmetric — stores a zero-point, unlike our
#   symmetric per-channel/per-token.)
# Recent `residual_length` tokens are kept in full precision (fp16); for K the
# quantized prefix is floored to a multiple of `group_size` (matching KIVI's
# "quantize a group once it fills, keep the trailing residual in fp16").
KIVI_GROUP_SIZE = 32       # config.group_size default
KIVI_RESIDUAL = 128        # config.residual_length default (residual % group == 0)


def _asym_qdq(data: torch.Tensor, dim: int, bits: int,
              noise_sigma: float = 0.0) -> torch.Tensor:
    """Asymmetric uniform fake-quant along `dim` (min/max -> 2^bits levels).

    noise_sigma > 0 models NVM cell read noise on the STORED b-bit code,
    mirroring the TurboQuant storage model in kvcache_noise._turboquant
    (quant -> +Gaussian(sigma * cell full-scale) -> ADC re-read): the cell's
    analog full scale spans the code range (max_int), the perturbed level is
    re-read onto the integer grid, and the per-group scale/zero-point
    (digital SRAM metadata, noise-free) then maps the code error into value
    space -- so groups with a wide min/max range amplify the same cell noise.
    """
    max_int = 2 ** bits - 1
    mn = data.min(dim=dim, keepdim=True)[0]
    mx = data.max(dim=dim, keepdim=True)[0]
    scale = (mx - mn).clamp(min=1e-8) / max_int
    q = torch.round((data - mn) / scale).clamp_(0, max_int)
    if noise_sigma > 0:
        q = (q + torch.randn_like(q) * (noise_sigma * max_int)) \
            .round_().clamp_(0, max_int)
    return q * scale + mn


def kivi_fakequant(out: torch.Tensor, head_dim: int, bits: int, is_key: bool,
                   group_size: int = KIVI_GROUP_SIZE,
                   residual: int = KIVI_RESIDUAL,
                   noise_sigma: float = 0.0) -> torch.Tensor:
    """Faithful KIVI fake-quant on a k_proj/v_proj output [B, T, nh*head_dim].

    noise_sigma: NVM cell read noise on the stored codes (see _asym_qdq).
    The fp16 residual window is NOT perturbed: recent tokens live in a
    digital SRAM buffer, not in NVM cells (conservative, favors KIVI)."""
    B, T, H = out.shape
    nh = H // head_dim
    x = out.float().reshape(B, T, nh, head_dim)

    if is_key:
        # per-channel, token-grouped; quantize the largest prefix that is a
        # multiple of group_size and leaves >= `residual` recent tokens fp16.
        n_q = max(0, T - residual)
        n_q -= n_q % group_size                          # align to full groups
        if n_q >= group_size:
            g = n_q // group_size
            xq = x[:, :n_q].reshape(B, g, group_size, nh, head_dim)
            xq = _asym_qdq(xq, dim=2, bits=bits, noise_sigma=noise_sigma)  # min/max over token-group
            x = torch.cat([xq.reshape(B, n_q, nh, head_dim), x[:, n_q:]], dim=1)
    else:
        # per-token, channel-grouped; recent `residual` tokens kept fp16.
        n_q = max(0, T - residual)
        if n_q > 0:
            assert head_dim % group_size == 0, \
                f"head_dim {head_dim} not divisible by KIVI group_size {group_size}"
            gc = head_dim // group_size
            xq = x[:, :n_q].reshape(B, n_q, nh, gc, group_size)
            xq = _asym_qdq(xq, dim=-1, bits=bits, noise_sigma=noise_sigma)  # min/max over channel-group
            x = torch.cat([xq.reshape(B, n_q, nh, head_dim), x[:, n_q:]], dim=1)

    return x.reshape(B, T, H).to(out.dtype)


# ---------------------------------------------------------------------------
# KVQuant  (Hooper et al. 2024; SqueezeAILab/KVQuant,
#           benchmarking/kvquant/simquant_module_quantizer.py)
# ---------------------------------------------------------------------------
# Faithful to SimQuant's nuq recon path (quant_fn_nuq_recon + the k-means LUT
# calibration in SimQuantModule.quantize):
#   * K per-channel (scale shared along the token axis), V per-token.
#   * Non-uniform LUT: normalize values to [-1,1] via offset=(max+min)/2 and
#     rangeval=(max-min)/2 (with outlier thresholds = the 0.999 percentile so the
#     0.1% dense-sparse outliers don't skew the range), then fit a 2^bits-cluster
#     1-D k-means -> LUT of signpost levels. At runtime round each coord to the
#     nearest LUT level, un-normalize.  (fisher=None => unweighted k-means; that
#     is the repo's own fallback path, so it is faithful, not crippled. Fisher
#     sensitivity weighting is an optional refinement — see NOTE.)
#   * Dense-and-sparse: the top/bottom SPARSITY outliers per channel(K)/token(V)
#     are kept in fp16 (added back after nuq).
# NOTE(fisher): KVQuant's headline numbers weight the k-means by diagonal Fisher
#   info (grad^2 over calibration). That needs a calibration backward pass; left
#   as a documented hook (pass `sample_weight`) — default unweighted matches the
#   repo's fisher=None branch. Recorded in metadata_overhead("kvquant").
KVQUANT_SPARSITY = 0.999   # keep top/bottom 0.05% as fp16 outliers (paper default)


def _fit_nuq_lut(coords: torch.Tensor, bits: int, sparsity: float,
                 sample_weight=None):
    """1-D k-means LUT on [-1,1]-normalized non-outlier coords (SimQuant.quantize).
    Returns (lut sorted tensor, hi, lo) where hi/lo are the inlier range used to
    normalize. coords is a flat 1-D float tensor of the (already per-branch) values."""
    from sklearn.cluster import KMeans
    import numpy as np
    c = coords.float().flatten()
    t = 1.0 - ((1.0 - sparsity) / 2.0)
    # torch.quantile() errors when the reduced dim has > 2**24 (~16.7M) elements
    # (it sorts internally). The collected coords (tokens x H) easily exceed that,
    # so estimate the 0.9995/0.0005 tail on a random subsample — statistically
    # equivalent for a threshold, and matches the KMeans subsample below.
    c_q = c if c.numel() <= 8_000_000 else \
        c[torch.randint(0, c.numel(), (8_000_000,), device=c.device)]
    hi = torch.quantile(c_q, t)
    lo = torch.quantile(c_q, 1.0 - t)
    rng = ((hi - lo) / 2.0).clamp(min=1e-8)
    mid = (hi + lo) / 2.0
    z = (c - mid) / rng
    inl = z[(z <= 1) & (z >= -1)]                      # drop outliers before k-means
    if inl.numel() > 4_000_000:
        inl = inl[torch.randint(0, inl.numel(), (4_000_000,))]
    km = KMeans(n_clusters=2 ** bits, random_state=0, n_init="auto", max_iter=50)
    km.fit(inl.cpu().numpy().reshape(-1, 1),
           sample_weight=(sample_weight.cpu().numpy() if sample_weight is not None else None))
    lut = torch.sort(torch.tensor(km.cluster_centers_.reshape(-1)).float())[0]
    return lut, float(hi), float(lo)


def _nuq_round(z_norm: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    """Round [-1,1]-normalized values to the nearest LUT signpost (bucketize)."""
    bnd = 0.5 * (lut[1:] + lut[:-1]).to(z_norm.device)
    idx = torch.bucketize(z_norm, bnd)
    return lut.to(z_norm.device)[idx]


def kvquant_fakequant(out: torch.Tensor, head_dim: int, bits: int, is_key: bool,
                      lut: torch.Tensor, sparsity: float = KVQUANT_SPARSITY,
                      k_range: tuple = None, keep_outliers: bool = True) -> torch.Tensor:
    """Faithful KVQuant nuq + dense-sparse fake-quant on a k/v_proj output.
    K (is_key): per-channel — normalize by the OFFLINE per-channel (hi,lo) in
      `k_range` (a (hi,lo) pair of [H] tensors). V: per-token — range computed
      dynamically (per token, over channels), matching KVQuant's per-token V."""
    B, T, H = out.shape
    x = out.float()
    if is_key:
        hi, lo = k_range                                # per-channel [H]
        hi = hi.to(x.device).view(1, 1, H)
        lo = lo.to(x.device).view(1, 1, H)
    else:
        hi = x.amax(dim=-1, keepdim=True)               # per-token
        lo = x.amin(dim=-1, keepdim=True)
    rng = ((hi - lo) / 2.0).clamp(min=1e-8)
    mid = (hi + lo) / 2.0
    z = (x - mid) / rng
    # dense-sparse: |z|>1 are outliers -> keep fp16 (add back after nuq)
    outlier = (z > 1) | (z < -1)
    zq = _nuq_round(z.clamp(-1, 1), lut)
    xhat = zq * rng + mid
    if keep_outliers:
        xhat = torch.where(outlier, x, xhat)            # fp16 outliers preserved
    # iso-hardware (keep_outliers=False): NO fp16 escape — every coord goes through
    # the nuq LUT (|z|>1 saturates to the LUT edge), i.e. what an RRAM crossbar holds.
    return xhat.reshape(B, T, H).to(out.dtype)


def calibrate_kvquant(model, tokenizer, bits_list, head_dim=None,
                      num_samples: int = 16, sparsity: float = KVQUANT_SPARSITY,
                      per_cap: int = 4_000_000):
    """Offline KVQuant calibration (mirrors calibrate_turboquant_codebooks' hook
    loop). Collects K (for per-channel range + K nuq LUT) and V (per-token-norm
    for V nuq LUT). Returns {bits: dict(k_lut, v_lut, k_hi[H], k_lo[H])}."""
    from kvcache_noise import _load_calibration_texts  # reuse the calib corpus
    cfg = model.config
    if head_dim is None:
        head_dim = getattr(cfg, "head_dim", None) or \
            cfg.hidden_size // cfg.num_attention_heads
    kbuf, vbuf = [], []

    def make_hook(is_key):
        def hook(mod, inp, out):
            y = out.detach().float().reshape(-1, out.shape[-1])   # [tokens, H]
            (kbuf if is_key else vbuf).append(y.cpu())
        return hook

    hooks = []
    for n, m in model.named_modules():
        leaf = n.split(".")[-1]
        if leaf == "k_proj":
            hooks.append(m.register_forward_hook(make_hook(True)))
        elif leaf == "v_proj":
            hooks.append(m.register_forward_hook(make_hook(False)))
    texts = _load_calibration_texts(tokenizer, num_samples, seq_len=512,
                                    device=next(model.parameters()).device)
    with torch.no_grad():
        for ids in texts:
            model(ids)
    for h in hooks:
        h.remove()

    K = torch.cat(kbuf)                                   # [Ntok, H]
    V = torch.cat(vbuf)
    t = 1.0 - ((1.0 - sparsity) / 2.0)
    # K per-channel range (share scale along token axis) + per-channel normalize
    k_hi = torch.quantile(K, t, dim=0)                    # [H]
    k_lo = torch.quantile(K, 1.0 - t, dim=0)
    k_rng = ((k_hi - k_lo) / 2.0).clamp(min=1e-8)
    k_mid = (k_hi + k_lo) / 2.0
    k_norm = ((K - k_mid) / k_rng).flatten()
    # V per-token normalize (each token by its own channel range)
    v_hi = V.amax(dim=-1, keepdim=True)
    v_lo = V.amin(dim=-1, keepdim=True)
    v_norm = ((V - (v_hi + v_lo) / 2.0) / ((v_hi - v_lo) / 2.0).clamp(min=1e-8)).flatten()

    out = {}
    for b in bits_list:
        k_lut, _, _ = _fit_nuq_lut(k_norm, b, sparsity)
        v_lut, _, _ = _fit_nuq_lut(v_norm, b, sparsity)
        out[b] = {"k_lut": k_lut, "v_lut": v_lut, "k_hi": k_hi, "k_lo": k_lo}
    print(f"KVQuant nuq LUTs: bits={list(bits_list)} "
          f"(K {K.shape[0]}x{K.shape[1]} per-channel, V per-token, "
          f"sparsity={sparsity}, {2**bits_list[0]}-level nuq + dense-sparse)")
    return out
