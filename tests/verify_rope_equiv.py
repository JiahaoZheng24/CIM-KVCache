"""Numerical check: does moving the TurboQuant rotation from PRE-RoPE (eval code /
design B) to POST-RoPE (hardware design A) change the attention-score error?

Claim (orthogonality argument): RoPE is orthogonal, so M.k and
M.RoPE(k) are the same distribution / same codebook / same quant-error norm ->
the induced score error has the SAME distribution either way -> pre-RoPE
accuracy transfers to the post-RoPE hardware. This Monte-Carlo test confirms it
on real RoPE + a real 16-level Lloyd-Max codebook (no model needed).

pure-numpy, runs in seconds. d=128 head_dim.
"""
import numpy as np

D = 128
RNG = np.random.default_rng(0)


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def make_M(d, seed=0):
    rng = np.random.default_rng(seed)
    H = hadamard(d)
    s = rng.choice([-1.0, 1.0], size=d)
    return (H * s) / np.sqrt(d)                       # orthogonal: M @ M.T = I


def lloyd_max_gaussian(bits, iters=200, n=400000, seed=1):
    """16-level Lloyd-Max on N(0,1) ~= theoretical sphere marginal for large d."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    levels = np.linspace(-3, 3, 2 ** bits)
    for _ in range(iters):
        idx = np.abs(x[:, None] - levels[None, :]).argmin(1)
        for j in range(len(levels)):
            m = idx == j
            if m.any():
                levels[j] = x[m].mean()
    return np.sort(levels)


def quant(z, levels):
    idx = np.abs(z[..., None] - levels[None, :]).argmin(-1)
    return levels[idx]


def rope_matrix(pos, d, base=10000.0):
    """Llama-style RoPE as an explicit d x d orthogonal matrix for one position."""
    half = d // 2
    inv_freq = base ** (-np.arange(0, half) / half)   # (half,)
    ang = pos * inv_freq                              # (half,)
    c, s = np.cos(ang), np.sin(ang)
    R = np.zeros((d, d))
    # HF Llama rotate_half convention: pairs (i, i+half)
    for i in range(half):
        R[i, i] = c[i];        R[i, i + half] = -s[i]
        R[i + half, i] = s[i]; R[i + half, i + half] = c[i]
    return R


def quant_in_M(x, M, levels):
    """rotate into M-space, L2-normalize, per-coord quantize, dequant. Returns the
    reconstruction IN M-SPACE (~= x @ M)."""
    y = x @ M
    r = np.linalg.norm(y, axis=-1, keepdims=True)
    z = y / r * np.sqrt(x.shape[-1])
    zhat = quant(z, levels)
    return zhat * r / np.sqrt(x.shape[-1])            # ~= y = x @ M


def main():
    M = make_M(D, seed=0)
    levels = lloyd_max_gaussian(4)
    Mt = M.T

    N = 20000
    err_pre, err_post = [], []
    for _ in range(N):
        k = RNG.standard_normal(D)
        q = RNG.standard_normal(D)
        pk = RNG.uniform(0, 4096)                     # key position
        pq = pk + RNG.uniform(0, 4096)                # query at a later position
        Rk, Rq = rope_matrix(pk, D), rope_matrix(pq, D)

        rope_k = Rk @ k
        rope_q = Rq @ q
        s_true = rope_q @ rope_k                       # exact RoPE score

        # PRE-RoPE (design B): quantize k in M-space, un-rotate to ~k, THEN model RoPE
        yhat = quant_in_M(k[None], M, levels)[0]
        k_hat = yhat @ Mt                              # ~= k (reconstruction)
        s_pre = rope_q @ (Rk @ k_hat)

        # POST-RoPE (design A): quantize RoPE(k) in M-space, keep rotated; q' = M.RoPE(q)
        key_M = quant_in_M(rope_k[None], M, levels)[0]  # ~= M @ rope_k, stays rotated
        q_M = rope_q @ M                                 # = M.T @ rope_q as row-vec
        s_post = q_M @ key_M

        err_pre.append(s_pre - s_true)
        err_post.append(s_post - s_true)

    err_pre, err_post = np.array(err_pre), np.array(err_post)

    def stats(e):
        return dict(mean=e.mean(), std=e.std(), rms=np.sqrt((e ** 2).mean()),
                    p95=np.percentile(np.abs(e), 95))

    sp, so = stats(err_pre), stats(err_post)
    print(f"N={N} trials, d={D}, 4-bit Lloyd-Max codebook, real Llama RoPE\n")
    print(f"{'metric':>8} | {'PRE-RoPE (B)':>14} | {'POST-RoPE (A)':>14} | {'ratio':>7}")
    print("-" * 56)
    for key in ("mean", "std", "rms", "p95"):
        r = so[key] / sp[key] if sp[key] else float('nan')
        print(f"{key:>8} | {sp[key]:>14.5f} | {so[key]:>14.5f} | {r:>7.4f}")

    # distributional equality on INTERIOR quantiles (2%-98%; exclude min/max tail MC noise)
    qgrid = np.linspace(0.02, 0.98, 97)
    gap = np.max(np.abs(np.quantile(err_pre, qgrid) - np.quantile(err_post, qgrid)))
    print(f"\nmax interior-quantile gap (2-98%): {gap:.5f}  "
          f"({100 * gap / sp['rms']:.2f}% of the ~{sp['rms']:.3f} score-error RMS)")
    verdict = "SAME distribution -> pre-RoPE results transfer to post-RoPE HW" \
        if abs(so['rms'] / sp['rms'] - 1) < 0.05 else "DIFFER -> investigate"
    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()
