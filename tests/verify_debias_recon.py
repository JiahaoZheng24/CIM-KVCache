"""Is de-bias reconstruction faithful? Pure-numpy replica of the _turboquant
math with vs without de-bias, on synthetic k = content + large per-channel mean.

If de-bias gives LOWER reconstruction / score error than no-debias, the pipeline
math is correct and any remaining issue is elsewhere (wiring or a real model effect).
If HIGHER, the de-bias math itself is broken.
"""
import numpy as np

D = 128
BITS = 4
RNG = np.random.default_rng(0)


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H


def make_M(d, seed=0):
    rng = np.random.default_rng(seed)
    return (hadamard(d) * rng.choice([-1.0, 1.0], size=d)) / np.sqrt(d)


def lloyd_gauss(bits, n=400000, iters=200, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    lv = np.linspace(-3, 3, 2 ** bits)
    for _ in range(iters):
        idx = np.abs(x[:, None] - lv[None, :]).argmin(1)
        for j in range(len(lv)):
            m = idx == j
            if m.any():
                lv[j] = x[m].mean()
    return np.sort(lv)


def quant(z, lv):
    return lv[np.abs(z[..., None] - lv[None, :]).argmin(-1)]


def tq(x, M, lv, mean=None):
    """One TurboQuant fake-quant of a single d-vector, optional de-bias."""
    d = x.shape[-1]; sqd = np.sqrt(d)
    if mean is not None:
        x = x - mean
    y = x @ M
    r = np.linalg.norm(y)
    z = y / max(r, 1e-8) * sqd
    yhat = quant(z, lv) * r / sqd
    xhat = yhat @ M.T
    if mean is not None:
        xhat = xhat + mean
    return xhat


def run(mean_scale, n=4000):
    M = make_M(D); lv = lloyd_gauss(BITS)
    # a fixed per-channel offset with a few "massive" channels
    mean = RNG.standard_normal(D) * 0.3
    massive = RNG.choice(D, 4, replace=False)
    mean[massive] += RNG.choice([-1, 1], 4) * mean_scale     # massive activation channels
    rec_no, rec_db, sc_no, sc_db = [], [], [], []
    for _ in range(n):
        content = RNG.standard_normal(D)                     # discriminative part ~unit
        k = content + mean
        q = RNG.standard_normal(D)
        s_true = q @ k
        k_no = tq(k, M, lv, mean=None)
        k_db = tq(k, M, lv, mean=mean)
        rec_no.append(np.linalg.norm(k_no - k) / np.linalg.norm(content))
        rec_db.append(np.linalg.norm(k_db - k) / np.linalg.norm(content))
        sc_no.append(q @ k_no - s_true)
        sc_db.append(q @ k_db - s_true)
    return (np.mean(rec_no), np.mean(rec_db),
            np.std(sc_no), np.std(sc_db))


print(f"d={D}, {BITS}-bit, content~unit, 4 massive channels\n")
print(f"{'mean_scale':>10} | {'recon-err/‖content‖':>28} | {'score-err std':>22}")
print(f"{'(massive)':>10} | {'no-debias':>13} {'debias':>13} | {'no-debias':>10} {'debias':>10}")
print("-" * 70)
for ms in [0.0, 1.0, 5.0, 20.0, 100.0]:
    rn, rd, sn, sd = run(ms)
    print(f"{ms:>10.0f} | {rn:>13.3f} {rd:>13.3f} | {sn:>10.3f} {sd:>10.3f}")
print("\nIf debias columns are LOWER as mean_scale grows -> de-bias math is correct,")
print("reconstruction faithful; any remaining issue is a wiring/real-model effect, not math.")
