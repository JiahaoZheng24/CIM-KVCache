"""Real-K strengthening of verify_rope_equiv.py.

Same claim: moving the TurboQuant rotation from PRE-RoPE (eval code / design B) to
POST-RoPE (hardware design A) leaves the attention-score error distribution
unchanged, so our pre-RoPE accuracy transfers to the post-RoPE hardware.

verify_rope_equiv.py showed this on synthetic Gaussian K. This version uses the
REAL, heavy-tailed K/Q distribution captured from an actual model (k_proj/q_proj
outputs), the model's real RoPE (its rope_theta), the real randomized-Hadamard M,
and the real data-free theoretical 4-bit codebook. No backbone needed —
plain fp16 forward on a few short texts.

    KV_MODEL=meta-llama/Llama-3.2-3B-Instruct python -m tests.verify_rope_equiv_realk
"""
import os
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kvcache_noise import (_hadamard_orthogonal, _tq_quant_coords,
                           theoretical_codebook)

MODEL = os.environ.get("KV_MODEL", "meta-llama/Llama-3.2-3B-Instruct")
BITS = 4
N_TEXTS = 4
SEQ = 256
N_PAIRS = 20000
torch.manual_seed(0)


def rope_matrix(pos, d, base):
    """Llama/Qwen RoPE for one position as an explicit d x d orthogonal matrix
    (HF rotate_half convention: pairs (i, i+half))."""
    half = d // 2
    inv_freq = base ** (-np.arange(0, half) / half)
    ang = pos * inv_freq
    c, s = np.cos(ang), np.sin(ang)
    R = np.zeros((d, d), dtype=np.float32)
    for i in range(half):
        R[i, i] = c[i];        R[i, i + half] = -s[i]
        R[i + half, i] = s[i]; R[i + half, i + half] = c[i]
    return R


def capture_kq(model, tok, head_dim):
    """Grab real per-head k_proj / q_proj output vectors (pre-RoPE)."""
    kbuf, qbuf = [], []

    def mk(buf):
        def hook(m, inp, out):
            v = out.detach().float().reshape(-1, head_dim).cpu()
            buf.append(v[torch.randperm(v.shape[0])[:4000]])
        return hook

    hooks = []
    for n, m in model.named_modules():
        leaf = n.split(".")[-1]
        if leaf == "k_proj":
            hooks.append(m.register_forward_hook(mk(kbuf)))
        elif leaf == "q_proj":
            hooks.append(m.register_forward_hook(mk(qbuf)))
    text = ("The quick brown fox jumps over the lazy dog. " * 200)
    dev = next(model.parameters()).device
    with torch.no_grad():
        for _ in range(N_TEXTS):
            ids = tok(text, return_tensors="pt", truncation=True,
                      max_length=SEQ).input_ids.to(dev)
            model(ids)
    for h in hooks:
        h.remove()
    return torch.cat(kbuf).numpy(), torch.cat(qbuf).numpy()


def main():
    print(f"loading {MODEL} (fp16) ...")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16,
        device_map="auto" if torch.cuda.is_available() else None)
    model.eval()
    cfg = model.config
    d = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    base = float(getattr(cfg, "rope_theta", 10000.0))
    print(f"head_dim={d}  rope_theta={base}")

    K, Q = capture_kq(model, tok, d)
    print(f"captured real K {K.shape}  Q {Q.shape}  "
          f"(K excess-kurtosis {float(((K-K.mean(0))**4).mean() / ((K-K.mean(0))**2).mean()**2 - 3):.2f})")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    M = _hadamard_orthogonal(d, 0).numpy().astype(np.float32)
    Mt = M.T
    levels = theoretical_codebook(d, BITS, seed=0)
    sqd = d ** 0.5

    def quant_in_M(x):  # x: (d,) -> reconstruction in M-space (~ x@M)
        y = x @ M
        r = np.linalg.norm(y)
        if r < 1e-8:
            return y
        z = torch.from_numpy((y / r * sqd).astype(np.float32))
        zh = _tq_quant_coords(z, levels).numpy()
        return zh * r / sqd

    rng = np.random.default_rng(0)
    ki = rng.integers(0, len(K), N_PAIRS)
    qi = rng.integers(0, len(Q), N_PAIRS)
    err_pre, err_post = [], []
    for a, b in zip(ki, qi):
        k, q = K[a].astype(np.float32), Q[b].astype(np.float32)
        pk = rng.uniform(0, 4096); pq = pk + rng.uniform(0, 4096)
        Rk, Rq = rope_matrix(pk, d, base), rope_matrix(pq, d, base)
        s_true = (Rq @ q) @ (Rk @ k)

        k_hat = quant_in_M(k) @ Mt                         # PRE-RoPE (design B)
        s_pre = (Rq @ q) @ (Rk @ k_hat)

        key_M = quant_in_M(Rk @ k)                          # POST-RoPE (design A)
        q_M = (Rq @ q) @ M
        s_post = q_M @ key_M

        err_pre.append(s_pre - s_true)
        err_post.append(s_post - s_true)

    ep, eo = np.array(err_pre), np.array(err_post)

    def st(e):
        return (e.std(), np.sqrt((e**2).mean()), np.percentile(np.abs(e), 95))

    (sp, rp, pp), (so, ro, po) = st(ep), st(eo)
    print(f"\nreal-K, N={N_PAIRS}, {BITS}-bit theoretical codebook, real RoPE\n")
    print(f"{'metric':>6} | {'PRE-RoPE(B)':>12} | {'POST-RoPE(A)':>12} | {'ratio':>6}")
    print("-" * 48)
    for name, x, y in [("std", sp, so), ("rms", rp, ro), ("p95", pp, po)]:
        print(f"{name:>6} | {x:>12.5f} | {y:>12.5f} | {y/x:>6.4f}")
    gap = np.max(np.abs(np.quantile(ep, np.linspace(.02, .98, 97))
                        - np.quantile(eo, np.linspace(.02, .98, 97))))
    print(f"\nmax interior-quantile gap (2-98%): {gap:.5f} "
          f"({100*gap/rp:.2f}% of ~{rp:.3f} score-error RMS)")
    ok = abs(ro / rp - 1) < 0.05
    print(f"\nVERDICT: {'SAME distribution -> pre-RoPE transfers to post-RoPE HW' if ok else 'DIFFER -> investigate'}")


if __name__ == "__main__":
    main()
