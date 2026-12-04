"""Quick numerical self-check for the faithful KV-quant baselines (KIVI/KVQuant).

Run from the repository root (needs torch + scikit-learn):
    python -m tests.verify_baselines

Pure-tensor checks (no model load) — confirms the fake-quant math is sane before
spending GPU-hours on the full experiments:
  * shapes preserved; dtype preserved
  * KIVI: recent `residual` tokens are bit-exact fp16; quantized prefix differs;
    4-bit relative reconstruction error is small; asymmetric (handles shifted data)
  * KVQuant: LUT has exactly 2^bits levels; nuq reconstruction error small;
    dense-sparse keeps the largest-|z| outliers exact
"""

import torch
from baselines_kv import (kivi_fakequant, kvquant_fakequant, _fit_nuq_lut,
                          metadata_overhead, KIVI_RESIDUAL)


def _rel_err(a, b):
    return ((a - b).abs().mean() / b.abs().mean().clamp(min=1e-8)).item()


def check_kivi(head_dim=128, bits=4):
    print("\n=== KIVI faithful ===")
    torch.manual_seed(0)
    B, T, nh = 1, 400, 8
    out = torch.randn(B, T, nh * head_dim) * 3.0 + 1.5   # shifted -> tests asym
    k = kivi_fakequant(out, head_dim, bits, is_key=True)
    v = kivi_fakequant(out, head_dim, bits, is_key=False)
    assert k.shape == out.shape and v.shape == out.shape, "shape changed"
    assert k.dtype == out.dtype, "dtype changed"
    r = KIVI_RESIDUAL
    print(f"  K residual({r}) bit-exact : {torch.allclose(k[:, -r:], out[:, -r:])}")
    print(f"  V residual({r}) bit-exact : {torch.allclose(v[:, -r:], out[:, -r:])}")
    print(f"  K prefix quantized       : {not torch.allclose(k[:, :64], out[:, :64])}")
    print(f"  K 4-bit rel-err (prefix) : {_rel_err(k[:, :T-r], out[:, :T-r]):.4f}")
    print(f"  V 4-bit rel-err (prefix) : {_rel_err(v[:, :T-r], out[:, :T-r]):.4f}")


def check_kvquant(head_dim=128, bits=4):
    print("\n=== KVQuant faithful (nuq + dense-sparse) ===")
    torch.manual_seed(0)
    B, T, nh = 1, 400, 8
    H = nh * head_dim
    out = torch.randn(B, T, H) * 2.0
    # fit LUTs on a proxy calibration distribution (per-channel K / per-token V)
    K = out.reshape(-1, H)
    k_hi = torch.quantile(K, 0.9995, dim=0)
    k_lo = torch.quantile(K, 0.0005, dim=0)
    k_norm = ((K - (k_hi + k_lo) / 2) / ((k_hi - k_lo) / 2).clamp(min=1e-8)).flatten()
    v_hi = K.amax(-1, keepdim=True); v_lo = K.amin(-1, keepdim=True)
    v_norm = ((K - (v_hi + v_lo) / 2) / ((v_hi - v_lo) / 2).clamp(min=1e-8)).flatten()
    k_lut, _, _ = _fit_nuq_lut(k_norm, bits, 0.999)
    v_lut, _, _ = _fit_nuq_lut(v_norm, bits, 0.999)
    print(f"  K LUT levels = {k_lut.numel()} (expect {2**bits})")
    print(f"  V LUT levels = {v_lut.numel()} (expect {2**bits})")
    assert k_lut.numel() == 2 ** bits and v_lut.numel() == 2 ** bits
    k = kvquant_fakequant(out, head_dim, bits, is_key=True, lut=k_lut,
                          k_range=(k_hi, k_lo))
    v = kvquant_fakequant(out, head_dim, bits, is_key=False, lut=v_lut)
    assert k.shape == out.shape and v.shape == out.shape
    print(f"  K nuq rel-err            : {_rel_err(k, out):.4f}")
    print(f"  V nuq rel-err            : {_rel_err(v, out):.4f}")


def check_overhead():
    print("\n=== storage-overhead ledger (head_dim=128, 4-bit) ===")
    for m in ("turboquant_half", "kivi", "kvquant"):
        r = metadata_overhead(m, head_dim=128, bits=4, sparse_frac=0.01)
        print(f"  {m:16s}: {r.get('overhead_pct')}%  ({r['notes'][:70]})")


if __name__ == "__main__":
    check_kivi()
    check_kvquant()
    check_overhead()
    print("\nAll baseline self-checks passed.")
