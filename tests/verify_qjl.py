"""
Pure-tensor correctness check for the QJL residual de-biasing (TurboQuant stage 2)
in kvcache_noise._qjl_residual. NO model / GPU needed -- validates the MATH:

  * MSE-only inner products <q, z_mse> are BIASED (nonzero mean error, shrinkage).
  * QJL <q, z_mse + r_hat> is UNBIASED (mean error -> 0), by construction.
  * RMSE (informational): for RANDOM q the QJL variance only beats MSE-RMSE at
    large m (~>1.5*d) -- expected. Retrieval benefits from the BIAS removal, not
    RMSE; the real test is RULER. Here we just confirm bias -> 0
    and pick a sane m.

Run: python -m tests.verify_qjl   (CPU is fine)
"""
import torch
from kvcache_noise import theoretical_codebook, _tq_quant_coords, _qjl_residual

torch.manual_seed(0)
d, bits, N, Q = 128, 4, 8192, 1024

def sphere(n):                      # unit-sphere coords scaled by sqrt(d) (the z-space)
    v = torch.randn(n, d)
    return v / v.norm(dim=-1, keepdim=True) * (d ** 0.5)

z, q = sphere(N), sphere(Q)
levels = theoretical_codebook(d, bits)
z_mse = _tq_quant_coords(z, levels)

true_ip = q @ z.t()
mse_err = (q @ z_mse.t()) - true_ip
print(f"d={d} bits={bits} N={N} Q={Q}   (inner-product error stats over {N*Q} pairs)")
print(f"MSE-only : bias(mean)={mse_err.mean():+.5f}  RMSE={mse_err.pow(2).mean().sqrt():.5f}")
for m in (32, 64, 128, 256):
    r_hat = _qjl_residual(z, z_mse, m)
    err = (q @ (z_mse + r_hat).t()) - true_ip
    print(f"QJL m={m:4d}: bias(mean)={err.mean():+.5f}  RMSE={err.pow(2).mean().sqrt():.5f}"
          f"   |bias| reduced {abs(mse_err.mean())/abs(err.mean().clamp(min=1e-9)):.1f}x")

# unbiasedness sanity: the QJL bias should be ~0 and << the MSE bias.
r_hat = _qjl_residual(z, z_mse, 128)
qjl_bias = ((q @ (z_mse + r_hat).t()) - true_ip).mean().abs()
ok = qjl_bias < 0.2 * mse_err.mean().abs()
print(f"\n[qjl] {'PASS' if ok else 'FAIL'} -- QJL bias {qjl_bias:.5f} vs MSE bias "
      f"{mse_err.mean().abs():.5f} (want QJL << MSE)")
