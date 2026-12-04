"""
KV-cache analog-storage-noise sweep, parameterized by quant method.

    python run_kv_noise.py <method> [bits ...]

    method : cim_perchannel | kivi | kvquant | turboquant   (default cim_perchannel)
    bits   : one or more bit-widths to sweep                 (default 8 4)

Holds the backbone fixed at the validated QuaRot W8A8 + LINEAR_W_NOISE (2%)
weight noise, fixes the KV scheme to `method`, and sweeps the analog KV-storage
noise σ over KV_NOISE_SWEEP — one σ sweep per bit-width. This characterizes how
much capacitor/NVM read noise each KV scheme tolerates before long-context
retrieval degrades.

Noise model (KVCacheQuantHook noise=σ): quant → add Gaussian(σ·bound) → re-quant,
where `bound` is the per-channel bound (cim_perchannel K+V; kivi/kvquant K), the
per-token amax (kivi/kvquant V), or the z-space codebook full-scale (turboquant).
σ is relative to that branch's own bound, so it scales with each column's range
(no per-tensor cliff).

Each (method, bits) writes its OWN file, so different methods can run as separate
parallel cluster jobs without collision. The fp16 baseline and backbone-only
(KV=fp16) points are model-level and identical across methods, so they are seeded
from the cim_perchannel 8-bit noise file when present (avoids recomputing the
expensive long-context evals).

Results → results/kv/<model_slug>_<backbone>_<method><bits>bit_noise.json
"""

import torch.utils._pytree as _pytree
if not hasattr(_pytree, "register_pytree_node"):
    _pytree.register_pytree_node = _pytree._register_pytree_node

import sys
import json
import os
import datetime
import torch

from analog_llama import load_fp16_model, release_fp16_model
from backbone_methods import prepare_method, snapshot_weights, inject_weight_noise
from kvcache_noise import (calibrate_kv_bounds_per_channel,
                           calibrate_turboquant_codebooks, KVCacheQuantHook)
from baselines_kv import calibrate_kvquant, metadata_overhead
from config import (LINEAR_W_NOISE, MODELS, NUM_RUNS, CALIB_SAMPLES,
                    SPINQUANT_R_PATH, KV_BACKBONE_METHOD, KVQUANT_SPARSE_FRAC,
                    KV_NOISE_SWEEP, BACKBONE_NOISE_SEED, KV_NOISE_SEED_BASE)

from run_kv_sweep import (_model_slug, _save, _evaluate_all, _aggregate_runs,
                          RESULTS_DIR)

VALID_METHODS = ("cim_perchannel", "kivi", "kvquant", "turboquant",
                 "kivi_faithful", "kvquant_faithful")


VALID_DEVICES = ("RRAM1", "FeFET2", "RRAM4", "FeFET6")
VALID_LOCATIONS = ("q", "kv", "both")
VALID_NORMALIZE = ("l2", "std")
VALID_CODEBOOK = ("theoretical", "calibrated", "half", "half_pl")


def _parse_args():
    """python run_kv_noise.py <method> [bits...] [--neft] [--device D] [--location L]

    --neft        : use NeFT state-dependent device noise (default: uniform).
    --device D    : NeFT device type (RRAM1/FeFET2/RRAM4/FeFET6, default RRAM1).
    --location L  : where the σ sweep injects noise — q (rotation crossbar,
                    turboquant only) | kv (storage, default) | both.
    --sigma s...  : override KV_NOISE_SWEEP with an explicit σ list (e.g. for a
                    quick verify: --sigma 0 0.02 0.03). Put bit-widths BEFORE
                    --sigma. Default: the full config KV_NOISE_SWEEP.
    --normalize N : turboquant coord normalize — l2 (faithful, default) | std
                    (old per-token variant). A/B the complete vs old version.
    --codebook C  : turboquant codebook — theoretical (data-free, default) |
                    calibrated (fit on real coords) | half (K data-free + V
                    calibrated) | half_pl (half but V calibrated per-layer).
                    A/B the data-free cost.
    --dac B       : rotation-crossbar input DAC bits (turboquant only; 0=ideal).
    --accum S     : rotation-crossbar accumulation/integration noise σ (relative
                    to per-vector MVM-output amax; turboquant only; 0=off).
    --quick       : lean eval tier (ARC + RULER-multivalue @ 4k/8k only) for
                    ablations/sweeps; skips NIAH/LongBench/gen/PPL + 16k/32k.
    --noise-eval  : paper error-bar witness tier (ARC + RULER-multivalue @
                    4k/8k/16k); for the device-noise sweeps. Own file
                    tag `_noiseeval`. Mutually exclusive with --quick.
    --skip-baselines : don't compute fp16/backbone (reuse from the σ=0 main-run
                    file in analysis); the output holds only kv_noise points.
                    NUM_RUNS (env KV_NUM_RUNS, default 3) MC-averages each point.
    Defaults reproduce the FAITHFUL TurboQuant (L2-norm + data-free codebook)."""
    method = sys.argv[1] if len(sys.argv) > 1 else "cim_perchannel"
    if method not in VALID_METHODS:
        raise SystemExit(f"method must be one of {VALID_METHODS}, got {method!r}")
    noise_model, device, location, bits = "uniform", "RRAM1", "kv", []
    normalize, codebook = "l2", "theoretical"
    dac_bits, accum_noise = 0, 0.0
    quick = False
    noise_eval = False
    skip_baselines = False
    no_fp16 = False
    out_suffix = ""
    sigma_override = None
    args = sys.argv[2:]
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--neft":
            noise_model = "neft"; i += 1
        elif a == "--uniform":
            noise_model = "uniform"; i += 1
        elif a == "--device":
            device = args[i + 1]; i += 2
        elif a == "--location":
            location = args[i + 1]; i += 2
        elif a == "--normalize":
            normalize = args[i + 1]; i += 2
        elif a == "--codebook":
            codebook = args[i + 1]; i += 2
        elif a == "--dac":
            dac_bits = int(args[i + 1]); i += 2
        elif a == "--accum":
            accum_noise = float(args[i + 1]); i += 2
        elif a == "--quick":
            quick = True; i += 1
        elif a == "--noise-eval":
            noise_eval = True; i += 1
        elif a == "--skip-baselines":
            skip_baselines = True; i += 1
        elif a == "--no-fp16":
            no_fp16 = True; i += 1
        elif a == "--out-suffix":
            out_suffix = args[i + 1]; i += 2
        elif a == "--sigma":
            i += 1
            sigma_override = []
            while i < len(args) and not args[i].startswith("--"):
                sigma_override.append(float(args[i])); i += 1
        else:
            bits.append(int(a)); i += 1
    if device not in VALID_DEVICES:
        raise SystemExit(f"--device must be one of {VALID_DEVICES}, got {device!r}")
    if location not in VALID_LOCATIONS:
        raise SystemExit(f"--location must be one of {VALID_LOCATIONS}, got {location!r}")
    if normalize not in VALID_NORMALIZE:
        raise SystemExit(f"--normalize must be one of {VALID_NORMALIZE}, got {normalize!r}")
    if codebook not in VALID_CODEBOOK:
        raise SystemExit(f"--codebook must be one of {VALID_CODEBOOK}, got {codebook!r}")
    if location in ("q", "both") and method != "turboquant":
        raise SystemExit(f"--location {location} needs a rotation crossbar; only "
                         f"turboquant has one (got method={method!r})")
    if (dac_bits or accum_noise) and method != "turboquant":
        raise SystemExit("--dac/--accum model the rotation crossbar; only "
                         f"turboquant has one (got method={method!r})")
    if noise_eval and quick:
        raise SystemExit("--noise-eval and --quick are mutually exclusive tiers")
    bits = bits or [8, 4]
    return (method, bits, noise_model, device, location, sigma_override,
            normalize, codebook, dac_bits, accum_noise, quick,
            noise_eval, skip_baselines, out_suffix, no_fp16)


def _seed_model_level(results, model_id, backbone_key):
    """Copy fp16_baseline + backbone_only from the cim_perchannel 8-bit noise
    file if it exists (same model + backbone → identical model-level evals)."""
    cim_path = os.path.join(
        RESULTS_DIR,
        f"{_model_slug(model_id)}_{KV_BACKBONE_METHOD}_cim_perchannel8bit_noise.json")
    if not os.path.exists(cim_path):
        return
    with open(cim_path) as f:
        cim = json.load(f)
    if "fp16_baseline" not in results and "fp16_baseline" in cim:
        results["fp16_baseline"] = cim["fp16_baseline"]
    if backbone_key not in results and backbone_key in cim:
        results[backbone_key] = cim[backbone_key]


def run_one_bits(model_id, model, tokenizer, method, bits, k_bounds, v_bounds,
                 fp16_seed, tq_M=None, tq_cb=None, kvq_cb=None,
                 noise_model="uniform", device="RRAM1", location="kv",
                 sigma_list=None, normalize="l2", codebook="theoretical",
                 tq_diag=None, dac_bits=0, accum_noise=0.0, quick=False,
                 noise_eval=False, skip_baselines=False, out_suffix="",
                 tq_means=None):
    sigma_list = sigma_list if sigma_list is not None else KV_NOISE_SWEEP
    # File tag — keeps every variant in its OWN file so nothing reads stale cache.
    # turboquant: always tag the (normalize, codebook) combo (the new faithful
    # l2+theoretical thus never collides with the old std+calibrated files);
    # plus neft device, non-default injection location, and rotation-crossbar
    # MVM non-idealities (DAC bits / accumulation noise) when set.
    _cb_tag = {"theoretical": "theo", "calibrated": "cali",
               "half": "half", "half_pl": "halfpl"}[codebook]
    tq = (f"_{normalize}_{_cb_tag}" if method == "turboquant" else "")
    nm = "" if noise_model == "uniform" else f"_neft_{device}"
    loc = "" if location == "kv" else f"_{location}"
    xbar = (f"_dac{dac_bits}" if dac_bits else "") + \
           (f"_acc{accum_noise:g}" if accum_noise else "")
    qk = "_quick" if quick else ""   # lean tier -> own file (never pollutes full-suite cache)
    ne = "_noiseeval" if noise_eval else ""   # paper error-bar witness tier -> own file
    # out_suffix: keep parallel split-jobs (e.g. σ subsets, backbone-only) in
    # SEPARATE files so concurrent jobs never read-modify-write the same JSON.
    tag = f"{tq}{nm}{loc}{xbar}{qk}{ne}{out_suffix}"
    print("\n" + "#" * 70)
    print(f"# KV noise sweep [{method} @ {bits}-bit, {noise_model}, device={device}, "
          f"loc={location}]: {model_id}  "
          f"(backbone={KV_BACKBONE_METHOD} @ {LINEAR_W_NOISE*100:.0f}% wnoise)")
    print("#" * 70)

    out_path = os.path.join(
        RESULTS_DIR,
        f"{_model_slug(model_id)}_{KV_BACKBONE_METHOD}_{method}{bits}bit{tag}_noise.json")
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Loaded existing results from {out_path}")

    backbone_key = f"backbone_only_{LINEAR_W_NOISE*100:.1f}pct"

    if "experiment" not in results:
        n_params = sum(p.numel() for p in model.parameters())
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        results["experiment"] = {
            "date": datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            "model_id": model_id,
            "model_params_B": round(n_params / 1e9, 3),
            "gpu": gpu_name,
            "num_runs": NUM_RUNS,
            "kv_backbone_method": KV_BACKBONE_METHOD,
            "backbone_w_noise_pct": round(LINEAR_W_NOISE * 100, 2),
            "kv_noise_method": method,
            "kv_quant_bits": bits,
            "kv_noise_sweep": sigma_list,
            "noise_model": noise_model,
            "device": device,
            "noise_location": location,
        }
        if method == "turboquant":
            results["experiment"]["tq_normalize"] = normalize
            results["experiment"]["tq_codebook"] = codebook
            results["experiment"]["tq_debias"] = (
                os.environ.get("KV_DEBIAS", "0") == "1")
            results["experiment"]["tq_xbar_dac_bits"] = dac_bits
            results["experiment"]["tq_xbar_accum_noise"] = accum_noise
            if tq_diag:
                results["experiment"]["tq_dist_diagnostic"] = tq_diag
        # Storage-overhead ledger (saved as data for the paper's
        # "why TurboQuant" argument). half is recorded under its own tag.
        _ov_method = {"turboquant": "turboquant_half", "kivi_faithful": "kivi",
                      "kvquant_faithful": "kvquant"}.get(method, method)
        cfg = model.config
        _hd = getattr(cfg, "head_dim", None) or \
            cfg.hidden_size // cfg.num_attention_heads
        results["experiment"]["storage_overhead"] = metadata_overhead(
            _ov_method, head_dim=_hd, bits=bits, sparse_frac=KVQUANT_SPARSE_FRAC)

    # Model-level points (fp16 + backbone). With --skip-baselines we
    # don't seed/compute them at all — they're reused from the main run's file in the
    # final analysis — so the noise-job file holds only its own kv_noise points.
    if not skip_baselines:
        # seed from the cim noise file, else use the freshly computed fp16
        # baseline, else (backbone) compute now — averaged over NUM_RUNS so the
        # backbone reference gets the same mean±std treatment as half.
        _seed_model_level(results, model_id, backbone_key)
        if "fp16_baseline" not in results and fp16_seed is not None:
            results["fp16_baseline"] = fp16_seed
        if backbone_key not in results:
            print(f"\n[backbone only, {KV_BACKBONE_METHOD} @ w_noise={LINEAR_W_NOISE*100:.1f}%, "
                  f"KV=fp16] (N={NUM_RUNS})")
            bb_runs = []
            for r in range(NUM_RUNS):
                torch.manual_seed(KV_NOISE_SEED_BASE + r)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(KV_NOISE_SEED_BASE + r)
                bb_runs.append(_evaluate_all(model, tokenizer, quick=quick,
                                             noise_eval=noise_eval))
            results[backbone_key] = _aggregate_runs(bb_runs)
    _save(results, out_path)

    noise_results = results.get("kv_noise", {})
    for sigma in sigma_list:
        key = f"{sigma*100:.3f}pct"
        if key in noise_results:
            print(f"\n[KV noise σ={sigma*100:.3f}%] (cached, skip)")
            continue
        print(f"\n[noise σ={sigma*100:.3f}%, {method} {bits}-bit, {noise_model}, "
              f"device={device}, loc={location}]")
        # Split σ across the chosen injection point(s): rotation crossbar (q),
        # KV storage (kv), or both.
        kv_sigma = sigma if location in ("kv", "both") else 0.0
        q_sigma = sigma if location in ("q", "both") else 0.0
        if method == "turboquant":
            hook = KVCacheQuantHook(model, method, k_bounds, v_bounds, bits=bits,
                                    noise=kv_sigma, q_noise=q_sigma,
                                    noise_model=noise_model, device=device,
                                    tq_M=tq_M, tq_codebooks=tq_cb[bits],
                                    normalize=normalize, dac_bits=dac_bits,
                                    accum_noise=accum_noise, tq_means=tq_means)
        else:
            hook = KVCacheQuantHook(model, method, k_bounds, v_bounds, bits=bits,
                                    sparse_frac=KVQUANT_SPARSE_FRAC, noise=kv_sigma,
                                    noise_model=noise_model, device=device,
                                    kvq_luts=(kvq_cb[bits] if kvq_cb else None))
        hook.register()
        # MC average over NUM_RUNS KV/Q device-noise draws. Seed = base +
        # run_index: varies across runs (real averaging) but is identical
        # across devices/methods at the same run_index (paired comparison).
        runs = []
        for r in range(NUM_RUNS):
            torch.manual_seed(KV_NOISE_SEED_BASE + r)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(KV_NOISE_SEED_BASE + r)
            runs.append(_evaluate_all(model, tokenizer, quick=quick,
                                      noise_eval=noise_eval))
        noise_results[key] = _aggregate_runs(runs)
        hook.remove()
        results["kv_noise"] = noise_results
        _save(results, out_path)


def run_one_model(model_id, method, bits_list,
                  noise_model="uniform", device="RRAM1", location="kv",
                  sigma_list=None, normalize="l2", codebook="theoretical",
                  dac_bits=0, accum_noise=0.0, quick=False,
                  noise_eval=False, skip_baselines=False, out_suffix="",
                  no_fp16=False):
    backbone_key = f"backbone_only_{LINEAR_W_NOISE*100:.1f}pct"

    # FP16 baseline only if the cim noise file can't seed it. --skip-baselines
    # skips fp16+backbone; --no-fp16 (backbone-only split) skips ONLY fp16
    # (reuses an existing fp16 result) but still does backbone.
    fp16_seed = None
    if not skip_baselines and not no_fp16:
        need_fp16 = True
        cim_path = os.path.join(
            RESULTS_DIR,
            f"{_model_slug(model_id)}_{KV_BACKBONE_METHOD}_cim_perchannel8bit_noise.json")
        if os.path.exists(cim_path):
            with open(cim_path) as f:
                need_fp16 = "fp16_baseline" not in json.load(f)
        if need_fp16:
            model, tokenizer = load_fp16_model(model_id)
            print("\n[fp16 baseline]")
            fp16_seed = _aggregate_runs([_evaluate_all(model, tokenizer, quick=quick,
                                                       noise_eval=noise_eval)])
            release_fp16_model()

    # Backbone + calibration (shared across all requested bit-widths).
    model, tokenizer = load_fp16_model(model_id)
    cleanup, info = prepare_method(KV_BACKBONE_METHOD, model, tokenizer, SPINQUANT_R_PATH)
    print(f"backbone={info}")

    kv_bounds = calibrate_kv_bounds_per_channel(model, tokenizer, num_samples=CALIB_SAMPLES)
    k_bounds = {n: b for n, b in kv_bounds.items() if n.split(".")[-1] == "k_proj"}
    v_bounds = {n: b for n, b in kv_bounds.items() if n.split(".")[-1] == "v_proj"}

    tq_M = tq_cb = tq_diag = tq_means = None
    if method == "turboquant":
        tq_M, tq_cb, tq_diag, tq_means = calibrate_turboquant_codebooks(
            model, tokenizer, bits_list=bits_list, num_samples=CALIB_SAMPLES,
            normalize=normalize, codebook_mode=codebook)

    # KVQuant faithful: offline nuq LUTs (per-channel K range + k-means LUT +
    # dense-sparse). KIVI faithful is tuning-free (no calibration). Both baselines
    # calibrate on the CLEAN model, BEFORE the backbone weight-noise injection —
    # same convention as the TurboQuant codebooks above.
    kvq_cb = None
    if method == "kvquant_faithful":
        kvq_cb = calibrate_kvquant(model, tokenizer, bits_list=bits_list,
                                   num_samples=CALIB_SAMPLES)

    weight_cache = snapshot_weights(model)
    # Fixed backbone realization (shared across devices/methods/runs) so it is
    # not a confounder and σ=0 matches exactly across noise models.
    inject_weight_noise(model, LINEAR_W_NOISE, cache=weight_cache,
                        seed=BACKBONE_NOISE_SEED)

    for bits in bits_list:
        run_one_bits(model_id, model, tokenizer, method, bits, k_bounds, v_bounds,
                     fp16_seed, tq_M=tq_M, tq_cb=tq_cb, kvq_cb=kvq_cb,
                     noise_model=noise_model, device=device, location=location,
                     sigma_list=sigma_list, normalize=normalize, codebook=codebook,
                     tq_diag=tq_diag, dac_bits=dac_bits, accum_noise=accum_noise,
                     quick=quick, noise_eval=noise_eval, skip_baselines=skip_baselines,
                     out_suffix=out_suffix, tq_means=tq_means)

    cleanup()
    release_fp16_model()


def main():
    (method, bits_list, noise_model, device, location, sigma_override,
     normalize, codebook, dac_bits, accum_noise, quick,
     noise_eval, skip_baselines, out_suffix, no_fp16) = _parse_args()
    print(f"== KV noise sweep: method={method}, bits={bits_list}, "
          f"noise_model={noise_model}, device={device}, location={location}, "
          f"normalize={normalize}, codebook={codebook}, "
          f"dac={dac_bits}, accum={accum_noise}, quick={quick}, "
          f"noise_eval={noise_eval}, skip_baselines={skip_baselines}, "
          f"num_runs={NUM_RUNS}, "
          f"sigma={'config' if sigma_override is None else sigma_override} ==")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # KV_MODEL env override: select the model per run without editing config.
    _env_model = os.environ.get("KV_MODEL", "").strip()
    model_list = [_env_model] if _env_model else MODELS
    for model_id in model_list:
        try:
            run_one_model(model_id, method, bits_list,
                          noise_model=noise_model, device=device, location=location,
                          sigma_list=sigma_override,
                          normalize=normalize, codebook=codebook,
                          dac_bits=dac_bits, accum_noise=accum_noise, quick=quick,
                          noise_eval=noise_eval, skip_baselines=skip_baselines,
                          out_suffix=out_suffix, no_fp16=no_fp16)
        except Exception as e:
            print(f"!! Error on {model_id}: {e}")
            import traceback
            traceback.print_exc()
            release_fp16_model()


if __name__ == "__main__":
    main()
