"""
KV-cache CIM noise sweep on a working W8A8 backbone.

Backbone = the validated QuaRot W8A8 path from backbone_methods.py (PPL ~13.3),
held fixed at LINEAR_W_NOISE weight noise. On top of it we register the
CIMKVCacheHook (quant→noise→quant on k_proj/v_proj outputs) and sweep KV noise
σ across KV_NOISE_SWEEP. Weight noise is re-sampled each run so the NUM_RUNS
average reflects both weight-noise and KV-noise randomness.

Benchmark suite is the long-context-focused one: ARC-C / MMLU / LAMBADA (short
controls) + LongBench + NIAH + RULER (the actual KV signal).

Results → results/kv/<model_slug>_<method>.json
"""

import torch.utils._pytree as _pytree
if not hasattr(_pytree, "register_pytree_node"):
    _pytree.register_pytree_node = _pytree._register_pytree_node

import json
import os
import time
import datetime
import torch

from analog_llama import load_fp16_model, release_fp16_model
from backbone_methods import prepare_method, snapshot_weights, inject_weight_noise
from kvcache_noise import (calibrate_kv_bounds_per_channel, KVCacheQuantHook,
                           calibrate_turboquant_codebooks)
from evaluate import (evaluate_lmeval, evaluate_wikitext_ppl, evaluate_niah,
                      evaluate_ruler, evaluate_longbench, evaluate_generation)
from config import (LINEAR_W_NOISE, MODELS,
                    NUM_RUNS, CALIB_SAMPLES, SPINQUANT_R_PATH, KV_BACKBONE_METHOD,
                    KV_METHODS, KV_QUANT_BITS, KV_BITS_SWEEP, KVQUANT_SPARSE_FRAC,
                    ENABLE_LMEVAL, ENABLE_WIKITEXT_PPL, ENABLE_NIAH, ENABLE_RULER,
                    ENABLE_LONGBENCH, ENABLE_GENERATION,
                    LONGBENCH_TASKS, LONGBENCH_NUM_SAMPLES, LONGBENCH_MAX_LENGTH,
                    GEN_DATASET, GEN_NUM_SAMPLES, GEN_MAX_NEW_TOKENS,
                    NIAH_CONTEXT_LENGTHS, NIAH_NUM_SAMPLES,
                    RULER_CONTEXT_LENGTHS, RULER_NUM_SAMPLES, RULER_TASKS)

RESULTS_DIR = "results/kv"


def _model_slug(model_id: str) -> str:
    if os.path.isabs(model_id):
        return os.path.basename(model_id.rstrip("/"))
    return model_id.replace("/", "__")


def _save(results, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved → {path}")


def _mean_std(vals):
    if not vals:
        return None, None
    m = sum(vals) / len(vals)
    s = (sum((v - m) ** 2 for v in vals) / len(vals)) ** 0.5 if len(vals) > 1 else 0.0
    return m, s


def _evaluate_all(model, tokenizer, quick=False, noise_eval=False):
    """Eval tiers:
      full (default) : everything enabled in config (ARC + RULER MK/MV @ all
                       lengths + LongBench + generation; NIAH per ENABLE_NIAH).
      quick          : ARC + RULER-multivalue @ 4k/8k only (legacy lean tier).
      noise_eval     : ARC + RULER-multivalue @ 4k/8k/16k — the paper error-bar
                       witness scope for the device-noise sweeps. MV is
                       the hardest retrieval task, so if it holds under noise the
                       saturated NIAH/MK do too; LongBench/gen are skipped (noisy
                       + expensive, averaged separately at σ=0 in the main table)."""
    lean = quick or noise_eval
    out = {}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    if ENABLE_LMEVAL:
        out["lmeval"] = evaluate_lmeval(model, tokenizer)
    if ENABLE_WIKITEXT_PPL and not lean:
        out["wikitext_ppl"] = evaluate_wikitext_ppl(model, tokenizer)
    if ENABLE_NIAH and not lean:
        out["niah"] = evaluate_niah(model, tokenizer,
                                    context_lengths=tuple(NIAH_CONTEXT_LENGTHS),
                                    num_samples=NIAH_NUM_SAMPLES)
    if ENABLE_RULER:
        if noise_eval:
            # Default witness scope = MV @ {4,8,16k}. Override with
            # KV_NOISE_EVAL_CTX="32768" (comma-sep) to fill the 32k robustness
            # point without re-running the lower lengths (own --out-suffix file).
            env_ctx = os.environ.get("KV_NOISE_EVAL_CTX", "").strip()
            ruler_ctx = (tuple(int(c) for c in env_ctx.split(","))
                         if env_ctx else (4096, 8192, 16384))
            ruler_tasks = ("niah_multivalue",)
        elif quick:
            ruler_ctx = (4096, 8192)
            ruler_tasks = ("niah_multivalue",)
        else:
            ruler_ctx = tuple(RULER_CONTEXT_LENGTHS)
            ruler_tasks = tuple(RULER_TASKS)
        out["ruler"] = evaluate_ruler(model, tokenizer,
                                      context_lengths=ruler_ctx,
                                      num_samples=RULER_NUM_SAMPLES,
                                      tasks=ruler_tasks)
    if ENABLE_LONGBENCH and not lean:
        out["longbench"] = evaluate_longbench(model, tokenizer,
                                              tasks=LONGBENCH_TASKS,
                                              num_samples=LONGBENCH_NUM_SAMPLES,
                                              max_length=LONGBENCH_MAX_LENGTH)
    if ENABLE_GENERATION and not lean:
        out["generation"] = evaluate_generation(model, tokenizer,
                                                dataset_id=GEN_DATASET,
                                                num_samples=GEN_NUM_SAMPLES,
                                                max_new_tokens=GEN_MAX_NEW_TOKENS)
    out["latency_sec"] = round(time.time() - t0, 1)
    out["peak_memory_GB"] = (round(torch.cuda.max_memory_allocated() / 1e9, 3)
                             if torch.cuda.is_available() else None)
    return out


def _agg_ctx(runs, key):
    """Aggregate a {ctx_len: {accuracy}} metric (NIAH) across runs."""
    agg = {}
    for ctx_len in runs[0][key]:
        vals = [r[key][ctx_len]["accuracy"] for r in runs if r.get(key, {}).get(ctx_len)]
        m, s = _mean_std(vals)
        agg[str(ctx_len)] = {"accuracy_mean": round(m, 2), "accuracy_std": round(s, 2),
                             "count": runs[0][key][ctx_len]["count"]}
    return agg


def _aggregate_runs(runs):
    agg = {}
    if runs[0].get("lmeval"):
        agg["lmeval"] = {}
        for task in runs[0]["lmeval"]:
            vals = [r["lmeval"][task] for r in runs if r.get("lmeval", {}).get(task) is not None]
            m, s = _mean_std(vals)
            agg["lmeval"][task] = ({"mean": round(m, 2), "std": round(s, 2),
                                    "raw": [round(v, 2) for v in vals]}
                                   if m is not None else None)
    if runs[0].get("wikitext_ppl") is not None:
        vals = [r["wikitext_ppl"] for r in runs if r.get("wikitext_ppl") is not None]
        m, s = _mean_std(vals)
        agg["wikitext_ppl"] = {"mean": round(m, 4), "std": round(s, 4)}
    if runs[0].get("niah"):
        agg["niah"] = _agg_ctx(runs, "niah")
    if runs[0].get("ruler"):
        agg["ruler"] = {}
        for task in runs[0]["ruler"]:
            agg["ruler"][task] = {}
            for ctx_len in runs[0]["ruler"][task]:
                vals = [r["ruler"][task][ctx_len]["accuracy"] for r in runs
                        if r.get("ruler", {}).get(task, {}).get(ctx_len)]
                m, s = _mean_std(vals)
                agg["ruler"][task][str(ctx_len)] = {
                    "accuracy_mean": round(m, 2), "accuracy_std": round(s, 2),
                    "accuracy_raw": [round(v, 2) for v in vals],
                    "count": runs[0]["ruler"][task][ctx_len]["count"]}
    if runs[0].get("longbench"):
        agg["longbench"] = {}
        for task in runs[0]["longbench"]:
            if task == "avg_f1":
                vals = [r["longbench"]["avg_f1"] for r in runs
                        if r.get("longbench", {}).get("avg_f1") is not None]
                m, s = _mean_std(vals)
                agg["longbench"]["avg_f1"] = {"mean": round(m, 2), "std": round(s, 2),
                                              "raw": [round(v, 2) for v in vals]}
            elif "rouge_l" in runs[0]["longbench"][task]:        # gov_report (ROUGE-L)
                vals = [r["longbench"][task]["rouge_l"] for r in runs
                        if r.get("longbench", {}).get(task)]
                m, s = _mean_std(vals)
                agg["longbench"][task] = {"rouge_l_mean": round(m, 2), "rouge_l_std": round(s, 2),
                                          "rouge_l_raw": [round(v, 2) for v in vals],
                                          "count": runs[0]["longbench"][task]["count"]}
            else:                                                # extractive QA (F1)
                vals = [r["longbench"][task]["f1"] for r in runs
                        if r.get("longbench", {}).get(task)]
                m, s = _mean_std(vals)
                agg["longbench"][task] = {"f1_mean": round(m, 2), "f1_std": round(s, 2),
                                          "f1_raw": [round(v, 2) for v in vals],
                                          "count": runs[0]["longbench"][task]["count"]}
    if runs[0].get("generation"):
        agg["generation"] = {}
        for key in ("rouge_l", "bleu"):
            vals = [r["generation"][key] for r in runs
                    if r.get("generation", {}).get(key) is not None]
            m, s = _mean_std(vals)
            agg["generation"][key] = {"mean": round(m, 2), "std": round(s, 2),
                                      "raw": [round(v, 2) for v in vals]}
        agg["generation"]["count"] = runs[0]["generation"].get("count")
    lats = [r["latency_sec"] for r in runs if r.get("latency_sec") is not None]
    if lats:
        m, s = _mean_std(lats)
        agg["latency_sec"] = {"mean": round(m, 1), "std": round(s, 1)}
    mems = [r["peak_memory_GB"] for r in runs if r.get("peak_memory_GB") is not None]
    if mems:
        agg["peak_memory_GB"] = {"max": round(max(mems), 3)}
    return agg


def run_one_model(model_id: str):
    print("\n" + "#" * 70)
    print(f"# KV quant-method comparison: {model_id}  (backbone={KV_BACKBONE_METHOD} @ {LINEAR_W_NOISE*100:.0f}% wnoise)")
    print("#" * 70)

    out_path = os.path.join(RESULTS_DIR,
                            f"{_model_slug(model_id)}_{KV_BACKBONE_METHOD}_kvmethods.json")

    # Reuse already-computed data (fp16 baseline, backbone-only, 8-bit KV) from a
    # prior run so the bit sweep only spends GPU time on the missing 4/3/2-bit
    # points. The backbone itself is always rebuilt — it's needed to host the
    # KV hooks — but its evaluation is skipped if already on disk.
    results = {}
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        print(f"Loaded existing results from {out_path} "
              f"(have: {', '.join(k for k in results if k != 'experiment')})")

    backbone_key = f"backbone_only_{LINEAR_W_NOISE*100:.1f}pct"

    # ---- FP16 baseline (clean, no method) — only if missing ----
    if "fp16_baseline" not in results:
        model, tokenizer = load_fp16_model(model_id)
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
            "kv_methods": KV_METHODS,
        }
        print("\n[fp16 baseline]")
        results["fp16_baseline"] = _aggregate_runs([_evaluate_all(model, tokenizer)])
        _save(results, out_path)
        release_fp16_model()

    # Record the bit grid actually present in this file (8 from the prior run +
    # the sweep points below).
    results.setdefault("experiment", {})["kv_bits"] = sorted(
        set([KV_QUANT_BITS] + list(KV_BITS_SWEEP)), reverse=True)

    # ---- Apply working W8A8 backbone once, snapshot quantized weights ----
    model, tokenizer = load_fp16_model(model_id)
    cleanup, info = prepare_method(KV_BACKBONE_METHOD, model, tokenizer, SPINQUANT_R_PATH)
    results["backbone_info"] = info

    # Per-channel KV bounds on the clean quantized backbone (calibrate BEFORE
    # weight noise — calibration is noise-free by convention). Bounds are
    # bit-independent (per-channel abs-max), so one calibration serves all bits.
    kv_bounds = calibrate_kv_bounds_per_channel(model, tokenizer, num_samples=CALIB_SAMPLES)
    k_bounds = {n: b for n, b in kv_bounds.items() if n.split(".")[-1] == "k_proj"}
    v_bounds = {n: b for n, b in kv_bounds.items() if n.split(".")[-1] == "v_proj"}

    # Fix the backbone at LINEAR_W_NOISE (2%) for ALL conditions — a single
    # weight-noise draw shared across KV methods/bits so the only thing that
    # differs between conditions is the KV-quant scheme and bit-width.
    weight_cache = snapshot_weights(model)
    inject_weight_noise(model, LINEAR_W_NOISE, cache=weight_cache)
    _save(results, out_path)

    # ---- Backbone-only (QuaRot W8A8 + 2% wnoise, KV cache FP16) — if missing ----
    if backbone_key not in results:
        print(f"\n[backbone only, {KV_BACKBONE_METHOD} @ w_noise={LINEAR_W_NOISE*100:.1f}%, KV=fp16]")
        results[backbone_key] = _aggregate_runs([_evaluate_all(model, tokenizer)])
        _save(results, out_path)

    # TurboQuant codebooks: calibrated once on the real post-rotation K/V
    # coordinate distribution (the synthetic N(0,1) codebook gave ~4.5% V error
    # at 8-bit — the head_dim=64 rotation does not Gaussianize V).
    tq_M, tq_cb = None, None
    if "turboquant" in KV_METHODS:
        tq_M, tq_cb, *_ = calibrate_turboquant_codebooks(
            model, tokenizer, bits_list=sorted(set([KV_QUANT_BITS] + list(KV_BITS_SWEEP))),
            num_samples=CALIB_SAMPLES)

    # ---- KV quant-method × bit-width sweep ----
    # Nested structure kv_methods_bits[method][bits]; seed the 8-bit column from
    # the prior flat kv_methods block so the figure has the full 8/4/3/2 curve.
    bitsweep = results.get("kv_methods_bits", {})
    for method, data in results.get("kv_methods", {}).items():
        bitsweep.setdefault(method, {})[str(KV_QUANT_BITS)] = data

    for method in KV_METHODS:
        for bits in KV_BITS_SWEEP:
            if str(bits) in bitsweep.get(method, {}):
                print(f"\n[KV method = {method}, {bits}-bit] (cached, skip)")
                continue
            print(f"\n[KV method = {method}, {bits}-bit]")
            hook = KVCacheQuantHook(model, method, k_bounds, v_bounds,
                                    bits=bits, sparse_frac=KVQUANT_SPARSE_FRAC,
                                    tq_M=tq_M,
                                    tq_codebooks=(tq_cb[bits] if tq_cb else None))
            hook.register()
            bitsweep.setdefault(method, {})[str(bits)] = _aggregate_runs(
                [_evaluate_all(model, tokenizer)])
            hook.remove()
            results["kv_methods_bits"] = bitsweep
            _save(results, out_path)

    cleanup()
    release_fp16_model()


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    for model_id in MODELS:
        try:
            run_one_model(model_id)
        except Exception as e:
            print(f"!! Error on {model_id}: {e}")
            import traceback
            traceback.print_exc()
            release_fp16_model()


if __name__ == "__main__":
    main()
