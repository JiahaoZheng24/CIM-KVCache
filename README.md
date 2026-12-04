# Interface-Aware KV Cache Quantization for Dense On-Chip NVM in Long-Context LLM Decoding

Jiahao Zheng, Yifan Qin, Xiaobo Sharon Hu, Yiyu Shi

[[arXiv](https://arxiv.org/abs/2609.05764)] [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for the ICCAD 2026 paper "Interface-Aware KV Cache Quantization for Dense On-Chip NVM in Long-Context LLM Decoding".

## Overview

The key-value (KV) cache is the dominant memory bottleneck in long-context LLM decoding: every step reads it entirely, so decoding is memory-bandwidth bound. Holding a quantized KV cache in dense on-chip non-volatile memory (NVM) removes the off-chip transfer. Existing KV quantization methods, however, were designed for GPU-style memory systems: KIVI attaches per-group metadata, adding about 25% to the stored KV cache, and KVQuant keeps sparse full-precision outliers that a dense array cannot hold in place.

We design a KV quantization scheme matched to an NVM read interface with fixed-range converters. A randomized Hadamard rotation and per-vector normalization give every coordinate the same range, so one fixed codebook for keys and one for values, each shared across all tokens, serve the entire KV cache. The codebook thresholds are programmed once as the read converter's reference levels. Dequantization is a 16-entry lookup and one norm multiply, and the only per-vector metadata is one fp16 norm (about 3%). A small static analog crossbar holds the rotation; attention runs in on-chip digital logic.

<div align="center">
  <img src="figures/fig1_kv_cache_options.png" width="85%" alt="Three ways to hold the KV cache">
  <p><em>Three ways to hold the KV cache, from a GPU-style memory system to the proposed NVM interface.</em></p>
</div>

<div align="center">
  <img src="figures/fig2_dataflow.png" width="75%" alt="Proposed data path">
  <p><em>Proposed data path: a static write-once crossbar holds the rotation; keys and values are stored as 4-bit codes in dense NVM.</em></p>
</div>

## Results

Four-bit KV cache without device noise. Each cell lists Llama-3.2-3B / Llama-3.1-8B / Qwen2.5-14B. **half** is our format (data-free key codebook, calibrated value codebook); **theo** and **cali** are its fully data-free and fully calibrated variants. All methods run on the same QuaRot W8A8 backbone with 2% weight noise; **backbone** keeps the KV cache in FP16.

| Method | ARC-c ↑ | WikiText PPL ↓ | RULER-MV ↑ | LongBench F1 ↑ | SAMSum ROUGE-L ↑ |
|---|---|---|---|---|---|
| **half (ours)** | 43.3 / 52.4 / 69.1 | 12.5 / 7.9 / 6.3 | 80.4 / 98.1 / 94.9 | 27.2 / 15.7 / 11.7 | 26.5 / 29.1 / 29.8 |
| theo (ours) | 36.2 / 47.4 / 54.7 | 15.4 / 21.0 / 52.9 | 66.9 / 56.0 / 11.1 | 22.8 / 14.3 / 10.3 | 21.8 / 9.7 / 24.3 |
| cali (ours) | 42.5 / 53.3 / 63.2 | 12.5 / 7.9 / 9.8 | 81.8 / 98.8 / 73.9 | 26.5 / 15.6 / 10.5 | 26.4 / 29.7 / 27.1 |
| KIVI | 46.3 / 56.4 / 69.3 | 11.1 / 7.4 / 5.9 | 89.0 / 100 / 98.5 | 27.2 / 20.1 / 12.9 | 27.4 / 27.8 / 31.3 |
| KVQuant | 44.3 / 55.0 / 68.1 | 12.2 / 7.7 / 6.3 | 86.5 / 99.1 / 96.5 | 26.0 / 19.9 / 12.4 | 27.8 / 29.4 / 29.6 |
| backbone | 47.6 / 57.3 / 69.1 | 11.2 / 7.4 / 5.9 | 90.5 / 100 / 99.1 | 26.7 / 20.0 / 12.8 | 28.1 / 29.7 / 30.5 |

RULER-MV is the mean over 4K to 32K contexts; LongBench is the average F1 over NarrativeQA, Qasper and HotpotQA. On Qwen2.5-14B, **half** removes the projections' bias before quantization; the **theo** and **cali** 14B entries do not.

KIVI and KVQuant remain more accurate in software. The advantage of our format is at the memory interface, evaluated on the same NVM substrate at head dimension 128:

| Method | Metadata | Effective bits / coord | Read path | KV read energy (normalized) |
|---|---|---|---|---|
| **Ours** | 3.1% | 4.1 | LUT + 1 mul | 1.00× |
| KIVI | 25% | 5.0 | fetch + d MAC | 3.64× |
| KVQuant | 7.1% | 4.3 | LUT + gather + MAC | 3.11× |

The four-bit cache also holds up under device noise. Multi-value retrieval stays flat up to 3% storage noise (relative to full scale), and the analog rotation crossbar (2% conductance noise, 6-bit DAC, 2% accumulation noise) costs little accuracy compared with an ideal rotation:

<div align="center">
  <img src="figures/fig3_kv_storage_noise.png" width="70%" alt="KV storage noise">
  <p><em>KV storage noise: multi-value retrieval by context length (mean ± std over three runs).</em></p>
</div>

<div align="center">
  <img src="figures/fig4_crossbar_noise.png" width="60%" alt="Rotation crossbar non-idealities">
  <p><em>Ideal rotation vs. analog rotation crossbar.</em></p>
</div>

## Requirements

- Linux with an NVIDIA GPU. The paper's experiments ran on one NVIDIA H200 (141 GB); the 3B model also fits on a 48 GB GPU.
- Python 3.10, PyTorch 2.6 and transformers 4.46.0 (other packages in [requirements.txt](requirements.txt)).
- [QuaRot](https://github.com/spcl/QuaRot) and [fast-hadamard-transform](https://github.com/Dao-AILab/fast-hadamard-transform) for the W8A8 backbone.
- Access to the Llama models on the Hugging Face Hub.

## Installation

```bash
git clone https://github.com/JiahaoZheng24/CIM-KVCache.git
cd CIM-KVCache

conda create -n cim_kvcache python=3.10 -y
conda activate cim_kvcache
pip install torch==2.6.0            # choose the build that matches your CUDA version
pip install -r requirements.txt
pip install --no-build-isolation \
    git+https://github.com/Dao-AILab/fast-hadamard-transform.git@e7706faf8d1c3b9f241e36860640ad1dac644ede

# QuaRot provides the rotation backbone and is imported from ./QuaRot
git clone https://github.com/spcl/QuaRot.git
git -C QuaRot checkout 5008669b08c1f11f9b64d52d16fddd47ca754c5a

# Llama models are gated on the Hugging Face Hub
hf auth login                       # or: export HF_TOKEN=<your token>
```

Datasets are downloaded from the Hugging Face Hub on first use (WikiText-2, LongBench, a SAMSum mirror, and ARC-Challenge through lm-eval). The NIAH and RULER prompts are generated from WikiText-2.

## Usage

Run all commands from the repository root. Select the model with `KV_MODEL`:

```bash
export KV_MODEL=meta-llama/Llama-3.2-3B-Instruct    # or meta-llama/Llama-3.1-8B-Instruct, Qwen/Qwen2.5-14B-Instruct
export KV_RULER_SAMPLES=50
```

### Accuracy without device noise (main table)

```bash
export KV_NUM_RUNS=1        # sigma = 0 is deterministic

# ours (half codebook); this run also evaluates the FP16 and backbone references
python run_kv_noise.py turboquant 4 --codebook half --sigma 0 --out-suffix _cmp
# fully data-free and fully calibrated codebooks
python run_kv_noise.py turboquant 4 --codebook theoretical --skip-baselines --sigma 0 --out-suffix _cmp
python run_kv_noise.py turboquant 4 --codebook calibrated  --skip-baselines --sigma 0 --out-suffix _cmp
# baselines
python run_kv_noise.py kivi_faithful    4 --skip-baselines --sigma 0 --out-suffix _cmp
python run_kv_noise.py kvquant_faithful 4 --skip-baselines --sigma 0 --out-suffix _cmp
```

For Qwen2.5-14B, our method removes the k/v projection bias before quantization:

```bash
KV_DEBIAS=1 python run_kv_noise.py turboquant 4 --codebook half --skip-baselines --sigma 0 --out-suffix _cmp_debias
```

Baselines at matched storage, and without the full-precision side structures a dense array cannot hold:

```bash
# KIVI at 3 bits (about 4 effective bits including metadata)
python run_kv_noise.py kivi_faithful 3 --skip-baselines --sigma 0 --out-suffix _isocap
# KIVI without fp16 residual tokens, KVQuant without fp16 outliers
KV_ISO_HW=1 python run_kv_noise.py kivi_faithful    4 --skip-baselines --sigma 0 --out-suffix _isohw
KV_ISO_HW=1 python run_kv_noise.py kvquant_faithful 4 --skip-baselines --sigma 0 --out-suffix _isohw
```

### KV storage noise

```bash
export KV_NUM_RUNS=3
python run_kv_noise.py turboquant 4 --codebook half --location kv --noise-eval --skip-baselines \
    --sigma 0.01 0.02 0.03 0.04 0.05 --out-suffix _kvnoise
KV_NOISE_EVAL_CTX=32768 python run_kv_noise.py turboquant 4 --codebook half --location kv --noise-eval \
    --skip-baselines --sigma 0.01 0.02 0.03 0.04 0.05 --out-suffix _kvnoise32k
```

Replace `turboquant 4 --codebook half` with `kivi_faithful 4` to run KIVI under the same noise.

### Rotation-crossbar non-idealities

```bash
KV_NUM_RUNS=3 python run_kv_noise.py turboquant 4 --codebook half \
    --location q --sigma 0.02 --dac 6 --accum 0.02 --skip-baselines --out-suffix _qxbar
```

### Hardware cost model and figures

```bash
python cim_cost.py               # KV storage, read energy and area estimates
python plot_paper_figures.py     # redraws the two noise figures from results/kv
```

### Sanity checks

```bash
python -m tests.verify_baselines        # KIVI / KVQuant quantizers (CPU)
python -m tests.verify_qjl              # QJL residual (CPU)
python -m tests.verify_rope_equiv       # rotation before vs. after RoPE, synthetic keys (CPU)
python -m tests.verify_debias_recon     # bias removal (CPU)
KV_MODEL=meta-llama/Llama-3.2-3B-Instruct python -m tests.verify_rope_equiv_realk   # same check with real keys (GPU)
KV_MODEL=Qwen/Qwen2.5-14B-Instruct python -m tests.verify_qwen_quarot             # QuaRot port for Qwen2 (GPU)
```

## Arguments

```
python run_kv_noise.py <method> [bits ...] [options]

method             turboquant | kivi_faithful | kvquant_faithful
                   (cim_perchannel | kivi | kvquant: simplified variants from early exploration)
bits               one or more KV bit-widths (default: 8 4)
--codebook C       turboquant codebook: half (ours: keys data-free, values calibrated) |
                   theoretical (fully data-free) | calibrated | half_pl (values calibrated per layer)
--normalize N      turboquant normalization: l2 (default) | std
--location L       where noise is injected: kv (KV storage, default) | q (rotation crossbar) | both
--sigma s ...      noise levels as fractions of full scale (default: KV_NOISE_SWEEP in config.py)
--dac B            input DAC bits of the rotation crossbar (0 = ideal)
--accum S          accumulation noise of the rotation crossbar, relative to the output range
--noise-eval       evaluation for noise sweeps: ARC-c and RULER-MV at 4K / 8K / 16K
--quick            shorter evaluation: ARC-c and RULER-MV at 4K / 8K
--skip-baselines   do not evaluate the FP16 and backbone references
--no-fp16          skip only the FP16 reference
--out-suffix S     suffix added to the output file name
--neft --device D  state-dependent device noise (RRAM1 | FeFET2 | RRAM4 | FeFET6) instead of uniform noise
```

| Environment variable | Meaning |
|---|---|
| `KV_MODEL` | Hugging Face model id (default: first entry of `MODELS` in config.py) |
| `KV_NUM_RUNS` | noise draws per point (default 3) |
| `KV_RULER_SAMPLES` | RULER samples per context length (default 20; the paper uses 50) |
| `KV_NOISE_EVAL_CTX` | comma-separated RULER-MV context lengths for `--noise-eval` (default 4096,8192,16384) |
| `KV_DEBIAS` | `1` removes the k/v projection bias before quantization (used for Qwen2.5-14B) |
| `KV_ISO_HW` | `1` drops KIVI's fp16 residual tokens and KVQuant's fp16 outliers |
| `KV_POSTROPE` | `1` quantizes keys after RoPE (sanity check) |
| `KV_QJL_M` | enables a QJL residual on keys with this sketch dimension (ablation; 0 = off) |
| `SPINQUANT_R_PATH` | learned SpinQuant rotation, only for a SpinQuant backbone |

## Output

Each run writes `results/kv/<model>_quarot_<method><bits>bit<tags>_noise.json`. The file holds the run settings (`experiment`), the FP16 and backbone references unless `--skip-baselines` is set, and one entry per noise level under `kv_noise` with the mean and standard deviation of every metric. Points already present in the file are skipped when a command is run again. [results/README.md](results/README.md) lists which files produce each table and figure of the paper.

## Repository structure

```
├── run_kv_noise.py         # entry point for all paper experiments
├── run_kv_sweep.py         # evaluation helpers; noise-free comparison of KV schemes
├── kvcache_noise.py        # our KV format (rotation, normalization, codebooks), noise models, KV hooks
├── baselines_kv.py         # KIVI and KVQuant quantizers, metadata accounting
├── backbone_methods.py     # QuaRot W8A8 backbone and analog weight noise
├── apply_quarot.py         # QuaRot adapter (GQA-aware rotation, Qwen2 support)
├── apply_spinquant.py      # optional SpinQuant backbone
├── analog_llama.py         # model loading
├── evaluate.py             # ARC-c, WikiText, NIAH, RULER, LongBench, SAMSum
├── cim_cost.py             # analytic storage, energy and area model
├── plot_paper_figures.py   # redraws the noise figures
├── config.py               # experiment settings
├── codebooks/              # precomputed data-free codebooks
├── tests/                  # numerical sanity checks
├── results/kv/             # results reported in the paper
└── figures/                # paper figures
```

## Citation

```bibtex
@inproceedings{zheng2026interface,
  title     = {Interface-Aware {KV} Cache Quantization for Dense On-Chip {NVM} in Long-Context {LLM} Decoding},
  author    = {Zheng, Jiahao and Qin, Yifan and Hu, Xiaobo Sharon and Shi, Yiyu},
  booktitle = {Proceedings of the IEEE/ACM International Conference on Computer-Aided Design (ICCAD)},
  year      = {2026},
  doi       = {10.1145/3831252.3845860}
}
```

## Acknowledgments

The W8A8 backbone uses [QuaRot](https://github.com/spcl/QuaRot). Our format builds on the rotation-and-codebook design of [TurboQuant](https://arxiv.org/abs/2504.19874), and the baselines follow the official [KIVI](https://github.com/jy-yuan/KIVI) and [KVQuant](https://github.com/SqueezeAILab/KVQuant) implementations.

## License

This repository is released under the MIT license. See [LICENSE](LICENSE) for details.
