# Results

Raw outputs of `run_kv_noise.py` for the experiments reported in the paper. File names follow

```
<model>_quarot_<method><bits>bit[_l2_<codebook>]<tags>_noise.json
```

- `<model>`: `meta-llama__Llama-3.2-3B-Instruct`, `meta-llama__Llama-3.1-8B-Instruct` or `Qwen__Qwen2.5-14B-Instruct`
- `<method>`: `turboquant` (our format), `kivi_faithful` or `kvquant_faithful`
- `<codebook>` (our format only): `half` (ours), `theo` (fully data-free) or `cali` (fully calibrated)
- `<tags>`: `_q_dac6_acc0.02` for rotation-crossbar noise, `_noiseeval` for the noise-sweep evaluation, followed by the `--out-suffix` of the run

Each file contains the run settings (`experiment`), the FP16 and backbone references when they were evaluated (`fp16_baseline`, `backbone_only_2.0pct`), and one entry per noise level under `kv_noise` (for example `0.000pct`, `2.000pct`) with the mean, standard deviation and per-run values of each metric.

## Which files produce which result

| Result in the paper | Files |
|---|---|
| Four-bit accuracy without device noise (main table) | `*_cmp_noise.json`; for Qwen2.5-14B, ours is `*_half_cmp_debias_noise.json` (bias removed) |
| KIVI at matched storage (3 bits) | `*_kivi_faithful3bit_isocap_noise.json` |
| KIVI / KVQuant without fp16 residual tokens or outliers | `*_isohw_noise.json` |
| KV storage noise, ours | 3B: `*_half_noiseeval_cc_kvnoise*`; 8B: `*_half_noiseeval_kvnoise*`; 14B: `*_half_noiseeval_debias_kvnoise*` (the `32k` files hold the 32K context) |
| KV storage noise, KIVI | `*_kivi_faithful4bit_noiseeval_kvnoise*` |
| Rotation-crossbar noise | 3B: `*_q_dac6_acc0.02_cc_qxbar_noise.json`; 8B: `*_q_dac6_acc0.02_qxbar_noise.json`; 14B: `*_q_dac6_acc0.02_debias_qxbar_noise.json` |

The noise-free points of the noise figures come from the main-table files. `Qwen__Qwen2.5-14B-Instruct_quarot_turboquant4bit_l2_half_cmp_noise.json` is the same 14B run without bias removal, kept for comparison. `plot_paper_figures.py` reads these files to redraw the two noise figures.
