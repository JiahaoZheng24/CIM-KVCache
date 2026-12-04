"""
CIM cost / memory-wall characterization for the TurboQuant-half KV cache.

This is the BASELINE-FREE half of the cost story: it quantifies the memory wall
we attack (decode is bound by reading the whole KV cache from HBM every step) and
how much the 4-bit half codebook relieves it. No device/NeuroSim constants and no
contested hardware baseline are needed here — only the model config and public
GPU HBM bandwidths. The NeuroSim-based CIM energy/area model (RRAM Q crossbar +
RRAM KV cells) layers on top of this later.

Decode memory-wall model (the standard one):
  - At generation step i (0-indexed) with prompt length P, the attention reads the
    ENTIRE KV cache so far = (P + i) tokens. So generating N tokens reads
    Σ_{i=0..N-1} (P + i) = N·P + N·(N-1)/2  token-reads of KV.
  - Each token of KV = 2 (K,V) × n_kv_heads × head_dim × n_layers elements.
  - Decode is memory-bound, so wall-clock floor ≈ KV_bytes_read / HBM_bandwidth.
    (Weights are read too, but they are FIXED per step and shared across the batch;
    the KV term is what grows with context and dominates long-context decode.)

TurboQuant-half storage per element:
  - payload  : `bits` per coordinate (4-bit main line).
  - metadata : L2 normalize stores ONE fp16 norm scalar per (token, head, K/V)
    head-vector. Codebook (16 entries) is stored once globally → negligible.
"""

# --- Model configs (decoder-only, GQA) --------------------------------------
MODELS = {
    "Llama-3.2-3B": dict(n_layers=28, n_kv_heads=8, head_dim=128,
                         n_q_heads=24, hidden=3072),
    "Llama-3.1-8B": dict(n_layers=32, n_kv_heads=8, head_dim=128,
                         n_q_heads=32, hidden=4096),
    "Qwen2.5-14B": dict(n_layers=48, n_kv_heads=8, head_dim=128,
                        n_q_heads=40, hidden=5120),
    "Llama-3.2-1B": dict(n_layers=16, n_kv_heads=8, head_dim=64,
                         n_q_heads=32, hidden=2048),
}

# Public HBM/GDDR bandwidths (GB/s). A6000/A10 are the GPUs we actually run on.
GPU_BW_GBPS = {
    "A6000": 768.0,   # RTX A6000, GDDR6 384-bit
    "A10": 600.0,     # A10, GDDR6 384-bit
    "A100-80G": 2039.0,
    "H100-SXM": 3350.0,
}


def kv_bytes_per_token(cfg, bits, store_norm=True, norm_bytes=2):
    """Bytes of KV cache for ONE token (all layers, K and V)."""
    n_elem = 2 * cfg["n_kv_heads"] * cfg["head_dim"] * cfg["n_layers"]
    payload = n_elem * bits / 8.0
    # one norm scalar per head-vector: 2 (K,V) × n_kv_heads × n_layers
    meta = (2 * cfg["n_kv_heads"] * cfg["n_layers"] * norm_bytes) if store_norm else 0
    return payload + meta


def decode_kv_token_reads(prompt_len, gen_len):
    """Total token-reads of KV while generating gen_len tokens (the Σ above)."""
    P, N = prompt_len, gen_len
    return N * P + N * (N - 1) // 2


# --- Energy model -----------------------------------------------------------
# CIM is RRAM, node = 22nm (advisor: "default is fine" -> NeuroSim default node).
# The constants below are LITERATURE-TYPICAL 22nm RRAM-CIM values (cited), laid
# out the way NeuroSim accounts for them. They are NOT the output of an actual
# NeuroSim run -- for paper-final absolutes, run NeuroSim with the chip's sub-
# array config and replace these. The absolute energy hinges on E_ADC (the well-
# known CIM bottleneck); the STRUCTURE/breakdown + the CIM-vs-GPU mechanism are
# the robust takeaways, so prefer quoting ratios/trends over raw pJ.
#
# Sources: areas + RRAM read are NeuroSim-DERIVED (DNN_NeuroSim_V1.4 Param.cpp,
# default technode=22nm, featuresize F=40nm); ADC area + energy are now a real
# NeuroSim SAR-ADC RUN (run_neurosim_adc.sh, 2026-06-24: 105.467 µm², 0.0366 pJ/
# conv). Only the DAC area/energy remain literature placeholders (negligible).
#   E_DRAM_PER_BIT : off-chip DRAM ~20 pJ/bit (Horowitz ISSCC'14); HBM2 ~3.9-7.
#                    7 pJ/bit = conservative (favours the GPU).
#   E_CELL_READ    : 1T1R RRAM cell read = V²/R·t = 0.55²/100kΩ·10ns ≈ 0.03 pJ
#                    (NeuroSim 22nm: Ron=100kΩ, V_read=0.55V, t_read=10ns).
#   E_ADC          : 4-bit SAR ADC, 8 columns/ADC @22nm. NeuroSim RUN (2026-06-24,
#                    run_neurosim_adc.sh): 0.0366 pJ/conv — far below the earlier
#                    0.5-2 pJ guess (4-bit + small col-share), so the CIM energy
#                    advantage is LARGER than the placeholder implied.
#   E_DAC, E_LUT, E_MAC : input driver / 16-entry LUT / INT MAC, sub-pJ.
GPU_PARAMS = dict(E_DRAM_PER_BIT=7e-12)          # J/bit, off-chip KV read
CIM_PARAMS = dict(
    E_ADC=0.0366e-12,     # J/conv, 4-bit SAR @22nm — NeuroSim run (was 1.0 placeholder)
    E_DAC=0.1e-12,        # J per DAC input drive
    E_CELL_READ=0.03e-12, # J per 1T1R RRAM read (NeuroSim 22nm: V²/R·t)
    E_LUT=0.02e-12,       # J per 16-entry codebook LUT lookup (dequant)
    E_MAC=0.2e-12,        # J per digital MAC (L2-norm peripheral at encode)
    E_MVM_OVERHEAD=0.0,   # J per crossbar activation (wordline/peripheral), opt.
)


# --- Area model -------------------------------------------------------------
# The one thing the analytical energy model can't give — needs circuit layout
# numbers from NeuroSim (22nm RRAM). Per-unit areas below are PLACEHOLDERS to be
# replaced with NeuroSim outputs. Structure (cell counts, # ADCs) is fixed by our
# architecture. Headline: KV cell storage dominates area at long context (just
# like energy); the static Q crossbar is negligible; ADC area is a read-
# throughput knob (n_kv_adc). GPU keeps KV off-chip (≈0 die area on the compute
# chip) — so CIM's on-chip KV area is the honest PRICE of eliminating the off-
# chip read (area traded for bandwidth/energy), state it as such.
AREA_PARAMS = dict(
    A_CELL_um2=0.0768,  # µm²/1T1R RRAM cell: NeuroSim 22nm 48F² (4×12), F=40nm
    A_ADC_um2=105.467,  # µm² per 4-bit SAR ADC @22nm — NeuroSim run (was 1500 placeholder)
    A_DAC_um2=50.0,     # µm² per DAC — NeuroSim RUN needed (placeholder)
)
ARRAY = dict(
    cells_per_coord=1,        # 4-bit in one 16-level MLC cell (2 for 2×2-bit)
    diff_cells_per_weight=2,  # Q is signed ±1/√d → differential pair
    n_kv_adc=1024,            # ADCs provisioned for KV read (read-throughput knob;
                              # time-multiplexed across the storage columns)
)


def cim_area(cfg, ctx_capacity=8192, ap=AREA_PARAMS, arr=ARRAY,
             norm_bits=16, sram_bit_um2=0.448):
    """CIM die area broken down, for holding `ctx_capacity` tokens of KV on-chip.
      - q_tile  : the one shared static Q crossbar (d×d differential) + its d ADC
                  + d DAC. Fixed, tiny.
      - kv_cells: RRAM cells to store the 4-bit KV for ctx_capacity tokens. Grows
                  with capacity → dominates.
      - kv_adc  : ADCs provisioned to read KV (throughput knob, not auto-exploded).
      - norm_sram: digital SRAM holding the per-vector fp16 norms (2026-08-12 fix:
                  previously UNACCOUNTED. The norms are only 3.1% of stored bits,
                  but at 6T-SRAM density (0.448 µm²/bit, NeuroSim 22nm 280F²) that
                  is ~0.7x the RRAM payload area — must be on the ledger. Same
                  arithmetic applies (x8) to KIVI's 25% per-group metadata.)
    Returns dict of µm²."""
    d = cfg["head_dim"]
    q_cells = arr["diff_cells_per_weight"] * d * d
    q_area = q_cells * ap["A_CELL_um2"] + d * ap["A_ADC_um2"] + d * ap["A_DAC_um2"]
    coords_per_tok = 2 * cfg["n_kv_heads"] * d * cfg["n_layers"]
    kv_cells = ctx_capacity * coords_per_tok * arr["cells_per_coord"]
    kv_cell_area = kv_cells * ap["A_CELL_um2"]
    kv_adc_area = arr["n_kv_adc"] * ap["A_ADC_um2"]
    # one norm scalar per head-vector: 2 (K,V) x n_kv_heads x n_layers per token
    norm_sram_bits = ctx_capacity * 2 * cfg["n_kv_heads"] * cfg["n_layers"] * norm_bits
    norm_sram_area = norm_sram_bits * sram_bit_um2
    return {"q_tile": q_area, "kv_cells": kv_cell_area, "kv_adc": kv_adc_area,
            "norm_sram": norm_sram_area,
            "total": q_area + kv_cell_area + kv_adc_area + norm_sram_area}


# --- "Why RRAM and not SRAM?" — the CIM-specific justification ---------------
# The memory-wall energy win (removing off-chip KV reads) is shared by ANY on-chip
# KV store, SRAM included — it is NOT unique to CIM/RRAM. RRAM's specific value is
# DENSITY: a 4-bit MLC RRAM cell holds a whole coordinate in ~one transistor-
# limited cell, whereas 4-bit in 6T SRAM = 4 cells. So RRAM stores long-context KV
# on-chip in an area SRAM cannot afford. NOTE (honest): RRAM read costs an ADC, so
# per-read RRAM energy is NOT lower than SRAM — the RRAM argument is area/density,
# not read energy. (Literature 22nm; verify before final.)
SRAM_PARAMS = dict(
    A_BIT_um2=0.448,    # 6T SRAM/bit: NeuroSim 22nm 280F² (10×28), F=40nm
    E_BIT_J=0.1e-12,    # on-chip SRAM access ~0.1 pJ/bit              <-- verify
)


def rram_vs_sram(cfg, ctx_capacity=8192, ap=AREA_PARAMS, arr=ARRAY, sp=SRAM_PARAMS):
    """Area (and read-energy) to hold ctx_capacity tokens of 4-bit KV on-chip:
    RRAM MLC vs 6T SRAM. RRAM wins decisively on AREA (~23x density). Read energy
    is a wash and assumption-sensitive (with the measured 0.0366 pJ ADC, RRAM's
    cell+ADC+LUT actually edges out 6T SRAM at 0.1 pJ/bit — but that flips if the
    SRAM E/bit is lower), so DENSITY remains the robust CIM-specific reason."""
    coords = ctx_capacity * 2 * cfg["n_kv_heads"] * cfg["head_dim"] * cfg["n_layers"]
    bits = coords * 4
    rram_area = coords * arr["cells_per_coord"] * ap["A_CELL_um2"]      # µm²
    sram_area = bits * sp["A_BIT_um2"]                                  # µm²
    # per-coordinate read energy (storage only; RRAM also needs the ADC)
    rram_e = coords * (CIM_PARAMS["E_CELL_READ"] + CIM_PARAMS["E_ADC"] + CIM_PARAMS["E_LUT"])
    sram_e = bits * sp["E_BIT_J"]
    return dict(coords=coords, rram_area=rram_area, sram_area=sram_area,
                area_ratio=sram_area / rram_area, rram_e=rram_e, sram_e=sram_e)


def report_rram_vs_sram(model="Llama-3.2-3B", ctx_caps=(8192, 32768)):
    cfg = MODELS[model]
    print(f"=== Why RRAM not SRAM ({model}) -- on-chip 4-bit KV ===")
    print(f"{'KV cap':>8} | {'RRAM(mm2)':>10} {'SRAM(mm2)':>10} {'denser':>8} | "
          f"{'RRAM rd(mJ)':>11} {'SRAM rd(mJ)':>11}")
    for cap in ctx_caps:
        r = rram_vs_sram(cfg, cap)
        print(f"{cap:>8} | {r['rram_area']/1e6:>10.2f} {r['sram_area']/1e6:>10.1f} "
              f"{r['area_ratio']:>7.0f}x | {r['rram_e']*1e3:>11.3f} {r['sram_e']*1e3:>11.3f}")
    print("  -> RRAM ~Nx DENSER (the CIM-specific reason long-context KV fits on-chip);")
    print("     read energy a wash (RRAM cell+ADC vs SRAM/bit, assumption-sensitive)")
    print("     -- density is the robust argument; SRAM area is prohibitive.\n")


# --- Baseline KV-quant methods: CIM mapping cost ----------------------------
# Quantifies WHY KIVI/KVQuant are expensive-or-impossible to realize in-array vs
# TurboQuant. Two axes, both honest and traceable to measured quantities:
#  (1) STORAGE/READ overhead: extra metadata cells per coordinate, from the
#      measured storage ledger (baselines_kv.metadata_overhead). Scales KV cell
#      area and per-coordinate read energy by (1 + overhead).
#  (2) ANALOG-MVM compatibility (the real CIM win): can the attention score q·k
#      be an IN-ARRAY analog MVM (drive q on the wordlines, bitline current =
#      Σ_d q_d·k_d, ONE ADC per key-dot)? That requires a COMMON scale across the
#      reduced head_dim axis so the per-vector scale folds OUT of the dot product.
#        - TurboQuant: symmetric codebook + ONE per-vector L2 norm → q·k =
#          (norm_q·norm_k/d)·(q_rot·codes); scale folds out → analog MVM OK →
#          1 ADC conversion per key-dot.
#        - KIVI / KVQuant: K is quantized PER-CHANNEL (a different affine scale
#          +zero per channel, and for KIVI per 32-token group) — the scale sits
#          INSIDE the Σ_d, cannot fold out → NO clean analog MVM → the score
#          degenerates to per-coordinate digital readout: d (=head_dim=128) ADC
#          conversions per key-dot instead of 1. That is the CIM cost of their
#          accuracy, and it is what a GPU hides but a crossbar cannot.
# overhead_pct values mirror baselines_kv.metadata_overhead (half 3.1 / kivi 25 /
# kvquant 7.1) for the 4-bit main line.
METHOD_KV = {
    "turboquant_half": dict(
        overhead_pct=3.1, dequant_E="E_LUT",  analog_mvm=True,
        reason="symmetric codebook + 1 per-vector norm -> per-vector scale folds out of q.k"),
    "kivi": dict(
        overhead_pct=25.0, dequant_E="E_MAC", analog_mvm=False,
        reason="per-channel + per-32-token-group asymmetric scale/zp INSIDE the sum_d -> no fold"),
    "kvquant": dict(
        overhead_pct=7.1, dequant_E="E_MAC", analog_mvm=False,
        reason="per-channel scale + 1% fp16 sparse outliers (gather) -> irregular, no clean MVM"),
}


def method_cim_kv(cfg, method, ctx_len, ap=AREA_PARAMS, cp=CIM_PARAMS, arr=ARRAY):
    """Per-method on-chip KV area + per-step read energy + analog-MVM ADC count.
    Storage/read scale by (1+overhead); the dequant peripheral differs (TurboQuant
    a shared 16-entry LUT vs KIVI/KVQuant an affine MAC); and the score path is an
    analog MVM (1 ADC/key-dot) only for TurboQuant, else per-coordinate readout
    (head_dim ADC/key-dot). Returns a dict of µm², J, and ADC counts."""
    m = METHOD_KV[method]
    d = cfg["head_dim"]
    ov = 1.0 + m["overhead_pct"] / 100.0
    coords_per_tok = 2 * cfg["n_kv_heads"] * d * cfg["n_layers"]
    n_coords = ctx_len * coords_per_tok
    # storage: 4-bit payload + metadata, at RRAM cell density
    kv_cells = n_coords * ov * arr["cells_per_coord"]
    kv_area = kv_cells * ap["A_CELL_um2"]
    # per-coordinate read (cell sense + ADC) + dequant peripheral
    e_dequant = cp[m["dequant_E"]]
    e_read = n_coords * ov * (cp["E_CELL_READ"] + cp["E_ADC"] + e_dequant)
    # score path: ADC conversions per key-dot (the analog-MVM headline)
    adc_per_dot = 1 if m["analog_mvm"] else d
    return dict(kv_area=kv_area, e_read=e_read, adc_per_dot=adc_per_dot,
                analog_mvm=m["analog_mvm"], overhead_pct=m["overhead_pct"],
                reason=m["reason"])


def report_method_cim(model="Llama-3.2-3B", ctx_len=8192):
    """CIM mapping cost: TurboQuant vs KIVI vs KVQuant on the SAME model/context.
    Columns: KV cell area & per-step read energy (both ∝ 1+overhead), and the
    analog-MVM verdict (ADC conversions per attention-score dot product)."""
    cfg = MODELS[model]; d = cfg["head_dim"]
    tq = method_cim_kv(cfg, "turboquant_half", ctx_len)
    print(f"=== CIM mapping cost: methods on {model}, ctx={ctx_len} ===")
    print(f"{'method':<16}{'ovhd%':>6}{'KVarea(mm2)':>13}{'KVread(mJ)':>12}"
          f"{'analogMVM':>11}{'ADC/dot':>9}{'vsTQ area':>10}{'vsTQ rd':>9}")
    for name, key in [("TurboQuant*","turboquant_half"),("KIVI","kivi"),("KVQuant","kvquant")]:
        r = method_cim_kv(cfg, key, ctx_len)
        print(f"{name:<16}{r['overhead_pct']:>6.1f}{r['kv_area']/1e6:>13.2f}"
              f"{r['e_read']*1e3:>12.3f}{('yes' if r['analog_mvm'] else 'NO'):>11}"
              f"{r['adc_per_dot']:>9}{r['kv_area']/tq['kv_area']:>9.2f}x"
              f"{r['e_read']/tq['e_read']:>8.2f}x")
    print(f"\n  analog-MVM score path [CONDITIONAL: only if q.k is done IN-ARRAY = in-memory")
    print(f"    attention, which is OTHERS' work, not built/eval'd here -- compatibility claim]:")
    print(f"    TurboQuant = 1 ADC/key-dot (per-vector norm folds out of the sum);")
    print(f"    KIVI/KVQuant = {d} ADC/key-dot (per-channel scale can't fold -> per-coord readout).")
    for name, key in [("KIVI","kivi"),("KVQuant","kvquant")]:
        print(f"  {name} NOT compatible w/ in-array q.k MVM: {METHOD_KV[key]['reason']}")
    print("  -> COMPATIBILITY argument (algebraic: per-vector scale folds, per-channel doesn't);")
    print("     load-bearing proof is the algebra, NOT this cost model. In near-storage (digital")
    print("     attention) KIVI/KVQuant map fine -> cite in-memory-attention HW to ground the claim.")
    print("     (storage overhead = measured ledger; energy absolutes use placeholder peripherals.)\n")


# --- Per-component read-energy breakdown (2026-08-13, Prof. Shi's ask) -------
# The (1+overhead) scaling above charges metadata at NVM-array cost, which
# contradicts the noise argument (metadata must live in noise-free SRAM). This
# breakdown puts every access where the paper says it lives:
#   payload  : NVM array, per coordinate = E_CELL_READ + E_ADC
#   digital  : per-coordinate dequant (ours: 16-entry LUT; KIVI/KVQuant: INT MAC)
#   metadata : digital SRAM at SRAM_PARAMS["E_BIT_J"] per bit
#     ours    : one fp16 norm read + one norm multiply per d-coordinate vector
#     KIVI    : fp16 scale + fp16 zero-point per group of 32 coordinates
#     KVQuant : fp16 per-channel scale per vector read, plus 1% sparse outliers
#               charged as (16b value + 16b index) SRAM reads + one merge MAC —
#               plain SRAM reads, NO penalty for gather irregularity (an
#               assumption in KVQuant's favor).
def kv_read_breakdown(d=128, cp=CIM_PARAMS, sp=SRAM_PARAMS):
    """Per-coordinate read energy (J) split into NVM / digital / metadata-SRAM."""
    e_sram = sp["E_BIT_J"]
    nvm = cp["E_CELL_READ"] + cp["E_ADC"]
    out = {}
    out["ours"] = dict(nvm=nvm, digital=cp["E_LUT"],
                       meta=(16 * e_sram + cp["E_MAC"]) / d)
    out["kivi"] = dict(nvm=nvm, digital=cp["E_MAC"],
                       meta=(2 * 16 * e_sram) / 32)
    out["kvquant"] = dict(nvm=nvm, digital=cp["E_MAC"],
                          meta=16 * e_sram / d + 0.01 * (32 * e_sram + cp["E_MAC"]))
    for m in out.values():
        m["total"] = m["nvm"] + m["digital"] + m["meta"]
    return out


def report_kv_read_breakdown(d=128):
    b = kv_read_breakdown(d)
    ours = b["ours"]["total"]
    print(f"=== Per-coordinate KV read energy breakdown (d={d}, 22nm) ===")
    print(f"{'method':<10}{'NVM(pJ)':>9}{'digital':>9}{'metaSRAM':>10}{'total':>8}{'ratio':>8}")
    for name in ("ours", "kivi", "kvquant"):
        m = b[name]
        print(f"{name:<10}{m['nvm']*1e12:>9.4f}{m['digital']*1e12:>9.4f}"
              f"{m['meta']*1e12:>10.4f}{m['total']*1e12:>8.4f}{m['total']/ours:>7.2f}x")
    print("  constants: cell 0.03 + ADC 0.0366 (NeuroSim run) pJ; LUT 0.02, MAC 0.2,")
    print("  SRAM 0.1 pJ/bit (literature-typical 22nm). Metadata in SRAM as the noise")
    print("  argument requires; KVQuant gather charged as plain SRAM reads (favours it).\n")


def report_area(model="Llama-3.2-3B", ctx_caps=(8192, 32768)):
    """CIM die-area breakdown vs on-chip KV capacity. Areas use NeuroSim
    PLACEHOLDER per-unit constants — quote the breakdown/scaling, not absolutes."""
    cfg = MODELS[model]
    print(f"=== CIM die area ({model}) -- on-chip KV capacity ===")
    print("  cell+ADC area NeuroSim-derived (22nm 1T1R 48F², 4-bit SAR); only DAC placeholder\n")
    print(f"{'KV cap':>8} | {'Q tile(mm2)':>11} {'KV cells(mm2)':>13} "
          f"{'KV ADC(mm2)':>11} {'total(mm2)':>10}")
    for cap in ctx_caps:
        a = cim_area(cfg, cap)
        print(f"{cap:>8} | {a['q_tile']/1e6:>11.4f} {a['kv_cells']/1e6:>13.3f} "
              f"{a['kv_adc']/1e6:>11.3f} {a['total']/1e6:>10.3f}")
    print("  (GPU keeps KV off-chip ~0 die area on compute chip; CIM's on-chip KV")
    print("   area is the price of removing the off-chip read -- area for bandwidth.)\n")


def gpu_kv_read_energy_per_step(cfg, ctx_len=8192, p=GPU_PARAMS):
    """GPU energy to read the full fp16 KV cache once (one decode step). This is
    pJ/bit × bits, so it's bandwidth-independent (same for A6000/A10); bandwidth
    only sets the latency floor in report()."""
    bits = ctx_len * kv_bytes_per_token(cfg, 16, store_norm=False) * 8
    return bits * p["E_DRAM_PER_BIT"]


def cim_energy_per_step(cfg, ctx_len, bits=4, cp=CIM_PARAMS):
    """CIM energy for one decode step, BROKEN DOWN. Components:
      - kv_read   : read every stored coordinate from RRAM (cell sense + ADC =
                    the codebook quantizer + 16-entry dequant LUT). Grows with
                    ctx_len → dominates at long context (the memory-wall term).
      - rotation  : q forward-read + output transpose-read + encode new k,v on the
                    static Q crossbar. CONSTANT in ctx_len (O(1)/token). Each d×d
                    MVM = d DAC inputs + d ADC outputs.
      - codebook  : L2-norm peripheral at encode (per new head-vector: d MACs for
                    sum-of-squares + sqrt/divide). O(1)/token. The per-vector norm
                    MULTIPLY at read folds out of the dot product (K) or into the
                    A·V MACs that GPU also pays (V), so it is not charged here.
    Returns dict of J per component."""
    d = cfg["head_dim"]
    # KV read: all coordinates, K and V, all heads/layers. Each read = cell sense
    # + ADC (codebook quantizer) + LUT (dequant level lookup).
    n_coords = ctx_len * 2 * cfg["n_kv_heads"] * d * cfg["n_layers"]
    e_kv_read = n_coords * (cp["E_CELL_READ"] + cp["E_ADC"] + cp["E_LUT"])
    # Rotation MVMs per generated token (O(1) in ctx): q + output (n_q_heads each)
    # + encode new k,v (n_kv_heads each). Each MVM: d DAC + d ADC.
    n_mvm = (2 * cfg["n_q_heads"] + 2 * cfg["n_kv_heads"]) * cfg["n_layers"]
    e_rot = n_mvm * (d * cp["E_DAC"] + d * cp["E_ADC"] + cp["E_MVM_OVERHEAD"])
    # Codebook / L2-norm peripheral: encode 2 (K,V) × n_kv_heads × n_layers new
    # head-vectors per token, each costs ~d MACs (sum of squares). O(1) in ctx.
    n_norm_vecs = 2 * cfg["n_kv_heads"] * cfg["n_layers"]
    e_codebook = n_norm_vecs * d * cp["E_MAC"]
    return {"kv_read": e_kv_read, "rotation": e_rot, "codebook": e_codebook,
            "total": e_kv_read + e_rot + e_codebook}


def report(model="Llama-3.2-3B", prompt_len=8192, gen_len=512, gpu="A6000"):
    cfg = MODELS[model]
    bw = GPU_BW_GBPS[gpu] * 1e9  # bytes/s

    fp16_bpt = kv_bytes_per_token(cfg, 16, store_norm=False)
    # 4-bit half: K and V both L2-normalized → both carry a norm scalar
    half_bpt = kv_bytes_per_token(cfg, 4, store_norm=True)
    payload_only = kv_bytes_per_token(cfg, 4, store_norm=False)

    print(f"=== CIM KV memory-wall characterization: {model} ===")
    print(f"config: {cfg['n_layers']}L, {cfg['n_kv_heads']} KV heads, "
          f"head_dim={cfg['head_dim']}\n")

    print("Per-token KV footprint:")
    print(f"  fp16            : {fp16_bpt/1024:8.2f} KB/token")
    print(f"  4-bit half      : {half_bpt/1024:8.2f} KB/token "
          f"(payload {payload_only/1024:.2f} + norm meta {(half_bpt-payload_only)/1024:.2f})")
    print(f"  compression     : {fp16_bpt/half_bpt:8.2f}x "
          f"(metadata overhead {(half_bpt-payload_only)/payload_only*100:.1f}% of payload)\n")

    # Full-context footprint at prompt_len
    print(f"KV cache size at context={prompt_len} tokens (batch=1):")
    print(f"  fp16            : {fp16_bpt*prompt_len/1e6:8.1f} MB")
    print(f"  4-bit half      : {half_bpt*prompt_len/1e6:8.1f} MB\n")

    # Decode memory traffic + memory-bound latency floor
    reads = decode_kv_token_reads(prompt_len, gen_len)
    fp16_traffic = reads * fp16_bpt
    half_traffic = reads * half_bpt
    print(f"Decode: generate {gen_len} tokens from prompt={prompt_len} (batch=1)")
    print(f"  KV token-reads  : {reads:,}")
    print(f"  fp16 traffic    : {fp16_traffic/1e9:8.2f} GB  "
          f"-> {fp16_traffic/bw*1e3:8.1f} ms KV-read floor @ {gpu}")
    print(f"  4-bit half      : {half_traffic/1e9:8.2f} GB  "
          f"-> {half_traffic/bw*1e3:8.1f} ms KV-read floor @ {gpu}")
    print(f"  memory-wall relief: {fp16_traffic/half_traffic:.2f}x less KV traffic\n")


def report_energy(model="Llama-3.2-3B", ctx_len=8192):
    """CIM own-energy breakdown vs GPU KV-read energy, per decode step.
    NOTE: absolutes hinge on placeholder constants (esp. E_ADC) — replace with
    NeuroSim. The breakdown (KV-read vs rotation; which dominates) is robust."""
    cfg = MODELS[model]
    cim = cim_energy_per_step(cfg, ctx_len)
    print(f"=== CIM own-energy breakdown per decode step "
          f"({model}, ctx={ctx_len}) ===")
    print("  cell/ADC NeuroSim-derived (22nm); only DAC placeholder (negligible)\n")
    print(f"  CIM KV read (cell+ADC+LUT)    : {cim['kv_read']*1e3:8.3f} mJ  "
          f"({cim['kv_read']/cim['total']*100:5.2f}%)")
    print(f"  CIM rotation (Q crossbar)     : {cim['rotation']*1e3:8.3f} mJ  "
          f"({cim['rotation']/cim['total']*100:5.2f}%)  [O(1) in ctx]")
    print(f"  CIM codebook/L2-norm periph   : {cim['codebook']*1e3:8.3f} mJ  "
          f"({cim['codebook']/cim['total']*100:5.2f}%)  [O(1) in ctx]")
    print(f"  CIM total                     : {cim['total']*1e3:8.3f} mJ\n")
    e_gpu = gpu_kv_read_energy_per_step(cfg, ctx_len)
    print(f"  GPU KV read (fp16 off-chip)   : {e_gpu*1e3:8.3f} mJ")
    print(f"  CIM-vs-GPU on KV read         : {e_gpu/cim['kv_read']:8.2f}x less "
          f"(4x fewer bits x cheaper local read+ADC vs off-chip DRAM)\n")


def report_adc_sensitivity(model="Llama-3.2-3B", ctx_len=8192,
                           e_adc_pj=(0.0366, 0.2, 0.5, 1.0, 2.0, 5.0)):
    """E_ADC was the one uncertain constant; the NeuroSim run pins it at 0.0366 pJ
    (first row, marked *). We still sweep the old plausible range to show the
    CIM-vs-GPU KV-read ratio stays favourable everywhere — the measured point lands
    BELOW the optimistic end, so the real advantage exceeds the whole sweep.
    (GPU side here = the analytic off-chip KV-read DRAM term, the apples-to-apples
    quantity; NOT the measured whole-step energy.)"""
    cfg = MODELS[model]
    e_gpu_kv = gpu_kv_read_energy_per_step(cfg, ctx_len)     # off-chip DRAM read
    e_real = CIM_PARAMS["E_ADC"] * 1e12                      # NeuroSim measured (pJ)
    print(f"=== ADC-energy sensitivity ({model}, ctx={ctx_len}) ===")
    print(f"  GPU off-chip KV read = {e_gpu_kv*1e3:.1f} mJ (analytic, fixed)")
    print(f"{'E_ADC(pJ)':>10} {'CIM KVrd(mJ)':>13} {'CIM/GPU':>9}")
    base = dict(CIM_PARAMS)
    for e in e_adc_pj:
        cp = dict(base); cp["E_ADC"] = e * 1e-12
        cim = cim_energy_per_step(cfg, ctx_len, cp=cp)
        ratio = e_gpu_kv / cim["kv_read"]
        star = " *NeuroSim" if abs(e - e_real) < 1e-6 else ""
        print(f"{e:>10.4f} {cim['kv_read']*1e3:>13.3f} {ratio:>8.0f}x{star}")
    print("  -> NeuroSim-measured 0.0366 pJ gives ~1293x; even the pessimistic 5 pJ")
    print("     end keeps CIM ~22x below GPU off-chip KV read -- robust to E_ADC.\n")


def report_ctx_scan(model="Llama-3.2-3B", ctx_lengths=(4096, 8192, 16384, 32768)):
    """The main ICCAD figure data: how the per-decode-step KV footprint, GPU
    KV-read energy, and CIM own-energy scale with context. The wall steepens
    linearly with ctx; CIM's advantage tracks it. Energy uses placeholder
    constants (replace w/ NeuroSim) — the RATIO/trend is the robust takeaway."""
    cfg = MODELS[model]
    print(f"=== Context scan ({model}) -- KV / step ===")
    print(f"{'ctx':>7} | {'KV fp16(MB)':>11} {'KV half(MB)':>11} | "
          f"{'GPU E(mJ)':>9} {'CIM E(mJ)':>9} {'E ratio':>8} | {'rot %':>6}")
    fp16_bpt = kv_bytes_per_token(cfg, 16, store_norm=False)
    half_bpt = kv_bytes_per_token(cfg, 4, store_norm=True)
    for T in ctx_lengths:
        e_gpu = gpu_kv_read_energy_per_step(cfg, T)
        cim = cim_energy_per_step(cfg, T)
        print(f"{T:>7} | {fp16_bpt*T/1e6:>11.1f} {half_bpt*T/1e6:>11.1f} | "
              f"{e_gpu*1e3:>9.2f} {cim['total']*1e3:>9.3f} "
              f"{e_gpu/cim['total']:>7.1f}x | {cim['rotation']/cim['total']*100:>5.2f}%")
    print("  (energy constants NeuroSim-derived incl. ADC; trend/ratio robust)\n")


if __name__ == "__main__":
    PAPER_MODELS = ("Llama-3.2-3B", "Llama-3.1-8B", "Qwen2.5-14B")
    # memory-wall + own-energy + area, per paper model
    for mdl in PAPER_MODELS:
        report(model=mdl, prompt_len=8192, gen_len=512, gpu="A100-80G")
        report_energy(model=mdl, ctx_len=8192)
        report_ctx_scan(model=mdl)
        report_area(model=mdl)
    # method CIM-mapping cost (TurboQuant vs KIVI vs KVQuant), per model + at 32k
    for mdl in PAPER_MODELS:
        report_method_cim(model=mdl, ctx_len=8192)
    report_method_cim(model="Qwen2.5-14B", ctx_len=32768)
    # RRAM-vs-SRAM density + ADC sensitivity (model-independent trend; show on 3B)
    report_rram_vs_sram(model="Llama-3.2-3B")
    report_adc_sensitivity(model="Llama-3.2-3B")
