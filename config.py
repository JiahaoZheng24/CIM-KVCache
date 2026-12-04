# -----------------------------------------------------------------------------
# Experiment configuration
#
# The defaults below are the settings used in the paper. Per-run overrides are
# read from environment variables (KV_MODEL, KV_NUM_RUNS, KV_RULER_SAMPLES, ...);
# see README.md.
# -----------------------------------------------------------------------------
import os

# ---- Backbone ----------------------------------------------------------------
# All KV experiments share the same W8A8 backbone with analog weight noise:
# QuaRot rotations + 8-bit weights/activations, plus 2% additive weight noise
# (relative to each weight's range) as the CIM device non-ideality.
KV_BACKBONE_METHOD = "quarot"
LINEAR_W_NOISE = 0.02

# Learned SpinQuant rotation; only needed if a SpinQuant backbone is selected.
SPINQUANT_R_PATH = os.environ.get("SPINQUANT_R_PATH", "spinquant_R/R.bin")

# ---- KV-cache quantization -----------------------------------------------------
# Methods for the noise-free scheme comparison in run_kv_sweep.py:
#   "cim_perchannel": per-channel K + per-channel V
#   "kivi"          : per-channel K + per-token V (simplified KIVI)
#   "kvquant"       : per-channel K + per-token V + dense-sparse fp16 outliers
#                     (simplified KVQuant)
#   "turboquant"    : randomized Hadamard rotation + per-vector normalization +
#                     Lloyd-Max codebook (our format; see kvcache_noise.py)
# The paper's experiments use run_kv_noise.py, which additionally provides the
# faithful baselines "kivi_faithful" and "kvquant_faithful" (baselines_kv.py).
KV_METHODS = ["cim_perchannel", "kivi", "kvquant", "turboquant"]
KV_QUANT_BITS = 8
KV_BITS_SWEEP = [8, 4, 3, 2]
KVQUANT_SPARSE_FRAC = 0.01       # KVQuant dense-and-sparse: fraction kept in fp16

# ---- KV-cache noise ------------------------------------------------------------
# Default noise levels sigma (fraction of each branch's full-scale range).
# Override per run with `--sigma`.
KV_NOISE_SWEEP = [0.0, 0.0005, 0.001, 0.002, 0.005, 0.01, 0.02,
                  0.025, 0.03, 0.035, 0.04, 0.045, 0.05]

# ---- Models ----------------------------------------------------------------------
# Default model list. Choose another model per run with the KV_MODEL environment
# variable. The paper uses three models, all with head_dim = 128:
#   meta-llama/Llama-3.2-3B-Instruct   GQA 24q / 8kv
#   meta-llama/Llama-3.1-8B-Instruct   GQA 32q / 8kv
#   Qwen/Qwen2.5-14B-Instruct          GQA 40q / 8kv, QKV bias (QuaRot port in apply_quarot.py)
MODELS = [
    "meta-llama/Llama-3.2-3B-Instruct",
]

# ---- Evaluation --------------------------------------------------------------------
ENABLE_LMEVAL = True             # lm-eval tasks in LMEVAL_TASKS
ENABLE_WIKITEXT_PPL = True       # WikiText-2 perplexity
ENABLE_NIAH = True               # single-needle retrieval across context lengths
ENABLE_RULER = True              # RULER-style multi-key / multi-value retrieval
ENABLE_LONGBENCH = True          # LongBench subset (QA F1, gov_report ROUGE-L)
ENABLE_GENERATION = True         # SAMSum summarization (ROUGE-L, BLEU)

# lm-eval task -> number of few-shot examples
LMEVAL_TASKS = {
    "arc_challenge": 10,
}
LMEVAL_CHAT_TEMPLATE = False

GEN_DATASET = "knkarthick/samsum"  # public mirror of SAMSum
GEN_NUM_SAMPLES = 50
GEN_MAX_NEW_TOKENS = 80

LONGBENCH_TASKS = ["narrativeqa", "qasper", "hotpotqa", "gov_report"]
LONGBENCH_NUM_SAMPLES = 50       # per task
LONGBENCH_MAX_LENGTH = 8192      # middle-truncate the context to this many tokens

NIAH_CONTEXT_LENGTHS = [4096, 8192, 16384, 32768]
NIAH_NUM_SAMPLES = 20

RULER_CONTEXT_LENGTHS = [4096, 8192, 16384, 32768]
# The paper uses 50 samples per length (KV_RULER_SAMPLES=50). The sampling seed
# is fixed, so the 50-sample set contains the 20-sample set.
RULER_NUM_SAMPLES = int(os.environ.get("KV_RULER_SAMPLES", 20))
RULER_TASKS = ["niah_multikey", "niah_multivalue"]

# ---- Repetition and seeds ------------------------------------------------------------
# Every noisy point is averaged over NUM_RUNS independent noise draws (mean, std).
NUM_RUNS = int(os.environ.get("KV_NUM_RUNS", 3))
CALIB_SAMPLES = 64

# The backbone weight-noise draw is fixed for all runs and methods, so it does not
# confound comparisons. The KV / rotation-crossbar noise seed of run r is
# KV_NOISE_SEED_BASE + r, shared across methods (paired comparison).
BACKBONE_NOISE_SEED = 0
KV_NOISE_SEED_BASE = 1000
