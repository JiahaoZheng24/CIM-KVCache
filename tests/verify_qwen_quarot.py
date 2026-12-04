"""
Fast smoke test for the QuaRot -> Qwen2 port (apply_quarot._adapt_qwen_for_quarot
+ R2 v_proj-bias fix + R4 get_hadK non-pow2 down_proj). Loads Qwen2.5-14B, applies
the QuaRot W8A8 backbone, and checks WikiText PPL is sane. A broken rotation blows
PPL to ~1e3-1e6 (cf. the tied-embeddings bug); a healthy backbone stays within a
small multiple of fp16.

Run this (cheap: capped token budget) BEFORE burning a multi-hour full 14B run.

  KV_MODEL=Qwen/Qwen2.5-14B-Instruct python -m tests.verify_qwen_quarot
"""
import os
from analog_llama import load_fp16_model, release_fp16_model
from backbone_methods import prepare_method
from evaluate import evaluate_wikitext_ppl

mid = os.environ.get("KV_MODEL", "Qwen/Qwen2.5-14B-Instruct")
MAXTOK = int(os.environ.get("SMOKE_MAX_TOKENS", "20000"))  # cap for speed; None=full
print(f"=== Qwen QuaRot smoke: {mid} (max_tokens={MAXTOK}) ===", flush=True)

# 1) fp16 reference PPL
model, tok = load_fp16_model(mid)
ppl_fp16 = evaluate_wikitext_ppl(model, tok, max_tokens=MAXTOK)
print(f"[smoke] fp16 WikiText PPL       = {ppl_fp16:.3f}", flush=True)
release_fp16_model()

# 2) QuaRot W8A8 backbone PPL — exercises the whole Qwen port:
#    _adapt_qwen_for_quarot (RMSNorm swap + LLAMA_MODEL reg) + R2 v_proj-bias
#    rotation + R4 online Hadamard on the non-pow2 down_proj (13824 -> K=108).
model, tok = load_fp16_model(mid)
cleanup, info = prepare_method("quarot", model, tok, None)
ppl_q = evaluate_wikitext_ppl(model, tok, max_tokens=MAXTOK)
print(f"[smoke] QuaRot W8A8 WikiText PPL = {ppl_q:.3f}  backbone={info}", flush=True)

ratio = (ppl_q / ppl_fp16) if ppl_fp16 else float("inf")
print(f"[smoke] ratio QuaRot/fp16       = {ratio:.3f}", flush=True)
# Qwen2.5-14B fp16 WikiText PPL is ~5-7; W8A8 QuaRot should stay < ~2x and < 30.
if ppl_q < 3 * ppl_fp16 and ppl_q < 30:
    print("[smoke] PASS -> Qwen QuaRot port healthy; OK to run the full 14B experiments", flush=True)
else:
    print("[smoke] FAIL -> PPL blown up; rotation likely broken. DO NOT run full 14B.", flush=True)
