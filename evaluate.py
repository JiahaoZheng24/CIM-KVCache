"""
Evaluation utilities for CIM KV-cache experiments.

Three evaluation paths (LAMBADA per-quartile dropped — context isn't long
enough for length-stratified analysis to be meaningful; NIAH covers that):
  1. evaluate_lmeval        — lambada_openai + arc_easy aggregate accuracy.
  2. evaluate_wikitext_ppl  — wikitext-2 perplexity (fast, intrinsic LM).
  3. evaluate_niah          — Needle-in-a-Haystack acc at multiple context lengths.
"""

import math
import random
import re
import string
from collections import Counter
import torch
from datasets import load_dataset
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM


try:
    from config import LMEVAL_TASKS, LMEVAL_CHAT_TEMPLATE
except Exception:
    LMEVAL_TASKS = {"lambada_openai": 0, "arc_easy": 0}
    LMEVAL_CHAT_TEMPLATE = False


# ---------------------------------------------------------------------------
# 1. lm-eval (per-task few-shot)
# ---------------------------------------------------------------------------

def _extract_lmeval_score(r: dict):
    """Pull the headline accuracy/exact-match metric out of an lm-eval result
    row. Handles MMLU (acc,none), ARC (acc_norm,none) and GSM8K
    (exact_match,strict-match / flexible-extract). Uses explicit None checks
    so a legitimate 0.0 score isn't skipped."""
    preferred = [
        "acc,none", "acc_norm,none",
        "exact_match,strict-match", "exact_match,flexible-extract",
        "exact_match,none",
    ]
    for k in preferred:
        if r.get(k) is not None:
            return r[k]
    for k, v in r.items():
        if ("acc" in k or "exact_match" in k) and isinstance(v, (int, float)):
            return v
    return None


def evaluate_lmeval(model, tokenizer, tasks=None):
    """Run lm-eval tasks with per-task few-shot. `tasks` is a dict
    {task_name: num_fewshot} (a plain list is treated as all-0-shot).
    Returns {task: accuracy_pct}. Tasks are grouped by few-shot count so each
    distinct count is one simple_evaluate call."""
    if tasks is None:
        tasks = LMEVAL_TASKS
    if isinstance(tasks, (list, tuple)):
        tasks = {t: 0 for t in tasks}

    from collections import defaultdict
    by_fewshot = defaultdict(list)
    for task, fs in tasks.items():
        by_fewshot[fs].append(task)

    lm = HFLM(pretrained=model, tokenizer=tokenizer)

    # Apply chat template (with few-shot rendered as multi-turn) for instruct
    # models — required to reproduce reported GSM8K/MMLU numbers. Guard against
    # older lm-eval versions that don't accept these kwargs.
    import inspect
    extra = {}
    if LMEVAL_CHAT_TEMPLATE:
        sig = inspect.signature(evaluator.simple_evaluate)
        if "apply_chat_template" in sig.parameters:
            extra["apply_chat_template"] = True
            if "fewshot_as_multiturn" in sig.parameters:
                extra["fewshot_as_multiturn"] = True

    scores = {}
    for fs, tlist in by_fewshot.items():
        results = evaluator.simple_evaluate(
            model=lm, tasks=tlist, num_fewshot=fs,
            batch_size="auto", random_seed=None, numpy_random_seed=None,
            torch_random_seed=None, **extra,
        )
        for task in tlist:
            if task in results["results"]:
                score = _extract_lmeval_score(results["results"][task])
                scores[task] = round(score * 100, 2) if score is not None else None
    return scores


# Back-compat alias used by older scripts.
def evaluate_model(model, tokenizer, tasks=None, num_fewshot=0):
    return evaluate_lmeval(model, tokenizer, tasks)


# ---------------------------------------------------------------------------
# 2. WikiText-2 PPL
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_wikitext_ppl(model, tokenizer, seq_len: int = 2048, stride: int = 2048,
                          max_tokens: int = None) -> float:
    """
    Sliding-window NLL over wikitext-2 raw test split.
    Returns perplexity (float).
    """
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(ds["text"])
    enc = tokenizer(text, return_tensors="pt").input_ids[0]
    if max_tokens is not None:
        enc = enc[:max_tokens]
    device = next(model.parameters()).device

    nll_sum, ntok = 0.0, 0
    for i in range(0, enc.size(0), stride):
        chunk = enc[i:i + seq_len].to(device)
        if chunk.size(0) < 2:
            break
        input_ids = chunk.unsqueeze(0)
        out = model(input_ids, labels=input_ids)
        # `loss` is mean NLL over (seq_len - 1) targets
        n = chunk.size(0) - 1
        nll_sum += out.loss.float().item() * n
        ntok += n
    return round(math.exp(nll_sum / ntok), 4)


# ---------------------------------------------------------------------------
# 3. Needle-in-a-Haystack
# ---------------------------------------------------------------------------

_HAYSTACK_TEXT_CACHE = None


def _haystack_text(tokenizer, min_tokens: int = 16384):
    """Concatenate enough wikitext to cover the longest needed context."""
    global _HAYSTACK_TEXT_CACHE
    if _HAYSTACK_TEXT_CACHE is not None and _HAYSTACK_TEXT_CACHE[1] >= min_tokens:
        return _HAYSTACK_TEXT_CACHE[0]
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    pieces = [t for t in ds["text"] if len(t.strip()) > 100]
    text = "\n\n".join(pieces)
    n = tokenizer(text, return_tensors="pt").input_ids.size(1)
    _HAYSTACK_TEXT_CACHE = (text, n)
    return text


@torch.no_grad()
def evaluate_niah(model, tokenizer,
                  context_lengths=(256, 512, 1024, 2048, 4096),
                  num_samples: int = 20,
                  depth_fractions=(0.25, 0.5, 0.75),
                  seed: int = 0):
    """
    Synthetic Needle-in-a-Haystack: insert a magic-number sentence at a fraction
    `depth` of a long context built from wikitext, then ask the model to recall it.

    Accuracy = fraction of samples where the magic number appears as the
    top-1 next token after the recall prompt.

    Returns dict {context_length: {"accuracy": float (0-100), "count": int}}.
    """
    rng = random.Random(seed)
    haystack = _haystack_text(tokenizer, min_tokens=max(context_lengths) + 256)
    haystack_ids = tokenizer(haystack, return_tensors="pt").input_ids[0]

    device = next(model.parameters()).device
    out = {}

    for ctx_len in context_lengths:
        n_correct = 0
        n_total = 0
        for s in range(num_samples):
            # Build a unique 5-digit magic number
            magic = f"{rng.randint(10000, 99999)}"
            needle = f" The magic passcode is {magic}. "
            prompt_tail = "\nQuestion: What is the magic passcode?\nAnswer: The magic passcode is"

            needle_ids = tokenizer(needle, add_special_tokens=False, return_tensors="pt").input_ids[0]
            tail_ids = tokenizer(prompt_tail, add_special_tokens=False, return_tensors="pt").input_ids[0]
            target_ids = tokenizer(" " + magic, add_special_tokens=False, return_tensors="pt").input_ids[0]

            budget = ctx_len - needle_ids.size(0) - tail_ids.size(0)
            if budget < 32:
                continue
            if haystack_ids.size(0) < budget:
                continue
            offset = rng.randint(0, haystack_ids.size(0) - budget - 1)
            base = haystack_ids[offset:offset + budget]

            depth = depth_fractions[s % len(depth_fractions)]
            insert_at = int(budget * depth)
            ids = torch.cat([base[:insert_at], needle_ids, base[insert_at:], tail_ids]).unsqueeze(0).to(device)

            # Greedy decode the next len(target_ids) tokens
            generated = ids
            for _ in range(target_ids.size(0)):
                logits = model(generated).logits[:, -1, :]
                nxt = logits.argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, nxt], dim=1)
            pred = generated[0, -target_ids.size(0):].tolist()
            target = target_ids.tolist()
            if pred == target:
                n_correct += 1
            n_total += 1
        if n_total > 0:
            out[ctx_len] = {
                "accuracy": round(n_correct / n_total * 100, 2),
                "count": n_total,
            }
    return out


# ---------------------------------------------------------------------------
# 3b. RULER-style long-context retrieval (multi-key / multi-value NIAH)
# ---------------------------------------------------------------------------
# Harder than vanilla NIAH: distractor needles force the model to attend to a
# *specific* cached KV entry among many, which is exactly what KV-cache noise
# disrupts. Same synthetic-haystack construction as evaluate_niah.

_RULER_WORDS = [
    "apple", "river", "tiger", "cloud", "ember", "maple", "quartz", "violet",
    "harbor", "comet", "willow", "falcon", "onyx", "meadow", "saffron", "glacier",
]


@torch.no_grad()
def _ruler_generate_answer(model, tokenizer, ids, max_new_tokens, device):
    gen = model.generate(
        ids.to(device), max_new_tokens=max_new_tokens, do_sample=False,
        num_beams=1, pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(gen[0, ids.size(1):], skip_special_tokens=True)


@torch.no_grad()
def evaluate_ruler(model, tokenizer,
                   context_lengths=(4096, 8192),
                   num_samples: int = 20,
                   tasks=("niah_multikey", "niah_multivalue"),
                   depth_fractions=(0.25, 0.5, 0.75),
                   seed: int = 0):
    """
    RULER-style retrieval. Returns
      {task: {ctx_len: {"accuracy": pct, "count": n}}}.

    niah_multikey  : N distinct "magic word -> number" lines are scattered in
                     the haystack; the model is asked for ONE specific word's
                     number. Distractor keys make this a precise-retrieval test.
    niah_multivalue: ONE magic word is paired with M different numbers scattered
                     through the haystack; the model must recall ALL M. Score =
                     fraction of values recovered, averaged over samples.
    """
    rng = random.Random(seed)
    haystack = _haystack_text(tokenizer, min_tokens=max(context_lengths) + 512)
    haystack_ids = tokenizer(haystack, return_tensors="pt").input_ids[0]
    device = next(model.parameters()).device

    out = {t: {} for t in tasks}

    for ctx_len in context_lengths:
        for task in tasks:
            n_correct = 0.0
            n_total = 0
            for s in range(num_samples):
                if task == "niah_multikey":
                    n_keys = 4
                    words = rng.sample(_RULER_WORDS, n_keys)
                    vals = [f"{rng.randint(100000, 999999)}" for _ in words]
                    target_idx = rng.randrange(n_keys)
                    needles = [f" The magic {w} number is {v}. "
                               for w, v in zip(words, vals)]
                    target_val = vals[target_idx]
                    q = (f"\nQuestion: What is the magic {words[target_idx]} "
                         f"number?\nAnswer: The magic {words[target_idx]} number is")
                else:  # niah_multivalue
                    n_vals = 4
                    word = rng.choice(_RULER_WORDS)
                    vals = [f"{rng.randint(100000, 999999)}" for _ in range(n_vals)]
                    needles = [f" One magic {word} number is {v}. " for v in vals]
                    target_val = vals
                    q = (f"\nQuestion: List all magic {word} numbers.\n"
                         f"Answer: The magic {word} numbers are")

                needle_ids = [tokenizer(n, add_special_tokens=False,
                                        return_tensors="pt").input_ids[0]
                              for n in needles]
                tail_ids = tokenizer(q, add_special_tokens=False,
                                     return_tensors="pt").input_ids[0]
                needle_tok = sum(n.size(0) for n in needle_ids)
                budget = ctx_len - needle_tok - tail_ids.size(0)
                if budget < 64 or haystack_ids.size(0) < budget:
                    continue
                offset = rng.randint(0, haystack_ids.size(0) - budget - 1)
                base = haystack_ids[offset:offset + budget]

                # Scatter needles at distinct depths.
                pieces, last = [], 0
                for j, nid in enumerate(needle_ids):
                    depth = depth_fractions[j % len(depth_fractions)]
                    pos = min(int(budget * depth), budget)
                    pos = max(pos, last)
                    pieces.append(base[last:pos]); pieces.append(nid)
                    last = pos
                pieces.append(base[last:])
                ids = torch.cat(pieces + [tail_ids]).unsqueeze(0)

                pred_text = _ruler_generate_answer(model, tokenizer, ids, 48, device)

                if task == "niah_multikey":
                    n_correct += 1.0 if target_val in pred_text else 0.0
                else:
                    hit = sum(1 for v in target_val if v in pred_text)
                    n_correct += hit / len(target_val)
                n_total += 1

            if n_total > 0:
                out[task][ctx_len] = {
                    "accuracy": round(n_correct / n_total * 100, 2),
                    "count": n_total,
                }
    return out


# ---------------------------------------------------------------------------
# 4. LongBench (QA subset: narrativeqa, qasper, hotpotqa) — F1
# ---------------------------------------------------------------------------

_LONGBENCH_PROMPTS = {
    "narrativeqa": (
        "You are given a story, which can be either a novel or a movie script, "
        "and a question. Answer the question as concisely as you can, using a "
        "single phrase if possible.\n\nStory: {context}\n\nNow, answer the "
        "question based on the story as concisely as you can, using a single "
        "phrase if possible. Do not provide any explanation.\n\nQuestion: "
        "{input}\n\nAnswer:"
    ),
    "qasper": (
        "You are given a scientific article and a question. Answer the question "
        "as concisely as you can, using a single phrase or sentence if possible. "
        "If the question cannot be answered based on the information in the "
        "article, write \"unanswerable\". If the question is a yes/no question, "
        "answer \"yes\", \"no\", or \"unanswerable\". Do not provide any "
        "explanation.\n\nArticle: {context}\n\n Answer the question based on "
        "the above article as concisely as you can, using a single phrase or "
        "sentence if possible. If the question cannot be answered based on the "
        "information in the article, write \"unanswerable\". If the question is "
        "a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not "
        "provide any explanation.\n\nQuestion: {input}\n\nAnswer:"
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the "
        "answer and do not output any other words.\n\nThe following are given "
        "passages.\n{context}\n\nAnswer the question based on the given "
        "passages. Only give me the answer and do not output any other words."
        "\n\nQuestion: {input}\nAnswer:"
    ),
    # Summarization task (official LongBench prompt; no {input} field). Metric is
    # ROUGE-L, not F1 — see _LONGBENCH_ROUGE below.
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary "
        "of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of "
        "the report.\n\nSummary:"
    ),
}
_LONGBENCH_MAX_GEN = {"narrativeqa": 128, "qasper": 128, "hotpotqa": 32,
                      "gov_report": 512}
# Tasks scored with ROUGE-L (summarization) instead of token-F1 (extractive QA).
_LONGBENCH_ROUGE = {"gov_report"}


def _normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _f1(prediction: str, ground_truth: str) -> float:
    pt = _normalize_answer(prediction).split()
    gt = _normalize_answer(ground_truth).split()
    if not pt or not gt:
        return 0.0
    common = Counter(pt) & Counter(gt)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pt)
    recall = num_same / len(gt)
    return 2 * precision * recall / (precision + recall)


def _middle_truncate(input_ids: torch.Tensor, max_len: int) -> torch.Tensor:
    if input_ids.size(0) <= max_len:
        return input_ids
    half = max_len // 2
    return torch.cat([input_ids[:half], input_ids[-half:]], dim=0)


@torch.no_grad()
def evaluate_longbench(model, tokenizer, tasks=None, num_samples: int = 50,
                       max_length: int = 8192) -> dict:
    """
    LongBench subset. Loads each task from HF (zai-org/LongBench), truncates
    context to `max_length` tokens (keep head + tail), greedy-decodes the answer.
    Extractive-QA tasks → max token-F1 over reference answers. Summarization tasks
    in _LONGBENCH_ROUGE (gov_report) → ROUGE-L F-measure. Averages across samples.

    Returns per task {"f1": float, "count"} (QA) or {"rouge_l": float, "count"}
    (summarization); "avg_f1" is over the F1 tasks only (mixed metrics not pooled).
    """
    import os, zipfile
    from huggingface_hub import hf_hub_download
    from rouge_score import rouge_scorer
    if tasks is None:
        tasks = ["narrativeqa", "qasper", "hotpotqa"]
    device = next(model.parameters()).device
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    # zai-org/LongBench (renamed from THUDM/LongBench) ships all per-task jsonl
    # files inside a single data.zip — there is no per-file path on the hub and
    # the loading-script path is dead under new `datasets` releases.
    zip_path = hf_hub_download(
        repo_id="zai-org/LongBench", filename="data.zip", repo_type="dataset",
    )
    extract_root = os.path.join(os.path.dirname(zip_path), "longbench_extracted")
    if not os.path.isdir(extract_root):
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_root)

    out = {}
    for task in tasks:
        jsonl = os.path.join(extract_root, "data", f"{task}.jsonl")
        ds = load_dataset("json", data_files=jsonl, split="train")
        n = min(num_samples, len(ds))
        max_gen = _LONGBENCH_MAX_GEN[task]
        prompt_template = _LONGBENCH_PROMPTS[task]
        is_rouge = task in _LONGBENCH_ROUGE
        scores = []
        for i in range(n):
            ex = ds[i]
            # gov_report has no {input}; str.format ignores the extra kwarg.
            prompt = prompt_template.format(context=ex["context"], input=ex.get("input", ""))
            ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids[0]
            ids = _middle_truncate(ids, max_length - max_gen)
            ids = ids.unsqueeze(0).to(device)
            gen = model.generate(
                ids, max_new_tokens=max_gen, do_sample=False,
                temperature=1.0, num_beams=1,
                pad_token_id=tokenizer.eos_token_id,
            )
            pred = tokenizer.decode(gen[0, ids.size(1):], skip_special_tokens=True)
            if is_rouge:    # summarization → max ROUGE-L F over references
                best = max((rouge.score(gt, pred)["rougeL"].fmeasure
                            for gt in ex["answers"]), default=0.0)
            else:           # extractive QA → max token-F1 over references
                best = max((_f1(pred, gt) for gt in ex["answers"]), default=0.0)
            scores.append(best)
        mean_score = (sum(scores) / len(scores) if scores else 0.0) * 100
        if is_rouge:
            out[task] = {"rouge_l": round(mean_score, 2), "count": len(scores)}
            print(f"  [LongBench] {task}: ROUGE-L={out[task]['rouge_l']:.2f} ({len(scores)} samples)")
        else:
            out[task] = {"f1": round(mean_score, 2), "count": len(scores)}
            print(f"  [LongBench] {task}: F1={out[task]['f1']:.2f} ({len(scores)} samples)")
    f1_tasks = [t for t in tasks if t not in _LONGBENCH_ROUGE and t in out]
    if f1_tasks:    # avg over F1 tasks only; gov_report (ROUGE-L) reported separately
        out["avg_f1"] = round(sum(out[t]["f1"] for t in f1_tasks) / len(f1_tasks), 2)
    return out


# ---------------------------------------------------------------------------
# 5. Generation quality (SAMSum dialogue summarization) — ROUGE-L + BLEU
# ---------------------------------------------------------------------------

_SAMSUM_PROMPT = (
    "Summarize the following conversation in one or two sentences.\n\n"
    "Conversation:\n{dialogue}\n\nSummary:"
)


@torch.no_grad()
def evaluate_generation(model, tokenizer, dataset_id: str = "samsum",
                        num_samples: int = 50, max_new_tokens: int = 80) -> dict:
    """
    Dialogue summarization on SAMSum: greedy-decode a summary for each input
    dialogue, score against the reference summary with ROUGE-L (F-measure)
    and corpus-BLEU. Returns {rouge_l, bleu, count}.
    """
    from rouge_score import rouge_scorer
    import sacrebleu

    ds = load_dataset(dataset_id, split="test")
    n = min(num_samples, len(ds))
    device = next(model.parameters()).device
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

    preds, refs = [], []
    rouge_scores = []
    for i in range(n):
        ex = ds[i]
        prompt = _SAMSUM_PROMPT.format(dialogue=ex["dialogue"])
        ids = tokenizer(prompt, return_tensors="pt",
                        add_special_tokens=False).input_ids.to(device)
        gen = model.generate(
            ids, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=1.0, num_beams=1,
            pad_token_id=tokenizer.eos_token_id,
        )
        pred = tokenizer.decode(gen[0, ids.size(1):], skip_special_tokens=True).strip()
        # Take just the first line/sentence as the summary
        pred = pred.split("\n")[0].strip()
        ref = ex["summary"].strip()
        preds.append(pred)
        refs.append(ref)
        rouge_scores.append(scorer.score(ref, pred)["rougeL"].fmeasure)

    rouge_l = sum(rouge_scores) / len(rouge_scores) if rouge_scores else 0.0
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    out = {
        "rouge_l": round(rouge_l * 100, 2),
        "bleu": round(bleu, 2),
        "count": len(preds),
    }
    print(f"  [SAMSum] ROUGE-L={out['rouge_l']:.2f} BLEU={out['bleu']:.2f} "
          f"({out['count']} samples)")
    return out
