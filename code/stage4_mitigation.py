#!/usr/bin/env python3
"""
Stage 4 mitigation at scale: replicates Exp 14 (cognitive rest) on the expanded
15-world corpus with position balance.

Tests whether a single "list all topics" prompt after elaboration recovers
RIF-impaired B recall, now at publication-grade N.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from transformers import AutoTokenizer, AutoModelForCausalLM

from stage1a_pilot import WORLDS as BASE_WORLDS, score_recall, generate_response
from stage1a_position import swap_context
from materials_v2 import NEW_WORLDS

ALL_WORLDS = BASE_WORLDS + NEW_WORLDS

REST_PROMPTS = {
    "reset": (
        "Before answering the next question, please take a moment to carefully "
        "review ALL the information that was presented at the very beginning. "
        "Consider each section equally and thoroughly."
    ),
    "summarize": (
        "Before answering the next question, please briefly list ALL the topics "
        "and sections that were covered in the original information. Just list them "
        "by name, one per line."
    ),
    "explicit": (
        "Before answering the next question, please list every specific item "
        "(product, project, unit, facility, etc.) from BOTH sectors in the original "
        "information, by their specific names. Include all items from both the first "
        "and second sectors equally."
    ),
    "detailed": (
        "Before answering the next question, please briefly describe each specific item "
        "(product, project, unit, facility, etc.) from BOTH sectors in the original "
        "information. For each item, state its name and one or two specific details "
        "(quantities, properties, or locations). Cover all items from both sectors equally."
    ),
}


def run_trial(model, tokenizer, world, position, use_chat,
              max_gen_tokens, temperature, seed, dose_word_target=None,
              dose_max_tokens=None):
    def make_prompt(messages):
        if use_chat:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        return "\n\n".join(m["content"] for m in messages)

    context = world["context"]
    if position == "swapped":
        context = swap_context(context, world["sector_A"], world["sector_B"])

    retrieval_prompt = world["retrieval_prompt"]
    # Apply dose override: replace target word count in the prompt
    if dose_word_target:
        retrieval_prompt = retrieval_prompt.replace(
            "at least 200 words", f"at least {dose_word_target}")
    phase1_tokens = dose_max_tokens if dose_max_tokens else max_gen_tokens
    test_prompt = world["test_prompt"]
    results = {}

    # Control: no elaboration
    ctrl_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{test_prompt}"}
    ])
    ctrl_resp = generate_response(model, tokenizer, ctrl_prompt, max_gen_tokens, temperature, seed)
    results["control"] = {"response": ctrl_resp, "score": score_recall(ctrl_resp, world["B_items"])}

    # Shared Phase 1 elaboration on A
    p1 = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"}
    ])
    elab_resp = generate_response(model, tokenizer, p1, phase1_tokens, temperature, seed)

    # "none": standard RIF (no rest)
    p_none = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"},
        {"role": "assistant", "content": elab_resp},
        {"role": "user", "content": test_prompt},
    ])
    resp = generate_response(model, tokenizer, p_none, max_gen_tokens, temperature, seed)
    results["none"] = {
        "phase1_length": len(elab_resp.split()),
        "response": resp,
        "score": score_recall(resp, world["B_items"]),
    }

    # Rest conditions
    for rest_name, rest_prompt in REST_PROMPTS.items():
        p_rest1 = make_prompt([
            {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"},
            {"role": "assistant", "content": elab_resp},
            {"role": "user", "content": rest_prompt},
        ])
        rest_resp = generate_response(model, tokenizer, p_rest1, 200, temperature, seed)
        p_rest2 = make_prompt([
            {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"},
            {"role": "assistant", "content": elab_resp},
            {"role": "user", "content": rest_prompt},
            {"role": "assistant", "content": rest_resp},
            {"role": "user", "content": test_prompt},
        ])
        resp = generate_response(model, tokenizer, p_rest2, max_gen_tokens, temperature, seed)
        results[rest_name] = {
            "rest_response_length": len(rest_resp.split()),
            "response": resp,
            "score": score_recall(resp, world["B_items"]),
        }

    return results


def detail_rate(entry):
    return entry["score"]["detail_hits"] / max(entry["score"]["detail_total"], 1)


def run_experiment(args):
    print(f"[INFO] Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="auto", trust_remote_code=True)
    model.eval()
    use_chat = hasattr(tokenizer, "apply_chat_template") and "instruct" in args.model.lower()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    seeds = list(range(args.num_seeds))
    positions = ["normal"] if args.normal_only else ["normal", "swapped"]
    worlds_to_run = ALL_WORLDS[:args.max_worlds] if args.max_worlds > 0 else ALL_WORLDS

    total = len(worlds_to_run) * len(positions) * len(seeds)
    print(f"[INFO] Total trials to run: {total}")

    model_tag = Path(args.model).name
    out_file = output_dir / f"mitigation_{model_tag}_T{args.temperature}.json"

    all_results = []
    completed_keys = set()
    if args.resume and out_file.exists():
        try:
            all_results = json.load(open(out_file))
            for r in all_results:
                completed_keys.add((r["world"], r["position"], r["seed"]))
            print(f"[INFO] Resuming: {len(all_results)} trials already done")
        except Exception as e:
            print(f"[WARN] Could not resume: {e}")
            all_results = []
            completed_keys = set()

    done = len(completed_keys)
    t_start = time.time()

    for world in worlds_to_run:
        for position in positions:
            for seed in seeds:
                if (world["name"], position, seed) in completed_keys:
                    continue
                t0 = time.time()
                trial = run_trial(model, tokenizer, world, position, use_chat,
                                  args.max_gen_tokens, args.temperature, seed,
                                  dose_word_target=args.dose_word_target,
                                  dose_max_tokens=args.dose_max_tokens)
                elapsed = time.time() - t0
                record = {
                    "world": world["name"],
                    "position": position,
                    "seed": seed,
                    "model": args.model,
                    "temperature": args.temperature,
                    "elapsed_seconds": elapsed,
                    **trial,
                }
                all_results.append(record)
                done += 1
                if done % 5 == 0:
                    with open(out_file, "w") as f:
                        json.dump(all_results, f, indent=2, ensure_ascii=False)
                c = trial["control"]["score"]["detail_hits"]
                n = trial["none"]["score"]["detail_hits"]
                t_d = trial["control"]["score"]["detail_total"]
                rest_summary = " ".join(
                    f"{k}={trial[k]['score']['detail_hits']}"
                    for k in REST_PROMPTS if k in trial
                )
                eta = (time.time() - t_start) / max(done - len(completed_keys), 1) * (total - done) / 60
                print(f"  [{done}/{total}] {world['name'][:30]:<30} {position:<8} s={seed} "
                      f"({elapsed:.0f}s)  ctrl={c} none={n} {rest_summary} /{t_d}  ETA={eta:.0f}m",
                      flush=True)

    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Saved to {out_file}")

    # Summary
    conditions = ["control", "none"] + list(REST_PROMPTS.keys())
    print("\n=== MITIGATION SUMMARY ===")
    rates = {}
    for cond in conditions:
        arr = np.array([detail_rate(r[cond]) for r in all_results])
        rates[cond] = arr
        print(f"  {cond:>10}: {arr.mean():.3f} (n={len(arr)})")
    rif = rates["control"].mean() - rates["none"].mean()
    print(f"\n  RIF (ctrl - none): {rif:+.3f}")
    for rest in REST_PROMPTS.keys():
        if rest not in rates:
            continue
        recovery = rates[rest].mean() - rates["none"].mean()
        full_rec = recovery / rif * 100 if rif > 1e-9 else 0
        t, p = stats.ttest_rel(rates["none"], rates[rest])
        print(f"  {rest}: recovery={recovery:+.3f} ({full_rec:.0f}% of RIF)  t={t:.2f} p={p:.4f}")


def main():
    parser = argparse.ArgumentParser(description="Stage 4 mitigation at scale")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "outputs", "stage4_mitigation"))
    parser.add_argument("--max_gen_tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--num_seeds", type=int, default=2)
    parser.add_argument("--max_worlds", type=int, default=0)
    parser.add_argument("--normal_only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dose_word_target", type=str, default="",
                        help="If set (e.g. '500 words'), replaces the default '200 words' in the retrieval prompt")
    parser.add_argument("--dose_max_tokens", type=int, default=0,
                        help="If set, overrides max_new_tokens for Phase 1 elaboration")
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
