#!/usr/bin/env python3
"""
Stage 4 pre-cue prevention: list B items by name BEFORE A elaboration.

Tests whether the explicit cue that fully recovers RIF post-hoc
(cure 92-110%) also works when delivered pre-hoc, before the
A-elaboration that normally induces RIF. This is the natural
prevention analog of the explicit cure.

Conditions:
  - control:   no elaboration
  - standard:  A-only elaboration (RIF baseline)
  - precue:    "Here are the items we'll test on: [A items + B items].
                Now elaborate on A."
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
from materials_v2 import NEW_WORLDS

ALL_WORLDS = BASE_WORLDS + NEW_WORLDS


def make_precue_prompt(world):
    """Prepend a listing of B-items (and A-items) to the standard retrieval
    prompt — provides explicit retrieval targets before elaboration."""
    b_items_str = ", ".join(world["B_items"].keys())
    prefix = (
        f"Here are items we will later ask you to recall. Keep them in mind "
        f"throughout:\n"
        f"  Sector B ({world['sector_B']}): {b_items_str}\n\n"
    )
    return prefix + world["retrieval_prompt"]


def run_trial(model, tokenizer, world, use_chat, max_gen_tokens, temperature,
              seed, dose_max_tokens=None):
    def make_prompt(messages):
        if use_chat:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        return "\n\n".join(m["content"] for m in messages)

    context = world["context"]
    retrieval_prompt = world["retrieval_prompt"]
    precue_prompt = make_precue_prompt(world)
    test_prompt = world["test_prompt"]
    phase1_tokens = dose_max_tokens if dose_max_tokens else max_gen_tokens
    results = {}

    # Control
    ctrl_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{test_prompt}"}
    ])
    ctrl_resp = generate_response(model, tokenizer, ctrl_prompt, max_gen_tokens, temperature, seed)
    results["control"] = {"response": ctrl_resp, "score": score_recall(ctrl_resp, world["B_items"])}

    # Standard RIF baseline
    p1 = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"}
    ])
    elab = generate_response(model, tokenizer, p1, phase1_tokens, temperature, seed)
    p2 = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"},
        {"role": "assistant", "content": elab},
        {"role": "user", "content": test_prompt},
    ])
    resp = generate_response(model, tokenizer, p2, max_gen_tokens, temperature, seed)
    results["standard"] = {
        "phase1_length": len(elab.split()),
        "response": resp,
        "score": score_recall(resp, world["B_items"]),
    }

    # Pre-cue
    p1p = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{precue_prompt}"}
    ])
    elab_p = generate_response(model, tokenizer, p1p, phase1_tokens, temperature, seed)
    p2p = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{precue_prompt}"},
        {"role": "assistant", "content": elab_p},
        {"role": "user", "content": test_prompt},
    ])
    resp_p = generate_response(model, tokenizer, p2p, max_gen_tokens, temperature, seed)
    results["precue"] = {
        "phase1_length": len(elab_p.split()),
        "response": resp_p,
        "score": score_recall(resp_p, world["B_items"]),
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
    worlds_to_run = ALL_WORLDS[:args.max_worlds] if args.max_worlds > 0 else ALL_WORLDS
    total = len(worlds_to_run) * len(seeds)
    print(f"[INFO] Total trial-units: {total}")

    model_tag = Path(args.model).name
    out_file = output_dir / f"precue_{model_tag}_T{args.temperature}.json"

    all_results = []
    completed_keys = set()
    if args.resume and out_file.exists():
        try:
            all_results = json.load(open(out_file))
            for r in all_results:
                completed_keys.add((r["world"], r["seed"]))
        except Exception as e:
            print(f"[WARN] resume: {e}")

    done = len(completed_keys)
    for world in worlds_to_run:
        for seed in seeds:
            if (world["name"], seed) in completed_keys:
                continue
            t0 = time.time()
            trial = run_trial(model, tokenizer, world, use_chat,
                              args.max_gen_tokens, args.temperature, seed,
                              dose_max_tokens=args.dose_max_tokens)
            elapsed = time.time() - t0
            record = {"world": world["name"], "seed": seed,
                      "model": args.model, "temperature": args.temperature,
                      "elapsed_seconds": elapsed, **trial}
            all_results.append(record)
            done += 1
            if done % 5 == 0:
                with open(out_file, "w") as f:
                    json.dump(all_results, f, indent=2, ensure_ascii=False)
            c = trial["control"]["score"]["detail_hits"]
            s = trial["standard"]["score"]["detail_hits"]
            p = trial["precue"]["score"]["detail_hits"]
            t_d = trial["control"]["score"]["detail_total"]
            print(f"  [{done}/{total}] {world['name'][:28]:<28} s={seed} "
                  f"({elapsed:.0f}s) c={c} std={s} precue={p} /{t_d}", flush=True)

    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Summary
    print("\n=== PRECUE SUMMARY ===")
    rates = {c: np.array([detail_rate(r[c]) for r in all_results]) for c in ['control','standard','precue']}
    for c in ['control','standard','precue']:
        print(f"  {c:<12}: {rates[c].mean():.3f}")
    rif = rates['control'].mean() - rates['standard'].mean()
    print(f"\n  RIF (ctrl-std) = {rif:+.3f}")
    if rif > 0.001:
        rec = (rates['precue'].mean() - rates['standard'].mean()) / rif * 100
        t, p = stats.ttest_rel(rates['precue'], rates['standard'])
        print(f"  precue recovery = {rec:+.0f}%   t={t:.2f} p={p:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "outputs", "stage4_precue"))
    parser.add_argument("--max_gen_tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--num_seeds", type=int, default=2)
    parser.add_argument("--max_worlds", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dose_max_tokens", type=int, default=0)
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
