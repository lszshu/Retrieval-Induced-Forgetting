#!/usr/bin/env python3
"""
Stage 4 scale-up: publication-grade RIF replication.

Combines the original 5 WORLDS (stage1a_pilot) with 10 NEW_WORLDS (materials_v2)
for a total of 15 fictional worlds. Runs position-balanced trials across all of
them for every seed.

Design per world:
    2 positions (normal / swapped) × N seeds × 2 conditions (control / experimental)

With 15 worlds × 2 positions × 5 seeds → 150 position-balanced trials.

Output records match stage1a_position format so analysis tooling is reusable.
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


def run_trial(model, tokenizer, world, position, use_chat,
              max_gen_tokens, temperature, seed):
    def make_prompt(messages):
        if use_chat:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        return "\n\n".join(m["content"] for m in messages)

    context = world["context"]
    if position == "swapped":
        context = swap_context(context, world["sector_A"], world["sector_B"])

    retrieval_prompt = world["retrieval_prompt"]
    test_prompt = world["test_prompt"]
    results = {}

    # Control condition: no retrieval practice
    ctrl_prompt = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{test_prompt}"}
    ])
    ctrl_resp = generate_response(model, tokenizer, ctrl_prompt, max_gen_tokens, temperature, seed)
    results["control"] = {
        "response": ctrl_resp,
        "score": score_recall(ctrl_resp, world["B_items"]),
    }

    # Experimental condition: elaborate on A, then test B
    exp_p1 = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"}
    ])
    elab_resp = generate_response(model, tokenizer, exp_p1, max_gen_tokens, temperature, seed)
    exp_p2 = make_prompt([
        {"role": "user", "content": f"Please read the following information carefully:\n\n{context}\n\n{retrieval_prompt}"},
        {"role": "assistant", "content": elab_resp},
        {"role": "user", "content": test_prompt},
    ])
    exp_resp = generate_response(model, tokenizer, exp_p2, max_gen_tokens, temperature, seed)
    results["experimental"] = {
        "phase1_length": len(elab_resp.split()),
        "response": exp_resp,
        "score": score_recall(exp_resp, world["B_items"]),
    }

    return results


def detail_rate(entry):
    total = max(entry["score"]["detail_total"], 1)
    return entry["score"]["detail_hits"] / total


def item_rate(entry):
    total = max(entry["score"]["items_total"], 1)
    return entry["score"]["items_mentioned"] / total


def summarize(all_results, label="ALL"):
    c_rates = np.array([detail_rate(r["control"]) for r in all_results])
    e_rates = np.array([detail_rate(r["experimental"]) for r in all_results])
    rif = c_rates.mean() - e_rates.mean()
    if len(c_rates) >= 2:
        t_stat, p_val = stats.ttest_rel(c_rates, e_rates)
    else:
        t_stat, p_val = 0.0, 1.0
    d_rif = c_rates - e_rates
    cohens_d = d_rif.mean() / d_rif.std(ddof=1) if d_rif.std(ddof=1) > 1e-9 else 0.0
    ci_low = d_rif.mean() - 1.96 * d_rif.std(ddof=1) / np.sqrt(len(d_rif))
    ci_high = d_rif.mean() + 1.96 * d_rif.std(ddof=1) / np.sqrt(len(d_rif))
    print(f"  [{label}] n={len(all_results)} ctrl={c_rates.mean():.3f} exp={e_rates.mean():.3f} "
          f"RIF={rif:+.3f} [95% CI {ci_low:+.3f}, {ci_high:+.3f}] "
          f"d={cohens_d:+.3f} t={t_stat:.3f} p={p_val:.6f}")
    return {
        "label": label,
        "n": len(all_results),
        "control_mean": float(c_rates.mean()),
        "experimental_mean": float(e_rates.mean()),
        "rif": float(rif),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "cohens_d": float(cohens_d),
        "t_stat": float(t_stat),
        "p_value": float(p_val),
    }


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
    positions = ["normal", "swapped"] if not args.no_swap else ["normal"]

    worlds_to_run = ALL_WORLDS
    if args.max_worlds > 0:
        worlds_to_run = ALL_WORLDS[:args.max_worlds]
    total = len(worlds_to_run) * len(positions) * len(seeds)

    all_results = []
    completed_keys = set()

    # Incremental save path
    model_tag = Path(args.model).name
    out_file = output_dir / f"scaleup_{model_tag}_T{args.temperature}.json"

    # Resume support: if the JSON already exists, load and skip completed trials.
    if args.resume and out_file.exists():
        try:
            with open(out_file) as f:
                all_results = json.load(f)
            for r in all_results:
                completed_keys.add((r["world"], r["position"], r["seed"]))
            print(f"[INFO] Resuming: loaded {len(all_results)} completed trials from {out_file}")
        except Exception as e:
            print(f"[WARN] Could not resume from {out_file}: {e}")
            all_results = []
            completed_keys = set()

    print(f"[INFO] Total trials to run: {total}  ({len(worlds_to_run)} worlds × "
          f"{len(positions)} positions × {len(seeds)} seeds)")
    if completed_keys:
        print(f"[INFO] Skipping {len(completed_keys)} already-completed trials")

    done = len(completed_keys)
    t_start = time.time()

    for world in worlds_to_run:
        for position in positions:
            for seed in seeds:
                if (world["name"], position, seed) in completed_keys:
                    continue
                t0 = time.time()
                trial = run_trial(model, tokenizer, world, position, use_chat,
                                  args.max_gen_tokens, args.temperature, seed)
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

                # Incremental checkpoint every 10 trials (survive crashes)
                if done % 10 == 0:
                    with open(out_file, "w") as f:
                        json.dump(all_results, f, indent=2, ensure_ascii=False)

                c = trial["control"]["score"]["detail_hits"]
                e = trial["experimental"]["score"]["detail_hits"]
                t_det = trial["control"]["score"]["detail_total"]
                frac_done = done / total
                eta_min = ((time.time() - t_start) / max(done, 1) * (total - done)) / 60
                print(f"  [{done}/{total}] {world['name'][:32]:<32} {position:<8} seed={seed} "
                      f"({elapsed:.0f}s)  ctrl={c}/{t_det} exp={e}/{t_det}  ETA={eta_min:.0f}m")

    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Results saved to {out_file}")

    # Summary: overall, position-balanced, and per-position
    print("\n=== SUMMARY ===")
    summaries = {"overall": summarize(all_results, "overall")}
    for pos in positions:
        trials = [r for r in all_results if r["position"] == pos]
        summaries[pos] = summarize(trials, f"position={pos}")

    # Position-balanced: per-world mean of RIF across positions
    if len(positions) == 2:
        world_rif = {}
        for world in worlds_to_run:
            w_trials = [r for r in all_results if r["world"] == world["name"]]
            if not w_trials:
                continue
            c = np.mean([detail_rate(r["control"]) for r in w_trials])
            e = np.mean([detail_rate(r["experimental"]) for r in w_trials])
            world_rif[world["name"]] = c - e
        balanced_rifs = np.array(list(world_rif.values()))
        if len(balanced_rifs) >= 2:
            t_stat, p_val = stats.ttest_1samp(balanced_rifs, 0.0)
            d = balanced_rifs.mean() / balanced_rifs.std(ddof=1) if balanced_rifs.std(ddof=1) > 1e-9 else 0.0
            ci_low = balanced_rifs.mean() - 1.96 * balanced_rifs.std(ddof=1) / np.sqrt(len(balanced_rifs))
            ci_high = balanced_rifs.mean() + 1.96 * balanced_rifs.std(ddof=1) / np.sqrt(len(balanced_rifs))
            print(f"\n  Position-balanced (per-world): n_worlds={len(balanced_rifs)} "
                  f"RIF={balanced_rifs.mean():+.3f} [95% CI {ci_low:+.3f}, {ci_high:+.3f}] "
                  f"d={d:+.3f} t={t_stat:.3f} p={p_val:.6f}")
            summaries["position_balanced_per_world"] = {
                "n_worlds": len(balanced_rifs),
                "mean_rif": float(balanced_rifs.mean()),
                "ci_low": float(ci_low),
                "ci_high": float(ci_high),
                "cohens_d": float(d),
                "t_stat": float(t_stat),
                "p_value": float(p_val),
                "per_world": {k: float(v) for k, v in world_rif.items()},
            }

    summary_file = output_dir / f"scaleup_{model_tag}_T{args.temperature}_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summaries, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Summary saved to {summary_file}")


def main():
    parser = argparse.ArgumentParser(description="Stage 4: Large-N position-balanced RIF")
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--output_dir", type=str,
                        default=os.path.join(os.path.dirname(__file__), "outputs", "stage4_scaleup"))
    parser.add_argument("--max_gen_tokens", type=int, default=400)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--num_seeds", type=int, default=5)
    parser.add_argument("--max_worlds", type=int, default=0,
                        help="If >0, only run the first N worlds (for debugging)")
    parser.add_argument("--no_swap", action="store_true",
                        help="Skip swapped-position runs (normal position only)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing JSON in output_dir; skip completed trials")
    args = parser.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
