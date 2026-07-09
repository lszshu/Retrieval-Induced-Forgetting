#!/usr/bin/env python3
"""
Stage 4 mitigation LLM-judge rescoring.

Takes a mitigation JSON (with control/none/reset/summarize conditions) and
re-scores all 4 conditions per trial using an LLM judge. Adds 'judge_score'
to each condition dict.
"""

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
from scipy import stats
from transformers import AutoTokenizer, AutoModelForCausalLM

from stage4_llm_judge import judge_response, parse_judge_output


def rescore_file(input_path, output_path, judge_model_name, max_trials=0):
    print(f"[INFO] Loading judge model: {judge_model_name}")
    tokenizer = AutoTokenizer.from_pretrained(judge_model_name, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        judge_model_name, dtype=torch.float16, device_map="auto", trust_remote_code=True)
    model.eval()
    use_chat = hasattr(tokenizer, "apply_chat_template") and "instruct" in judge_model_name.lower()

    print(f"[INFO] Loading trials from {input_path}")
    with open(input_path) as f:
        trials = json.load(f)

    from stage1a_pilot import WORLDS as BASE_WORLDS
    from materials_v2 import NEW_WORLDS
    world_map = {w["name"]: w for w in BASE_WORLDS + NEW_WORLDS}

    if max_trials > 0:
        trials = trials[:max_trials]

    # Dynamically discover conditions present in the file (besides metadata keys)
    metadata_keys = {"world", "position", "seed", "model", "temperature", "elapsed_seconds"}
    sample = trials[0] if trials else {}
    conditions = [k for k in sample.keys() if k not in metadata_keys and isinstance(sample[k], dict) and "response" in sample[k]]
    print(f"[INFO] Conditions detected: {conditions}")
    t_start = time.time()
    judged = []
    for idx, trial in enumerate(trials):
        world = world_map.get(trial["world"])
        if world is None:
            print(f"  [WARN] Unknown world: {trial['world']}")
            continue
        B_items = world["B_items"]

        t0 = time.time()
        new_trial = dict(trial)
        for cond in conditions:
            if cond not in trial:
                continue
            new_trial[cond] = dict(trial[cond])
            new_trial[cond]["judge_score"] = judge_response(
                model, tokenizer, trial[cond]["response"], B_items, use_chat)

        elapsed = time.time() - t0
        judged.append(new_trial)

        eta_min = (time.time() - t_start) / (idx + 1) * (len(trials) - idx - 1) / 60
        dt = new_trial[conditions[0]]["judge_score"]["detail_total"]
        cond_summary = " ".join(
            f"{k[:4]}={new_trial[k]['judge_score']['detail_hits']}"
            for k in conditions
        )
        print(f"  [{idx+1}/{len(trials)}] {trial['world'][:28]:<28} {trial.get('position','?'):<8} "
              f"{cond_summary} /{dt}  ({elapsed:.0f}s)  ETA={eta_min:.0f}m",
              flush=True)

        if (idx + 1) % 5 == 0:
            with open(output_path, "w") as f:
                json.dump(judged, f, indent=2, ensure_ascii=False)

    with open(output_path, "w") as f:
        json.dump(judged, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Judged results saved to {output_path}")

    # Compare string vs judge
    def rates(metric, cond):
        arr = np.array([t[cond][metric]["detail_hits"] / max(t[cond][metric]["detail_total"], 1)
                        for t in judged])
        return arr

    print("\n=== STRING vs JUDGE COMPARISON ===")
    print(f"{'cond':<12} {'str':>8} {'judge':>8} {'diff':>8}")
    for cond in conditions:
        s = rates("score", cond)
        j = rates("judge_score", cond)
        print(f"{cond:<12} {s.mean():>8.3f} {j.mean():>8.3f} {j.mean()-s.mean():>+8.3f}")

    # Per-position judge analysis
    print("\n=== JUDGE-BASED RECOVERY ===")
    mitigation_conds = [c for c in conditions if c not in ("control", "none")]
    for pos in ['normal', 'swapped', 'pooled']:
        pos_trials = judged if pos == 'pooled' else [t for t in judged if t.get('position') == pos]
        if not pos_trials:
            continue
        def arr(cond):
            return np.array([t[cond]['judge_score']['detail_hits'] / max(t[cond]['judge_score']['detail_total'], 1) for t in pos_trials])
        c = arr('control')
        n = arr('none')
        rif = c.mean() - n.mean()
        print(f"\n{pos} (n={len(pos_trials)}):  ctrl={c.mean():.3f} none={n.mean():.3f} RIF={rif:+.3f}")
        for mc in mitigation_conds:
            m = arr(mc)
            if rif > 0.001:
                rec = (m.mean() - n.mean()) / rif * 100
                print(f"  {mc:<12}: mean={m.mean():.3f}  recovery={rec:.0f}%")


def main():
    parser = argparse.ArgumentParser(description="LLM-judge for mitigation data")
    parser.add_argument("--input", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--judge_model", type=str, default="mistralai/Mistral-7B-Instruct-v0.3")
    parser.add_argument("--max_trials", type=int, default=0)
    args = parser.parse_args()
    rescore_file(args.input, args.output, args.judge_model, args.max_trials)


if __name__ == "__main__":
    main()
