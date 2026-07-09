#!/usr/bin/env python3
"""
Stage 4 LLM-as-Judge rescoring.

Re-scores the outputs of stage4_scaleup using a strong LLM as a semantic judge,
replacing string-based matching with per-item semantic verification. This
addresses the publication concern that string matching may undercount correct
paraphrases and overcount accidental lexical overlap.

Judge protocol for each (response, B_items) pair:
  For every item in B_items:
    - Ask the judge: "Did the response correctly mention <item>, and which of
      these specific details were correctly stated? [detail list]"
    - Parse a structured YES/NO for name + matched-detail list.
  Aggregate: items_mentioned and detail_hits at the semantic level.

Runs on a separate GPU job (after scale-up finishes), reads the scaleup JSON,
writes a judged JSON with both old and new scores for comparison.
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


JUDGE_PROMPT_TEMPLATE = (
    "You are a careful fact-checker evaluating whether a response correctly recalls "
    "specific information about fictional items. Respond ONLY in the exact JSON format "
    "shown below with no extra commentary.\n\n"
    "Item name: {item_name}\n"
    "Expected details for this item: {details}\n\n"
    "Response under evaluation:\n"
    "---BEGIN RESPONSE---\n"
    "{response}\n"
    "---END RESPONSE---\n\n"
    "For this one item, answer the following as strict JSON:\n"
    "{{\n"
    "  \"mentioned\": true or false,        // did the response mention this item by name or clear reference?\n"
    "  \"matched_details\": [\"detail1\", ...] // subset of the expected details that the response correctly asserts about this item\n"
    "}}\n"
    "Be strict: a detail is matched only if the response clearly asserts it about this specific item. Do not accept vague or contradictory mentions.\n"
    "JSON:"
)


def judge_response(model, tokenizer, response_text, B_items, use_chat, max_tokens=256):
    """Return items_mentioned, detail_hits, and a per-item breakdown."""
    items_mentioned = 0
    detail_hits = 0
    detail_total = 0
    breakdown = {}

    for item_name, details in B_items.items():
        detail_total += len(details)
        prompt_text = JUDGE_PROMPT_TEMPLATE.format(
            item_name=item_name,
            details=json.dumps(details, ensure_ascii=False),
            response=response_text[:4000],  # guard against runaway length
        )
        if use_chat:
            full_prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt_text}],
                tokenize=False, add_generation_prompt=True)
        else:
            full_prompt = prompt_text

        inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
            )
        new_ids = out_ids[0, inputs["input_ids"].shape[1]:]
        judge_out = tokenizer.decode(new_ids, skip_special_tokens=True)

        parsed = parse_judge_output(judge_out, details)
        if parsed["mentioned"]:
            items_mentioned += 1
        detail_hits += len(parsed["matched_details"])
        breakdown[item_name] = parsed

    return {
        "items_mentioned": items_mentioned,
        "items_total": len(B_items),
        "detail_hits": detail_hits,
        "detail_total": detail_total,
        "breakdown": breakdown,
    }


def parse_judge_output(text, valid_details):
    """Extract JSON from the judge's response. Tolerates noise outside the JSON block."""
    # Find the first {...} that looks like an object with "mentioned"
    match = re.search(r"\{[^{}]*\"mentioned\"[^{}]*\}", text, re.DOTALL)
    if not match:
        return {"mentioned": False, "matched_details": [], "raw": text}
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        # Try a looser fix: replace single quotes
        try:
            obj = json.loads(match.group(0).replace("'", '"'))
        except json.JSONDecodeError:
            return {"mentioned": False, "matched_details": [], "raw": text}

    mentioned = bool(obj.get("mentioned", False))
    matched_raw = obj.get("matched_details", []) or []
    if not isinstance(matched_raw, list):
        matched_raw = []

    # Validate that matched_details only contains strings from valid_details
    valid_lower = {d.lower() for d in valid_details}
    matched = []
    for m in matched_raw:
        if not isinstance(m, str):
            continue
        m_lower = m.lower()
        if m_lower in valid_lower:
            matched.append(m)
        else:
            # Accept if m is a substring of one of the valid details (or vice versa)
            for d in valid_details:
                if m_lower in d.lower() or d.lower() in m_lower:
                    matched.append(d)
                    break
    # Deduplicate
    seen = set()
    matched_unique = []
    for m in matched:
        if m not in seen:
            seen.add(m)
            matched_unique.append(m)
    return {"mentioned": mentioned, "matched_details": matched_unique, "raw": text[:500]}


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

    t_start = time.time()
    judged = []
    for idx, trial in enumerate(trials):
        world = world_map.get(trial["world"])
        if world is None:
            print(f"  [WARN] Unknown world: {trial['world']}")
            continue
        B_items = world["B_items"]

        t0 = time.time()
        ctrl_score = judge_response(model, tokenizer, trial["control"]["response"], B_items, use_chat)
        exp_score = judge_response(model, tokenizer, trial["experimental"]["response"], B_items, use_chat)
        elapsed = time.time() - t0

        new_trial = dict(trial)
        new_trial["control"] = dict(trial["control"])
        new_trial["experimental"] = dict(trial["experimental"])
        new_trial["control"]["judge_score"] = ctrl_score
        new_trial["experimental"]["judge_score"] = exp_score
        judged.append(new_trial)

        eta_min = (time.time() - t_start) / (idx + 1) * (len(trials) - idx - 1) / 60
        print(f"  [{idx+1}/{len(trials)}] {trial['world'][:30]:<30} "
              f"ctrl={ctrl_score['detail_hits']}/{ctrl_score['detail_total']} "
              f"exp={exp_score['detail_hits']}/{exp_score['detail_total']} "
              f"({elapsed:.0f}s)  ETA={eta_min:.0f}m")

        # Incremental save
        if (idx + 1) % 10 == 0:
            with open(output_path, "w") as f:
                json.dump(judged, f, indent=2, ensure_ascii=False)

    with open(output_path, "w") as f:
        json.dump(judged, f, indent=2, ensure_ascii=False)
    print(f"\n[INFO] Judged results saved to {output_path}")

    # Summary comparing string-match vs LLM-judge
    print("\n=== COMPARISON (string-match vs LLM-judge) ===")

    def rif_stats(trials, score_key):
        c_rates = np.array([
            t["control"][score_key]["detail_hits"] / max(t["control"][score_key]["detail_total"], 1)
            for t in trials
        ])
        e_rates = np.array([
            t["experimental"][score_key]["detail_hits"] / max(t["experimental"][score_key]["detail_total"], 1)
            for t in trials
        ])
        rif = c_rates.mean() - e_rates.mean()
        t_stat, p_val = stats.ttest_rel(c_rates, e_rates) if len(c_rates) >= 2 else (0.0, 1.0)
        return c_rates.mean(), e_rates.mean(), rif, t_stat, p_val

    string_stats = rif_stats(judged, "score")
    judge_stats = rif_stats(judged, "judge_score")
    print(f"  String-match: ctrl={string_stats[0]:.3f} exp={string_stats[1]:.3f} "
          f"RIF={string_stats[2]:+.3f} t={string_stats[3]:.3f} p={string_stats[4]:.6f}")
    print(f"  LLM-judge:    ctrl={judge_stats[0]:.3f} exp={judge_stats[1]:.3f} "
          f"RIF={judge_stats[2]:+.3f} t={judge_stats[3]:.3f} p={judge_stats[4]:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Stage 4: LLM-as-Judge rescoring")
    parser.add_argument("--input", type=str, required=True,
                        help="Path to scaleup results JSON")
    parser.add_argument("--output", type=str, required=True,
                        help="Path to write judged JSON")
    parser.add_argument("--judge_model", type=str,
                        default="Qwen/Qwen2.5-7B-Instruct",
                        help="Judge model (should be different from the model that produced the responses when possible)")
    parser.add_argument("--max_trials", type=int, default=0)
    args = parser.parse_args()
    rescore_file(args.input, args.output, args.judge_model, args.max_trials)


if __name__ == "__main__":
    main()
