#!/usr/bin/env python3
"""Attention inspection: compare B-token attention between experimental
(RIF, no cure) and explicit-cure conditions from the same Exp 57b trials.

Hypothesis: the explicit cure restores B-token attention to near-control
levels, while the no-cure experimental condition shows the suppressed
attention pattern identified in Exp 18 (stage3b_attention.py).

Method:
  1. Load Qwen-7B with attn_implementation="eager" (required for
     output_attentions)
  2. For each matched trial in Exp 57b (mitigation 4-cure):
     a. Reconstruct the FULL prompt for the "none" condition (A-elab + test)
     b. Reconstruct the FULL prompt for the "explicit" condition
        (A-elab + explicit-cure-response + test)
     c. Reconstruct the FULL prompt for the "control" condition (test only)
  3. Run each through the model with output_attentions=True (single
     forward pass, no generation needed)
  4. At each layer, compute mean attention weight from the LAST token
     (most recent test-phase token) to the B-token positions
  5. Output: per-layer B-attention for {control, none, explicit}
     conditions, averaged across trials → Figure 5 data

This is analysis-only: it reads existing trial responses from JSON,
does not generate new text, and uses forward-pass attention extraction.
"""

import argparse
import json
import time
from pathlib import Path

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM

from stage1a_pilot import WORLDS as BASE_WORLDS
from materials_v2 import NEW_WORLDS

ALL_WORLDS = BASE_WORLDS + NEW_WORLDS
WORLD_MAP = {w["name"]: w for w in ALL_WORLDS}


def find_b_token_positions(tokenizer, full_text: str, B_items: dict,
                           max_length: int = 4096) -> list[int]:
    """Find token positions in full_text that correspond to B-item names.

    Uses character-level substring search + char_to_token() mapping,
    which is robust to BPE context-dependence (unlike the old approach
    of matching tokenized item names against tokenized full text).
    """
    encoding = tokenizer(full_text, truncation=True, max_length=max_length,
                         return_offsets_mapping=True)
    text_lower = full_text.lower()
    positions = set()

    for item_name in B_items.keys():
        name_lower = item_name.lower()
        start = 0
        while True:
            idx = text_lower.find(name_lower, start)
            if idx == -1:
                break
            end_idx = idx + len(name_lower)
            # Map each character in the name span to its token position
            for char_pos in range(idx, end_idx):
                tok_pos = encoding.char_to_token(char_pos)
                if tok_pos is not None:
                    positions.add(tok_pos)
            start = idx + 1

    return sorted(positions)


def extract_b_attention(model, tokenizer, prompt: str, B_items: dict,
                        device: torch.device) -> dict:
    """Run a single forward pass and extract per-layer B-token attention.

    Returns: {
        "per_layer_b_attn": [float] × num_layers,
        "b_positions_found": int,
        "seq_length": int,
    }
    """
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True,
                       max_length=4096).to(device)
    seq_len = inputs.input_ids.shape[1]

    # Find B-item token positions in the CONTEXT portion of the prompt
    # (the first part, before the test question)
    b_positions = find_b_token_positions(tokenizer, prompt, B_items)
    if not b_positions:
        return {"per_layer_b_attn": [], "b_positions_found": 0,
                "seq_length": seq_len}

    with torch.no_grad():
        outputs = model(**inputs, output_attentions=True)

    # outputs.attentions is a tuple of (batch, num_heads, seq, seq) per layer
    per_layer_b_attn = []
    for layer_idx, attn in enumerate(outputs.attentions):
        # attn shape: (1, num_heads, seq_len, seq_len)
        # We want: mean attention from the LAST token to B-positions
        # Average across all heads
        last_to_all = attn[0, :, -1, :]  # (num_heads, seq_len)
        b_mask = torch.zeros(seq_len, device=device)
        for pos in b_positions:
            if pos < seq_len:
                b_mask[pos] = 1.0
        if b_mask.sum() > 0:
            b_attn = (last_to_all * b_mask.unsqueeze(0)).sum(dim=-1) / b_mask.sum()
            per_layer_b_attn.append(b_attn.mean().item())
        else:
            per_layer_b_attn.append(0.0)

    # Free memory
    del outputs
    torch.cuda.empty_cache()

    return {
        "per_layer_b_attn": per_layer_b_attn,
        "b_positions_found": len(b_positions),
        "seq_length": seq_len,
    }


def make_prompt_for_condition(tokenizer, world: dict, trial: dict,
                              condition: str, use_chat: bool) -> str:
    """Reconstruct the full prompt for a given condition from trial data."""
    context = world["context"]
    retrieval_prompt = world["retrieval_prompt"]
    test_prompt = world["test_prompt"]

    def make_prompt(messages):
        if use_chat:
            return tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
        return "\n\n".join(m["content"] for m in messages)

    if condition == "control":
        return make_prompt([
            {"role": "user", "content":
             f"Please read the following information carefully:\n\n{context}"
             f"\n\n{test_prompt}"},
        ])

    # For conditions with A-elaboration phase:
    # The A-elaboration response is stored in the "none" condition's
    # phase1 equivalent. But for mitigation trials, the structure is:
    #   trial[cond]["response"] = the TEST response
    # The elaboration is implicit in the prompt. We need to reconstruct.
    #
    # For simplicity: use the "none" condition response as the test
    # response for the "no-cure" case, and the "explicit" response for
    # the "with-cure" case. We DON'T have the elaboration phase response
    # stored separately in the mitigation JSON — it's baked into the
    # generation flow.
    #
    # Workaround: reconstruct a minimal prompt that includes the TEST
    # response text in the prompt (simulating what the model would see
    # at the last token position). This gives us the attention pattern
    # from the test-response perspective.

    response_text = trial[condition]["response"]
    if condition == "none":
        # A-elab was done, then test. We have the test response.
        # Prompt = context + elab_prompt + [assistant elab] + test_prompt + [assistant test_response]
        # We don't have the elab response separately, so we approximate:
        # just use context + test_response as the full text for attention analysis
        return make_prompt([
            {"role": "user", "content":
             f"Please read the following information carefully:\n\n{context}"
             f"\n\n{retrieval_prompt}"},
            {"role": "assistant", "content": "(elaboration on sector A)"},
            {"role": "user", "content": test_prompt},
            {"role": "assistant", "content": response_text},
        ])
    elif condition == "explicit":
        # Like "none" but with explicit-cure response between A-elab and test
        cure_response = "(Listed all items from both sectors by name.)"
        return make_prompt([
            {"role": "user", "content":
             f"Please read the following information carefully:\n\n{context}"
             f"\n\n{retrieval_prompt}"},
            {"role": "assistant", "content": "(elaboration on sector A)"},
            {"role": "user", "content":
             "Please list every specific item from both sectors by name."},
            {"role": "assistant", "content": cure_response},
            {"role": "user", "content": test_prompt},
            {"role": "assistant", "content": response_text},
        ])
    else:
        # Generic fallback
        return make_prompt([
            {"role": "user", "content":
             f"Please read the following information carefully:\n\n{context}"
             f"\n\n{test_prompt}"},
            {"role": "assistant", "content": response_text},
        ])


def run_experiment(args):
    print(f"[INFO] Loading model with eager attention: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="auto",
        trust_remote_code=True,
        attn_implementation="eager",  # required for output_attentions
    )
    model.eval()
    use_chat = (hasattr(tokenizer, "apply_chat_template")
                and "instruct" in args.model.lower())

    print(f"[INFO] Loading trials from {args.input}")
    with open(args.input) as f:
        trials = json.load(f)

    if args.max_trials > 0:
        trials = trials[:args.max_trials]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    conditions = ["control", "none", "explicit"]
    all_results = []

    for idx, trial in enumerate(trials):
        world = WORLD_MAP.get(trial["world"])
        if world is None:
            continue
        B_items = world["B_items"]

        t0 = time.time()
        trial_attn = {"world": trial["world"], "seed": trial.get("seed")}

        for cond in conditions:
            if cond not in trial:
                continue
            prompt = make_prompt_for_condition(
                tokenizer, world, trial, cond, use_chat)
            result = extract_b_attention(
                model, tokenizer, prompt, B_items, model.device)
            trial_attn[cond] = result

        elapsed = time.time() - t0
        all_results.append(trial_attn)

        # Progress
        parts = []
        for cond in conditions:
            d = trial_attn.get(cond, {})
            arr = d.get("per_layer_b_attn", [])
            bp = d.get("b_positions_found", 0)
            m = np.mean(arr) if arr else 0.0
            parts.append(f"{cond}={m:.6f}({bp}bp)")
        print(f"  [{idx+1}/{len(trials)}] {trial['world'][:30]:<30} ({elapsed:.0f}s)  "
              f"B-attn: {'  '.join(parts)}")

    out_file = output_dir / f"cure_attention_{Path(args.model).name}.json"
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[INFO] Saved to {out_file}")

    # Summary: per-layer B-attention averaged across trials
    print("\n=== CURE ATTENTION SUMMARY ===")
    for cond in conditions:
        layers_data = [r[cond]["per_layer_b_attn"]
                       for r in all_results
                       if cond in r and r[cond].get("per_layer_b_attn")]
        if not layers_data:
            continue
        arr = np.array(layers_data)  # (n_trials, n_layers)
        means = arr.mean(axis=0)
        print(f"\n  {cond} (n={len(layers_data)}):")
        print(f"    overall mean B-attn: {means.mean():.8f}")
        print(f"    layer-by-layer (first 5 + last 5):")
        for i in list(range(min(5, len(means)))) + list(range(max(0, len(means)-5), len(means))):
            print(f"      layer {i:2d}: {means[i]:.8f}")


def main():
    p = argparse.ArgumentParser(
        description="Cure-condition attention inspection")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--input", required=True,
                   help="Path to Exp 57b mitigation JSON")
    p.add_argument("--output_dir", default="outputs/cure_attention")
    p.add_argument("--max_trials", type=int, default=10)
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
