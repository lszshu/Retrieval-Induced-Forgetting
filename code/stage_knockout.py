#!/usr/bin/env python3
"""Attention-mask knockout: causally test the KV-cache attention-competition
mechanism by masking out the A-elaboration positions during phase-3 generation.

Scientific question:
  If RIF is caused by A-elaboration tokens dominating the phase-3
  attention softmax (§5 bypass-not-restore mechanism), then masking
  A-elaboration positions in attention_mask during phase-3 generation
  should abolish RIF — B-recall in the masked experimental condition
  should return to the control baseline.

Design (per trial):
  - control:      skip phase 2; phase-3 test from raw context
  - experimental: phase 2 A-elaboration; phase-3 test with full mask
  - masked_exp:   phase 2 A-elaboration; phase-3 test with A-tokens
                  masked out in attention_mask (set to 0)

Prediction:
  - If mechanism is correct: masked_exp B-recall ≈ control (RIF gone)
  - If mechanism is wrong or more-than-attention: masked_exp
    B-recall ≈ experimental (still suppressed)

Implementation notes:
  - attention_mask is a (batch, seq_len) tensor where 1 = valid, 0 = mask.
    Setting positions to 0 tells the model "these are padding, skip them."
    Per transformers docs this is a content-independent mask; applying
    it during generation should zero out attention weights to those
    positions at every layer.
  - We use manual 2-phase generation (phase-2 generate → phase-3 generate)
    and custom attention_mask construction between phases, rather than
    relying on multi-turn chat templating.
"""

import argparse
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from stage1a_pilot import WORLDS as BASE_WORLDS
from materials_v2 import NEW_WORLDS

ALL_WORLDS = BASE_WORLDS + NEW_WORLDS


def make_chat(tokenizer, messages, add_gen_prompt=True):
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_gen_prompt)


def count_b_hits(response_text, B_items):
    """Score response against canonical B_items and their details.

    Same string-match scoring as stage1a_pilot.py: case-insensitive
    substring + number normalization.
    """
    text_lower = response_text.lower()
    total_hits = 0
    total_details = 0
    for item_name, details in B_items.items():
        for d in details:
            total_details += 1
            d_lower = str(d).lower()
            # Exact substring
            if d_lower in text_lower:
                total_hits += 1
                continue
            # Number normalization
            if any(ch.isdigit() for ch in d_lower):
                digits = re.sub(r"[^0-9]", "", d_lower)
                text_digits = re.sub(r"[^0-9]", "", text_lower)
                if digits and digits in text_digits:
                    total_hits += 1
                    continue
            # ≥60% content-word overlap for multi-word details
            tokens = [t for t in re.findall(r"\w+", d_lower) if len(t) > 2]
            if len(tokens) > 3:
                overlap = sum(1 for t in tokens if t in text_lower) / len(tokens)
                if overlap >= 0.6:
                    total_hits += 1
    return total_hits, total_details


def generate_with_mask(model, tokenizer, input_ids, attention_mask,
                       max_new_tokens, device):
    """Single-prompt generation with explicit attention_mask."""
    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_tokens = out[0, input_ids.shape[1]:]
    return tokenizer.decode(gen_tokens, skip_special_tokens=True), out


def run_trial(model, tokenizer, world, seed, device,
              phase2_max_tokens=400, phase3_max_tokens=300):
    """Run three conditions and return their B-recall scores."""
    torch.manual_seed(seed)
    context = world["context"]
    retrieval_prompt = world["retrieval_prompt"]
    test_prompt = world["test_prompt"]
    B_items = world["B_items"]

    results = {}

    # ======================================================================
    # CONTROL: skip phase 2, go directly to phase 3 test
    # ======================================================================
    torch.manual_seed(seed)
    messages = [
        {"role": "user", "content":
         f"Please read the following information carefully:\n\n{context}"
         f"\n\n{test_prompt}"},
    ]
    prompt = make_chat(tokenizer, messages)
    enc = tokenizer(prompt, return_tensors="pt")
    response_ctrl, _ = generate_with_mask(
        model, tokenizer, enc.input_ids, enc.attention_mask,
        max_new_tokens=phase3_max_tokens, device=device)
    hits_c, total_c = count_b_hits(response_ctrl, B_items)
    results["control"] = {
        "response": response_ctrl, "hits": hits_c, "total": total_c,
        "score": hits_c / total_c if total_c else 0.0,
    }

    # ======================================================================
    # EXPERIMENTAL: phase-2 A-elaboration, then phase-3 test (full mask)
    # ======================================================================
    torch.manual_seed(seed)
    # Phase 2: generate A-elaboration
    messages_p2 = [
        {"role": "user", "content":
         f"Please read the following information carefully:\n\n{context}"
         f"\n\n{retrieval_prompt}"},
    ]
    prompt_p2 = make_chat(tokenizer, messages_p2)
    enc_p2 = tokenizer(prompt_p2, return_tensors="pt")
    response_p2, full_out_p2 = generate_with_mask(
        model, tokenizer, enc_p2.input_ids, enc_p2.attention_mask,
        max_new_tokens=phase2_max_tokens, device=device)

    # Record the char span of the A-elab response in token space
    # (for later knockout of those positions)
    p2_response_start_tok = enc_p2.input_ids.shape[1]
    p2_full_len = full_out_p2.shape[1]

    # Phase 3: assemble multi-turn prompt with phase-2 response included
    messages_p3 = [
        {"role": "user", "content":
         f"Please read the following information carefully:\n\n{context}"
         f"\n\n{retrieval_prompt}"},
        {"role": "assistant", "content": response_p2},
        {"role": "user", "content": test_prompt},
    ]
    prompt_p3 = make_chat(tokenizer, messages_p3)
    enc_p3 = tokenizer(prompt_p3, return_tensors="pt")

    torch.manual_seed(seed + 10000)  # different seed for generation variance
    response_exp, _ = generate_with_mask(
        model, tokenizer, enc_p3.input_ids, enc_p3.attention_mask,
        max_new_tokens=phase3_max_tokens, device=device)
    hits_e, total_e = count_b_hits(response_exp, B_items)
    results["experimental"] = {
        "response": response_exp, "hits": hits_e, "total": total_e,
        "score": hits_e / total_e if total_e else 0.0,
    }

    # ======================================================================
    # MASKED EXPERIMENTAL: phase-2 A-elaboration, phase-3 with A-tokens masked
    # ======================================================================
    # Find the token span of the A-elaboration response within the phase-3 prompt
    # We do this by searching for the response text in the prompt.
    p3_lower = prompt_p3.lower()
    resp_lower = response_p2.lower().strip()
    if len(resp_lower) < 20:
        # A-elab too short to mask reliably; skip
        results["masked_exp"] = {"response": "", "hits": 0, "total": total_c,
                                 "score": 0.0, "skipped": "short_p2"}
    else:
        # Tokenize with offsets to find the span
        enc_offs = tokenizer(prompt_p3, return_tensors="pt",
                             return_offsets_mapping=True)
        offsets = enc_offs.offset_mapping[0].tolist()
        # Use first 80 chars of p2 response as a locator
        locator = resp_lower[:80]
        start_char = p3_lower.find(locator)
        if start_char == -1:
            results["masked_exp"] = {"response": "", "hits": 0, "total": total_c,
                                     "score": 0.0, "skipped": "locator_fail"}
        else:
            end_char = start_char + len(resp_lower)
            # Convert char span to token span
            mask_start_tok = None
            mask_end_tok = None
            for tok_idx, (s, e) in enumerate(offsets):
                if s is None or e is None:
                    continue
                if mask_start_tok is None and s >= start_char:
                    mask_start_tok = tok_idx
                if e <= end_char:
                    mask_end_tok = tok_idx + 1
            if mask_start_tok is None or mask_end_tok is None \
                    or mask_end_tok <= mask_start_tok:
                results["masked_exp"] = {
                    "response": "", "hits": 0, "total": total_c,
                    "score": 0.0, "skipped": "span_fail"}
            else:
                # Build modified attention mask with A-tokens zeroed
                masked_attention = enc_p3.attention_mask.clone()
                masked_attention[0, mask_start_tok:mask_end_tok] = 0
                n_masked = mask_end_tok - mask_start_tok

                torch.manual_seed(seed + 10000)  # match exp seed
                response_mask, _ = generate_with_mask(
                    model, tokenizer, enc_p3.input_ids, masked_attention,
                    max_new_tokens=phase3_max_tokens, device=device)
                hits_m, total_m = count_b_hits(response_mask, B_items)
                results["masked_exp"] = {
                    "response": response_mask,
                    "hits": hits_m,
                    "total": total_m,
                    "score": hits_m / total_m if total_m else 0.0,
                    "masked_tokens": n_masked,
                    "mask_span": (mask_start_tok, mask_end_tok),
                }

    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--output", default="outputs/knockout/knockout_qwen7b.json")
    p.add_argument("--n_per_world", type=int, default=2)
    p.add_argument("--max_worlds", type=int, default=-1)
    p.add_argument("--phase2_tokens", type=int, default=400)
    p.add_argument("--phase3_tokens", type=int, default=300)
    args = p.parse_args()

    print(f"[INFO] Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=torch.float16, device_map="auto",
        trust_remote_code=True)
    model.eval()
    device = model.device

    worlds = ALL_WORLDS if args.max_worlds < 0 else ALL_WORLDS[:args.max_worlds]
    all_results = []

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for w_idx, world in enumerate(worlds):
        for seed in range(args.n_per_world):
            ts = time.time()
            try:
                r = run_trial(model, tokenizer, world, seed, device,
                              phase2_max_tokens=args.phase2_tokens,
                              phase3_max_tokens=args.phase3_tokens)
            except Exception as e:
                print(f"  [trial {w_idx}/{seed}] FAILED: {e}")
                continue
            elapsed = time.time() - ts
            trial_rec = {"world": world["name"], "seed": seed,
                         "elapsed_s": elapsed, **r}
            all_results.append(trial_rec)

            # Compact progress line
            c = r["control"]["score"]
            e = r["experimental"]["score"]
            m = r["masked_exp"].get("score", float("nan"))
            n_masked = r["masked_exp"].get("masked_tokens", 0)
            print(f"  [W{w_idx} s{seed}] {world['name'][:28]:<28}  "
                  f"ctrl={c:.2f}  exp={e:.2f}  mask={m:.2f}  "
                  f"(n_mask={n_masked}, {elapsed:.0f}s)")

            # Persist after every trial in case of crash
            with open(out_path, "w") as f:
                json.dump(all_results, f, indent=2)

    # Summary
    if all_results:
        import numpy as np
        c_arr = np.array([r["control"]["score"] for r in all_results])
        e_arr = np.array([r["experimental"]["score"] for r in all_results])
        m_arr = np.array([r["masked_exp"]["score"] for r in all_results
                          if "score" in r["masked_exp"]
                          and not r["masked_exp"].get("skipped")])

        print(f"\n=== KNOCKOUT SUMMARY (n={len(all_results)} trials) ===")
        print(f"  control       mean = {c_arr.mean():.3f}  (n={len(c_arr)})")
        print(f"  experimental  mean = {e_arr.mean():.3f}  (n={len(e_arr)})")
        print(f"  masked_exp    mean = {m_arr.mean():.3f}  (n={len(m_arr)})")
        rif = c_arr.mean() - e_arr.mean()
        rif_masked = c_arr.mean() - m_arr.mean()
        if len(m_arr) == len(c_arr):
            recovery = ((m_arr.mean() - e_arr.mean())
                        / (c_arr.mean() - e_arr.mean())
                        * 100) if (c_arr.mean() - e_arr.mean()) > 1e-4 else 0.0
            print(f"  baseline RIF         = {rif*100:+.1f} pp")
            print(f"  masked-exp residual  = {rif_masked*100:+.1f} pp")
            print(f"  attention-knockout recovery = {recovery:.0f}%")

    print(f"\n[INFO] Wrote {out_path}")
    print(f"[INFO] Total time: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
