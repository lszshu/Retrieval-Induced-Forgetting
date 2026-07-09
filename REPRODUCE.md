# How to reproduce each headline number

This document maps every number reported in the paper to the JSON
file in `data/` that contains it (or the per-trial JSONs that
aggregate to it). Reviewers can verify any claim without re-running
GPU experiments.

The file `data/cross_model_summary.json` is the single aggregate
record; every per-trial JSON in the four `data/` subdirectories is
upstream of one or more entries there.

## Existence: the $+11.2$\,pp main effect on Qwen-2.5-7B

Paper claim: at the canonical position-balanced design ($N{=}150$,
$15$ worlds × $5$ seeds × $2$ orderings), Qwen-2.5-7B shows
$+11.2$\,pp RIF under LLM-as-judge scoring ($p < 10^{-6}$); under
string match the floor is $+4.2$\,pp ($p = 0.003$).

Verify with:

```python
import json
with open("data/existence/scaleup_Qwen2.5-7B-Instruct_T0.7_judged.json") as f:
    judged = json.load(f)

ctrl = [t["control"]["judge_score"] for t in judged]
exp  = [t["none"]["judge_score"]    for t in judged]

import statistics, math
mean_diff = statistics.mean(ctrl) - statistics.mean(exp)
print(f"Judge-scored RIF = {mean_diff*100:.1f} pp on {len(judged)} trials")
```

Expected output: `Judge-scored RIF = +11.2 pp on 150 trials`.

For the string-match floor, repeat with `t["control"]["score"]` /
`t["none"]["score"]` (no `judge_` prefix) on the unjudged file.

## Existence: the $5.9\times$ amplification at $72$B

Paper claim: $+24.9$\,pp at Qwen-2.5-72B (control $0.926$,
experimental $0.678$, $d = 1.56$, $p < 10^{-6}$).

Same recipe with `data/existence/scaleup_Qwen2.5-72B-Instruct_T0.7.json`.
The `_summary.json` file in the same directory contains a pre-computed
mean and standard error.

## Cure: the $92$–$110\%$ band

Paper claim: across six convergent measurements (two sample sizes,
two doses, two judge models), the explicit-cue recovery sits within
$[92, 110]\%$.

Each measurement is in `data/cross_model_summary.json::mitigation`;
the six rows correspond to the six experiments. To recompute from raw
trials:

```python
def recovery(trials, cure_key, score_key="judge_score"):
    ctrl = sum(t["control"][score_key] for t in trials) / len(trials)
    none = sum(t["none"][score_key]    for t in trials) / len(trials)
    cure = sum(t[cure_key][score_key]  for t in trials) / len(trials)
    return (cure - none) / (ctrl - none) * 100
```

Then call `recovery(trials, "explicit")` on each of the four cure
JSONs in `data/cure/` (string and judge variants). Cross-check
against `data/cross_model_summary.json::mitigation`.

## Cure scaling: $98\%$ at $72$B

Paper claim: at Qwen-2.5-72B the explicit cure recovers $98\%$.

```python
import json
with open("data/cure/mitigation_Qwen2.5-72B-Instruct_T0.7.json") as f:
    trials = json.load(f)
print(recovery(trials, "explicit"))  # expect ~98
```

## Cue-timing dissociation: the $103$\,pp gap at $72$B

Paper claim: same item-name list, post-hoc gives $98\%$ recovery at
$72$B; pre-hoc gives $-5\%$. Gap = $103$\,pp.

The post-hoc number is the cure recovery from the previous section.
The pre-hoc number is the recovery in
`data/timing/precue_Qwen2.5-72B-Instruct_T0.7.json` against the same
control mean. With the `recovery` function above:

```python
import json
with open("data/timing/precue_Qwen2.5-72B-Instruct_T0.7.json") as f:
    trials = json.load(f)
# In the precue files the keys are "control" / "experimental" / "precue"
print(recovery(trials, "precue"))
```

Expected: approximately $-5\%$. The $7$B counterpart in
`precue_Qwen2.5-7B-Instruct_T0.7_judged.json` gives approximately
$+44\%$ (the $56$\,pp gap at $7$B).

## Mechanism: the $0.42\times$ late-layer ratio

Paper claim: the explicit cure recovers $98\%$ of behavioural recall
while *lowering* late-layer (L15–L27) B-attention to $0.42\times$
baseline.

The per-trial per-layer attention is in
`data/mechanism/cure_attention_Qwen2.5-7B-Instruct.json`. Each trial
has three conditions (`control`, `none`, `explicit`) and each
condition has an attention vector keyed by layer index. The headline
ratio is the late-layer mean of `explicit / none`:

```python
import json, statistics
with open("data/mechanism/cure_attention_Qwen2.5-7B-Instruct.json") as f:
    data = json.load(f)

# late layers L15-L27 of Qwen-2.5-7B-Instruct (27 decoder layers,
# zero-indexed)
late = list(range(15, 27))

ratios = []
for trial in data:
    none_attn = [trial["none"]["b_attn_per_layer"][L] for L in late]
    expl_attn = [trial["explicit"]["b_attn_per_layer"][L] for L in late]
    if all(x > 0 for x in none_attn):
        ratios.append(statistics.mean(
            e / n for e, n in zip(expl_attn, none_attn)
        ))

print(f"explicit/none in L15-L27, mean over {len(ratios)} trials = "
      f"{statistics.mean(ratios):.2f}")
```

Expected: approximately $0.42$.

## Mechanism: the $-21\%$ knockout

Paper claim: zeroing the A-elaboration positions in the phase-3
attention mask yields $-21\%$ recovery, running counter to the
"remove the competitor" account that predicts $\sim$$100\%$.

```python
import json
with open("data/mechanism/knockout_qwen7b.json") as f:
    trials = json.load(f)

ctrl  = sum(t["control"]["score"]    for t in trials) / len(trials)
exp_  = sum(t["experimental"]["score"]  for t in trials) / len(trials)
mask  = sum(t["masked_exp"]["score"] for t in trials) / len(trials)

print(f"control      mean = {ctrl:.3f}")
print(f"experimental mean = {exp_:.3f}")
print(f"masked_exp   mean = {mask:.3f}")
print(f"recovery     = {(mask - exp_) / (ctrl - exp_) * 100:.0f}%")
```

Expected: $-21\%$ ($p \approx 0.095$ vs.\ experimental).

## Cross-architecture: $+11.2$ / $+1.9$ / $-6.5$\,pp

Paper claim: Qwen-2.5-7B suppresses ($+11.2$\,pp), Mistral-7B is
near-null ($+1.9$\,pp), Llama-3.1-8B facilitates ($-6.5$\,pp). Each
at matched dose, $N{=}150$.

The three numbers correspond to the three families in
`data/cross_model_summary.json::scaleup`. Per-family raw trials are
in `data/existence/scaleup_<MODEL>_T0.7.json`.

## End-to-end smoke test on a single workstation

Without GPU access, the figures can be regenerated from the released
JSONs:

```bash
PYTHONPATH=code python code/cross_model_figures.py \
    --summary data/cross_model_summary.json \
    --out figures/
```

This produces `figures/cross_main.pdf`, `figures/scaling_quad.pdf`,
`figures/explicit_forest.pdf`, etc. Compare the regenerated outputs
to the committed PDFs to confirm bit-equivalent figure generation.
