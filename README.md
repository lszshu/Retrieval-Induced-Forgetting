# Retrieval-Induced Forgetting in LLMs — code + data + materials

Release accompanying a workshop paper on retrieval-induced
forgetting (RIF) in instruction-tuned large language models. This
repository lets a reviewer (i) inspect every prompt and stimulus the
paper uses, (ii) re-run any experiment from the paper, and (iii)
re-derive every number reported in the paper from the released raw
trial JSONs.

Author: Shuzhen Li.

## What's here

```
release/
├── README.md             # this file
├── PROMPTS.md            # the 10 phase-2 condition templates verbatim
├── REPRODUCE.md          # which file to read for each paper number
├── pyproject.toml        # Python dependency spec
├── uv.lock               # locked dependencies (uv)
├── reference.bib         # paper bibliography
├── materials/
│   └── worlds.json       # 15 fictional multi-sector worlds (the trial materials)
├── code/
│   ├── materials_v2.py        # the 10 expanded worlds, in Python
│   ├── stage1a_pilot.py       # 3-phase paradigm runner (the 5 original worlds + protocol)
│   ├── stage4_scaleup.py      # publication-grade N=150 main-effect runner
│   ├── stage4_mitigation.py   # 4-cure (reset / summarize / explicit / detailed) runner
│   ├── stage4_precue.py       # pre-cue (timing dissociation) runner
│   ├── stage4_llm_judge.py    # LLM-as-judge rescorer (primary scoring track)
│   ├── stage4_mitigation_judge.py  # judge wrapper for cure data
│   ├── stage_cure_attention.py # per-layer attention extraction (mechanism)
│   ├── stage_knockout.py      # attention-mask knockout (mechanism)
│   └── cross_model_figures.py # figure regeneration script
├── data/
│   ├── cross_model_summary.json   # paper's headline numbers, aggregated
│   ├── existence/                 # N=150 main effect, four families
│   ├── cure/                      # 4-cure mitigation, 7B (n=30) + 72B
│   ├── timing/                    # post-cue vs pre-cue, 7B (n=60) + 72B
│   └── mechanism/                 # cure-attention + attention-mask knockout
└── figures/                # all paper figures (PDF + PNG, both formats)
```

Total size: roughly 2.5 MB (mostly per-trial JSONs); no model weights.

## Quick orientation for a reviewer

* The **headline cue-timing dissociation** (post-cue $98\%$ vs.\ pre-cue
  $-5\%$ at $72$B; $103$\,pp gap with content held fixed) is computable
  from `data/timing/precue_Qwen2.5-72B-Instruct_T0.7.json` against
  `data/cure/mitigation_Qwen2.5-72B-Instruct_T0.7.json`. See `REPRODUCE.md`.
* The **bypass-not-restore mechanism** (cure lowers late-layer attention
  to $0.42\times$ baseline while recovering $98\%$ of recall) is from
  `data/mechanism/cure_attention_Qwen2.5-7B-Instruct.json`. See
  `REPRODUCE.md`.
* The **knockout falsification** ($-21\%$ recovery from attention-mask
  intervention, running counter to "remove the competitor") is from
  `data/mechanism/knockout_qwen7b.json`.

## Re-running an experiment

The experiments use HuggingFace `transformers` and run on a single GPU
(7B models on $\geq$24 GB; 72B with `bf16` and 2-GPU sharding). The
environment is pinned in `uv.lock`; recreate with:

```bash
uv sync --frozen   # ~10 seconds after first download
```

Then, e.g., to re-run the canonical $N{=}150$ scaleup measurement on
Qwen-2.5-7B-Instruct:

```bash
PYTHONPATH=code python code/stage4_scaleup.py \
    --model Qwen/Qwen2.5-7B-Instruct --n 150 --temperature 0.7
```

Each script writes per-trial JSONs to `outputs/<stage>/<model>_T<temp>.json`
in its working directory. The format matches the JSONs in `data/`.

## Models

The paper studies four off-the-shelf instruction-tuned models, all
released by their authors and accessed via HuggingFace:

* `Qwen/Qwen2.5-7B-Instruct` (primary)
* `Qwen/Qwen2.5-72B-Instruct` (scale)
* `Mistral-7B-Instruct-v0.3`
* `meta-llama/Llama-3.1-8B-Instruct` (gated, standard licence)

No fine-tuning, no continued pre-training; inference only.

## Materials

The 15 multi-sector worlds in `materials/worlds.json` were invented for
this paper. Each world is a self-contained $\sim$200-word context
listing 4–6 sectors, each populated by 3–4 named items with brief
property descriptions. Item names were constructed to have no
pre-training-corpus matches — a phase-3 recall measurement therefore
isolates in-context retrieval from parametric-knowledge contamination.
The 10 phase-2 condition templates (control / experimental / filler /
copy / reset / summarize / explicit / detailed / pre-cue / interleave)
are reproduced verbatim in `PROMPTS.md`.

## Licence and reuse

Released under CC-BY 4.0 for the materials and results, and the
corresponding open-source licenses inherited from the upstream Python
packages listed in `uv.lock`.

## Sample questions a reviewer might want to verify

* "Is the $+11.2$\,pp main effect robust to scoring track?" — see
  `data/existence/scaleup_Qwen2.5-7B-Instruct_T0.7_judged.json` and
  the matching unjudged file; both agree on the rank order.
* "Are the $92$–$110\%$ explicit-cue recoveries from independent
  experiments?" — six entries in
  `data/cross_model_summary.json::mitigation` come from two sample
  sizes ($N{=}15, 30$), two doses ($\sim$200w, $\sim$500w), and two
  judge models (Mistral, Qwen). All in-band.
* "Is the bypass-not-restore mechanism a small-N fluke?" — every
  per-trial attention vector is in
  `data/mechanism/cure_attention_Qwen2.5-7B-Instruct.json`. The 0.42×
  late-layer ratio is the per-trial paired mean; the per-layer
  histograms are also computable from the same file.

For the bibliography of cited prior work, see `reference.bib`.
