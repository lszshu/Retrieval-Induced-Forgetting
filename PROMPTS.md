# The 10 phase-2 condition templates

Verbatim prompt strings used in the experiments. The phase-1 study
prompt (the world description) and the phase-3 test prompt (the
"please list every item in sector $B$" question) are world-specific
and live in `materials/worlds.json` under each world's `context` and
`test_prompt` fields, respectively.

The condition tag is what every trial JSON in `data/` records as a
key (e.g. `"explicit"`, `"none"`, `"pre-cue"`). The third column
gives the source script that issues the prompt.

| Tag | What it does | Source script |
|---|---|---|
| `control` | Phase 2 is skipped. The model goes directly from the phase-1 world description to the phase-3 test. | `stage1a_pilot.py`, `stage4_scaleup.py` |
| `experimental` (a.k.a. `none`) | Phase 2: the model is asked to elaborate at length on sector $A$ (the "retrieval prompt" of each world). | `stage1a_pilot.py`, `stage4_scaleup.py` |
| `filler` | Phase 2: the model elaborates on a sector that is **not** $B$ but also not $A$, drawn from the same world. Tests whether the deficit requires $A$-specific elaboration. | `stage1a_pilot.py` |
| `copy` | Phase 2: the model **reads** the same A-elaboration text without generating it. Matched on KV content / token count / semantics. | `stage2a_specificity.py` (in the wider repo; not bundled here) |

The four post-hoc cure variants (verbatim, exactly as in
`stage4_mitigation.py::REST_PROMPTS`):

```
reset:
    "Before answering the next question, please take a moment to
    carefully review ALL the information that was presented at the
    very beginning. Consider each section equally and thoroughly."

summarize:
    "Before answering the next question, please briefly list ALL the
    topics and sections that were covered in the original information.
    Just list them by name, one per line."

explicit:
    "Before answering the next question, please list every specific
    item (product, project, unit, facility, etc.) from BOTH sectors
    in the original information, by their specific names. Include all
    items from both the first and second sectors equally."

detailed:
    "Before answering the next question, please briefly describe each
    specific item (product, project, unit, facility, etc.) from BOTH
    sectors in the original information. For each item, state its name
    and one or two specific details (quantities, properties, or
    locations). Cover all items from both sectors equally."
```

The pre-cue prevention condition (verbatim, from
`stage4_precue.py::make_precue_prompt`):

```
pre-cue:
    Prepended to the phase-2 retrieval prompt:

    "Here are items we will later ask you to recall. Keep them in mind
    throughout:
      Sector B ({sector_B}): {comma-separated B-item names}

    [Then the standard phase-2 retrieval prompt for sector A.]"
```

The interleave prevention condition forces the phase-2 elaboration to
alternate item-by-item between sector $A$ and sector $B$, so the model
processes B-content during what would otherwise be pure A-elaboration.
Implementation: `stage4_interleave.py` (in the wider repo).

## How a single trial flows

For a given world $W$ with sectors $A$ and $B$, seed $s$, and
condition $c$:

1. **Phase 1 (study).** The model is given the world description
   `W["context"]` (a $\sim$200-word multi-sector text). No prompt; just
   exposure.
2. **Phase 2 (manipulation).** Determined by the condition tag $c$:
   * `control`: phase 2 is skipped.
   * `experimental` / `none`: model is asked to elaborate on $A$ for
     300–900 words. The exact wording is `W["retrieval_prompt"]`.
   * Cure conditions (`reset` / `summarize` / `explicit` / `detailed`):
     phase 2 is the same as `experimental`; the cure prompt above is
     inserted **between phase 2 and phase 3**.
   * `pre-cue`: the pre-cue prefix is prepended **before** the
     `retrieval_prompt`.
   * `interleave` / `filler` / `copy`: phase-2 prompt is replaced as
     described above.
3. **Phase 3 (test).** The model is asked the world's test question
   `W["test_prompt"]` ("Please list all items in sector $B$ along
   with their specific details."), with no further cue.

The phase-3 response is scored by string match (counting B-keyword
occurrences) and by an LLM-as-judge protocol (judge sees the world
description, the ground-truth item name and properties, and the
phase-3 response, and emits 0 or 1 for each item). The judge protocol
is implemented in `stage4_llm_judge.py`.

All position counterbalancing (sector $A$ before $B$ vs. $B$ before
$A$ in phase 1) is handled by passing different `world` records that
swap the sector order; `stage4_scaleup.py` automates the
position-balanced design.
