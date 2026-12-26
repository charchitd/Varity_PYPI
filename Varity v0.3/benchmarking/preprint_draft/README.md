# Varity Preprint Draft — Cross-Model Hallucination Benchmark Report

This folder contains a first-draft technical report combining two separate Varity
benchmark studies into one narrated document, with figures regenerated directly from
committed result data (no hand-drawn or invented numbers).

**Status: draft / preliminary. Not peer reviewed. Not yet published anywhere.**

## Contents

| File | What it is |
|---|---|
| [`DRAFT.md`](DRAFT.md) | The full draft: abstract, system architecture, both benchmark studies (narrated, with tables and honest limitations), discussion, references, and pseudocode appendix. |
| `make_figures.py` | Regenerates every figure in `DRAFT.md` from the underlying result files. Deterministic — no API calls, no randomness beyond what's already baked into the committed result data. |
| `figures/*.png` | The 6 generated figures (architecture + workflow diagrams, chunking-study charts, cross-model stability charts). |

## What's in the report

1. **Study A — Chunking ablation** (`gpt-4o-mini` only): does chunking a long document
   before claim decomposition improve recall/F1? Includes the methodology pitfall this
   study surfaced (LLM self-reported character spans are unreliable as a ground-truth
   matching key) as a separately citable, generalizable finding.
2. **Study B — Cross-model verification stability** (`gpt-4o-mini`, `Qwen3.6-35B`,
   `Llama-3.3-70B`): does the length-dependent false-flag problem and recursive
   self-verification stability (the mechanism behind Varity's VSS metric) hold up across
   different model families, or is it specific to one provider?

Both studies are reported with their original preregistration, sample-size, and confound
caveats intact — see `DRAFT.md` §4–5 and §7 for exactly what would still need to happen
before either result is strong enough to cite without qualification.

## Regenerating the figures

```bash
cd benchmarking/preprint_draft
python make_figures.py
```

Reads from (relative paths, already committed in this repo):
- `../longdoc_chunking_results/largescale_batched_results.jsonl`
- `../benchmark_v0.3/results/analysis_v03.json`

No API keys or network access required — this only re-plots already-collected data.

## Relationship to other benchmark docs in this repo

- [`../longdoc_chunking_results/PUBLISHABLE_RESULTS.md`](../longdoc_chunking_results/PUBLISHABLE_RESULTS.md) —
  the source write-up for Study A, plus the §10 cross-model addendum this draft expands into
  full narrative form.
- [`../benchmark_v0.3/preregistration.md`](../benchmark_v0.3/preregistration.md) — the
  preregistered design for Study B, committed before any v0.3 API call.
- [`../../README.md`](../../README.md) — the package's main README; its benchmark section
  currently reflects only Study A. See `DRAFT.md` §1.3 and the top-level README's own
  "Honest limitations" note for the state of that gap.
