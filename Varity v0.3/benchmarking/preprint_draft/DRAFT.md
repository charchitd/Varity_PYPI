# Varity: Recursive Self-Checking and Cross-Model Verdict Stability for LLM Hallucination Reduction

**Status: first draft / preliminary report — not peer reviewed.** All numbers in this
document are reproduced from committed benchmark artifacts (`benchmark_v0.3/results/analysis_v03.json`,
`longdoc_chunking_results/largescale_batched_results.jsonl`, and their accompanying
`PUBLISHABLE_RESULTS.md` write-up). Figures are regenerated directly from that data by
`make_figures.py` in this directory — nothing here is hand-drawn or invented.

---

## Abstract

Large language models hallucinate, and asking the same model to check its own output is an
appealing but unvalidated mitigation. Varity is a bring-your-own-key Python library that
decomposes an LLM response into atomic claims, recursively re-verifies each claim at
increasing depth, cross-checks with a second provider, and aggregates the result into a
Verdict Stability Score (VSS) — the central hypothesis being that a claim whose verdict
*flips* across repeated or recursive checks is more likely to be a hallucination than one
whose verdict is stable. We report two internal benchmark studies run against this
pipeline. Study A (n=40 and n=80 real multi-domain documents, 647 and 1253 ground-truth
units) shows that chunking long documents before claim decomposition — rather than
decomposing the whole document at once under a single claim cap — roughly doubles recall
and F1 without a precision cost (F1: 0.270→0.409 at n=40, 0.245→0.385 at n=80; McNemar
p=0.0063 and p=0.0004), and that this result initially appeared to go the *other way* under
a naive span-matching evaluation method, which we show is itself an unreliable evaluation
choice. Study B tests whether Varity's core verification mechanics — length-dependent
false-flagging and recursive verdict stability — are specific to one model, across
`gpt-4o-mini`, `Qwen3.6-35B`, and `Llama-3.3-70B`. All three models show a statistically
supported rise in false-flagging as passage length (claim count) grows, indicating this is
a structural property of "flag if any sub-claim trips" verification designs, not a
single-vendor artifact. Critically, self-consistency between two independent verification
calls — the mechanism VSS depends on — is markedly weaker for Qwen3.6 (κ=0.81) than for
GPT-4o-mini or Llama-3.3 (κ=0.95, 0.94), suggesting that recursive self-verification
reliability is not uniform across model families and motivating cross-provider verification
over same-model recursion. Both studies are explicitly scoped as preliminary: Study A has
not been replicated on a second model, and Study B reuses a non-independent sample and a
shared claim decomposer across all three verifiers. We report this work in that spirit —
as a practitioner-level empirical report with honestly stated limitations, not a finished
validation.

---

## 1. Introduction

### 1.1 The problem

LLMs produce fluent, confident-sounding text that is sometimes factually wrong — a behavior
surveyed extensively as "hallucination" in natural language generation [Ji et al., 2023;
Huang et al., 2025]. For applications with real consequences — legal drafting, medical
summarization, enterprise decision support — an undetected hallucination is not a cosmetic
bug. The common mitigation of "ask the model if it's sure" is cheap to implement and easy to
oversell: a single self-check is well known to inherit the same blind spots as the original
generation, because it is the same model making the same kind of mistake twice; models are
also demonstrably miscalibrated about what they do and do not know [Kadavath et al., 2022].

### 1.1.1 Related work

Varity sits at the intersection of three lines of prior work. **Black-box, sampling-based
hallucination detection** is closest in spirit to Varity's self-verification stage:
SelfCheckGPT [Manakul et al., 2023] detects hallucination by sampling multiple responses
from the same model and checking their mutual consistency, without needing external
resources — the same intuition Varity applies at the claim level via recursive depth
rather than at the response level via resampling. **Atomic claim decomposition and
fact-level scoring** is the lineage Varity's `ClaimDecomposer` stage belongs to: FActScore
[Min et al., 2023] established atomic-fact decomposition as the standard unit for
fine-grained factuality evaluation of long-form generation, which is why Study A (§4)
evaluates at the decomposed-claim level rather than the whole-response level.
**Structured self-verification prompting** — explicitly asking a model to draft, verify,
and revise its own claims — is the direct precedent for Varity's correction stage, as in
Chain-of-Verification [Dhuliawala et al., 2023]. Varity's recursion-depth design is also an
application, at the claim-verification level, of the broader finding that sampling a model
multiple times and checking agreement improves reliability over a single pass [Wang et al.,
2023 (Self-Consistency)], and its cross-provider check follows evidence that
model-as-judge evaluation itself needs validation against independent raters, not just
against itself [Zheng et al., 2023]. For evaluation data, the benchmarks in this report draw
on HaluEval [Li et al., 2023] and WikiBio-derived factual/biographical passages, in the
tradition of TruthfulQA [Lin et al., 2022] for testing whether a model's stated confidence
tracks actual correctness.

To our knowledge, no prior published work specifically measures *cross-model* agreement in
recursive self-verification (i.e., whether verdict stability — the mechanism self-check
methods like SelfCheckGPT depend on — is itself consistent across model families). That is
the specific gap Study B (§5) targets.

### 1.2 The approach: recursive self-checking + cross-checking + verdict stability

Varity's design rests on a simple empirical bet, not a theoretical guarantee: if a claim is
actually true, re-verifying it — at a different sampling temperature, at a different
recursion depth, or with a *different* model entirely — should keep returning the same
verdict. If a claim is a hallucination, the verifier's confidence in it is more likely to be
fragile, and repeated verification is more likely to produce disagreement. Varity operationalizes
this as a **Verdict Stability Score (VSS)**, derived from `flip_count` — the number of
times a claim's verdict changes across recursive verification depths — combined with a
Bayesian confidence aggregation and an independent cross-check from a second provider.

This is a falsifiable bet, not an assumption we take on faith — which is exactly why the two
studies below exist: Study A asks whether a specific architectural choice (chunking before
decomposition) measurably improves the pipeline's detection ability, and Study B asks whether
the stability mechanism VSS depends on actually behaves consistently across model families,
or whether it needs to be treated as model-specific.

### 1.3 Is Varity v0.1 worth describing here?

**Briefly, yes — but only as evolutionary context, not as a results source.** v0.1 is the
initial, feature-complete implementation of the pipeline described in §2: claim
decomposition, recursive self-verification, cross-checking, and Bayesian/VSS aggregation,
all built on the BYOK (bring-your-own-key) principle with `httpx` providers and no vendor
SDK dependencies. It is the version in which the core abstractions (`Claim`,
`VerificationStep`, `CheckResult`) and the `flip_count`/VSS idea were first implemented and
unit-tested (81/81 passing). v0.2 and v0.3 are where the *empirical* work happened: v0.2 ran
the first real benchmark pass (the pilot that discovered the 83–98% false-flag problem on
WikiBio passages) and v0.3 is where both studies in this document were executed, on top of
architectural changes (chunked decomposition, stable `claim_id`-based joins, exclusive
section-risk assignment) that v0.1 did not have.

So: v0.1 is worth one paragraph in a Methods/System section, to establish that the pipeline
architecture and the VSS concept predate and motivate the benchmarking work, and to be
honest that the empirical results below were produced by a later, architecturally-revised
version of the same system, not by v0.1 itself. It is not worth a full results section of
its own — v0.1 produced no benchmark data that is reported here.

---

## 2. System architecture

![Varity pipeline architecture](figures/fig5_architecture.png)

**Figure 1.** The Varity pipeline, unchanged in its broad stages from v0.1 through v0.3
(chunked decomposition, introduced in v0.3, sits inside the `ClaimDecomposer` stage and is
detailed in §2.2).

### 2.1 Pipeline stages

1. **ClaimDecomposer** (`claim_decompose.py`) — splits an LLM response into a list of typed,
   atomic `Claim` objects, each carrying a stable `claim_id` (uuid4) used for every
   downstream join. Long input is chunked before decomposition when it exceeds
   `chunk_threshold_tokens` (default 800; see §2.2).
2. **SelfVerifier** (`self_verify.py`) — for each claim, issues verification calls at
   recursion depth 0..N. Depth-0 and depth-1 calls in the studies below use the same model
   at different sampling temperature (T=0 and T=0.7) to obtain two independent verdicts per
   claim; agreement between them (Cohen's κ) is the self-consistency measure reported in
   Study B.
3. **CrossChecker** (`cross_check.py`) — an independent second opinion, optionally from a
   different provider than the one used for decomposition/self-verification. Not exercised
   by either study in this document (both studies evaluate the self-verification stage in
   isolation); included here for architectural completeness.
4. **ConfidenceAggregator** (`confidence.py`) — Bayesian scoring over all verification
   evidence, producing the VSS from `flip_count` (verdict changes across depth) alongside a
   per-claim confidence score.
5. **Correction generator** — rewrites claims flagged as likely hallucinated, returned as
   part of `CheckResult`.

### 2.2 Chunked decomposition (v0.3 architectural change)

```text
function should_chunk(text, threshold=800 tokens):
    return token_count(text) > threshold

function chunk_text(text, max_tokens, overlap_tokens):
    # split on paragraph boundaries first, then sentence boundaries
    # if a block has neither (dense/unpunctuated text), hard-split by token count
    chunks = []
    for block in split_on_boundaries(text):
        if fits(block, max_tokens):
            chunks.append(block)
        else:
            chunks.extend(hard_split(block, max_tokens))
    return apply_overlap(chunks, overlap_tokens)

function decompose(text, max_claims):
    if not should_chunk(text):
        return claim_decompose_llm_call(text, max_claims)       # single global cap
    claims = []
    for chunk in chunk_text(text, ...):
        claims += claim_decompose_llm_call(chunk, max_claims)    # cap becomes PER CHUNK
    return dedupe_overlapping_claims(claims, ratio_threshold=0.85)
```

The key mechanism change is that `max_claims` (default 20) becomes a *per-chunk* cap instead
of a single global cap once chunking is active — on a long document this means the pipeline
can surface far more than 20 claims in total. This is the leading hypothesis for why
chunking improves recall (§4), and it is also the paper's most important open ablation: it
has not yet been shown whether chunking *itself*, independent of this cap-removal side
effect, is the active ingredient (see §4.4, §7).

---

## 3. Benchmark design overview

![Benchmark workflow: two separately-scoped studies](figures/fig6_benchmark_workflow.png)

**Figure 2.** Study A and Study B use different corpora, different models, and different
evaluation methods; they should not be read as one combined experiment. They are reported
together here because both bear directly on Varity's core claims (recall/F1 of the
decomposition stage, and stability of the verification stage).

| | Study A — Chunking ablation | Study B — Cross-model stability |
|---|---|---|
| Question | Does chunking before decomposition improve recall/F1? | Is false-flagging and verdict stability model-specific? |
| Corpus | 768-doc multi-domain corpus (HaluEval qa/dialogue/summarization/general + WikiBio biography) | 56 WikiBio factual passages (reused from the v0.2 pilot) |
| Models | `gpt-4o-mini` only | `gpt-4o-mini`, `qwen/qwen3.6-35b-a3b`, `meta-llama/llama-3.3-70b-instruct` |
| Sample sizes | n=40 (647 units), n=80 (1253 units) | n=56 passages (β fit), n=121 passage-claims (F1/κ) |
| Independent variable | chunking OFF vs ON | sub-claim prefix length n ∈ {3,6,9,12} |
| Evaluation | text-similarity claim↔ground-truth matching (threshold 0.55), coverage/precision/recall/F1, McNemar | strict/lenient flag definitions, cloglog fit of P(flag) vs log(n), Cohen's κ between two verifier calls |
| Preregistered | No (methodology was iteratively corrected — see §4.1) | Yes, `benchmark_v0.3/preregistration.md`, committed before any v0.3 API call |

---

## 4. Study A: Does chunking improve claim-decomposition recall?

### 4.1 A methodological detour that became the most generalizable finding

An early n=6 pilot (`run_largescale_sample.py`) matched decomposed claims to ground-truth
units by **character-span overlap** — comparing `claim.source_span` against each unit's
recorded `char_span`. Under this method, chunking appeared to *hurt* verification (McNemar
b=5, c=15, p=0.0414 — chunking broke three times more units than it fixed). Direct
inspection of the failures — literally slicing `text[span[0]:span[1]]` and reading what the
LLM claimed its own span pointed to — showed that on a densely-packed, lightly-punctuated
document, 7 of 10 claims had self-reported spans pointing at unrelated text. The model's own
offset report is a generation artifact, not a measured fact, and using it as a matching key
silently corrupted the evaluation.

Replacing span-overlap with **text-similarity matching** (`difflib.SequenceMatcher` ratio
≥ 0.55 between a unit's real text and a claim's decomposed text — i.e., "does this claim's
*content* resemble this unit," never mind where either one claims to be located) reversed
the finding: chunking now helps, by roughly the same margin, in the opposite direction (§4.2–4.3).

**This generalizes beyond Varity.** Any benchmark of an LLM-based claim/fact decomposition
pipeline that trusts model-reported spans, offsets, or citations as a ground-truth matching
key — without independently verifying them — risks exactly this confound, in either
direction. We consider this the single most citable, reusable result in this report,
independent of anything specific to Varity's architecture.

### 4.2 Results: n=40 and n=80 documents

![Precision, recall, F1 — chunking OFF vs ON](figures/fig1_chunking_f1.png)

**Figure 3.** Chunking roughly doubles recall and F1 at both sample sizes, with precision
flat to slightly improved — the recall gain is not a precision trade-off.

| Metric | n=40 (647 units), OFF → ON | n=80 (1253 units), OFF → ON |
|---|---|---|
| Coverage | 15% → 24% | 14% → 23% |
| Precision | 0.719 → 0.750 | 0.729 → 0.746 |
| Recall | 0.166 → 0.282 | 0.147 → 0.260 |
| **F1** | **0.270 → 0.409** | **0.245 → 0.385** |
| McNemar (paired, per-unit) | b=48, c=24, p=**0.0063** | b=89, c=47, p=**0.0004** |

### 4.3 Significance tightens as sample size grows

![McNemar significance, n=40 vs n=80](figures/fig2_mcnemar_significance.png)

**Figure 4.** A measurement artifact or small-sample fluke would be expected to regress
toward the null as n grows; instead the effect size held essentially constant (F1 relative
lift +51% at n=40, +57% at n=80) while significance tightened by over an order of magnitude.
Splitting the n=80 run into its first and second 40-document halves as pseudo-independent
replications gives consistent odds ratios (~2.0 and ~1.8) — the two halves agree, which is
the signature of a real, reproducible effect rather than a lucky first batch.

### 4.4 What this result does *not* yet show

Chunking changes two things simultaneously: it splits the input into smaller pieces, *and*
it converts the global `max_claims=20` cap into a **per-chunk** cap (§2.2). It has not been
shown that chunking itself — independent of the resulting claim-count increase — is what
drives the recall gain. Simply raising the global `max_claims` to ~60 without chunking might
reproduce some or all of the effect. **This ablation has not been run** and is the single
most important next experiment before claiming chunking specifically (rather than "allow
more claims through") is the active ingredient.

Absolute recall also remains low (26–28%) even with chunking on — most hallucinated units
are still missed. The relative improvement is robust; the absolute detection ceiling is a
real, unresolved limitation.

---

## 5. Study B: Is verification behavior model-specific?

### 5.1 Why this study exists

A v0.2 pilot found that a simple "any sub-claim flagged ⇒ passage flagged" rule rejected
83–98% of factual WikiBio passages — a false-flag rate too high to be useful, and the
underlying length-dependence (more sub-claims per passage ⇒ higher chance at least one trips
a false alarm) was not cleanly separable from passage content in that design. Study B
isolates the length effect with a **prefix design**: each passage's own sub-claim list is
truncated to the first n ∈ {3, 6, 9, 12} claims, holding the *passage set* fixed across n,
removing passage-composition and topic as confounds. A third model (Llama-3.3-70B) was added
specifically to meet a preregistered "at least 3 models" requirement, alongside gpt-4o-mini
and Qwen3.6-35B, both carried over from the v0.2 pilot.

This was **preregistered before any v0.3 API call** (`benchmark_v0.3/preregistration.md`),
including the exact statistical test, the bootstrap procedure, and stopping/abort rules.

### 5.2 Pseudocode: the prefix-design stability test

```text
# Preregistered analysis, benchmark_v0.3/preregistration.md

for model in [gpt-4o-mini, qwen3.6-35b, llama-3.3-70b]:
    for passage in factual_wikibio_passages:       # 56 of 60 usable, >=12 parsed sub-claims
        claims = decompose(passage)                 # decomposer fixed to gpt-4o-mini for all models
        for n in [3, 6, 9, 12]:
            prefix = claims[:n]
            verdicts_k0 = [verify(model, c, temperature=0.0) for c in prefix]   # call k=0
            verdicts_k1 = [verify(model, c, temperature=0.7) for c in prefix]   # call k=1

            lenient_flag = any(v != "supported" for v in verdicts_k0)
            strict_flag  = any(v0 != "supported" and v1 != "supported"
                                for v0, v1 in zip(verdicts_k0, verdicts_k1))

            record(model, passage, n, lenient_flag, strict_flag)

# Primary analysis: per model, per flag type —
#   fit cloglog:  P(flag=1) = 1 - exp(-exp(a + beta * log(n)))
#   via passage-cluster bootstrap (2000 resamples, seed=20261118) for 95% CI on beta
#   beta = 0  -> length-invariant (no effect)
#   beta = 1  -> "independent-per-claim" compound rejection model
#   outcome := SUPPORTED   if CI excludes 0 and includes 1
#            | REFUTED     if CI excludes 1
#            | INCONCLUSIVE otherwise

# Secondary: Cohen's kappa between verdicts_k0 and verdicts_k1, per model
#            (self-consistency across two independent verification calls)
# Secondary: false-flag rate (factual passages wrongly flagged) and
#            true-flag rate (hallucinated passages correctly flagged), with F1
```

### 5.3 Results

![Length-sensitivity (beta) across three model families](figures/fig3_cross_model_beta.png)

**Figure 5.** All three models show β credibly greater than zero (95% CI excludes 0) — the
probability of a false flag rises with how many sub-claims a passage has, in every model
tested. Llama-3.3-70B is the flattest curve (β=0.91, closest to length-invariant of the
three); GPT-4o-mini and Qwen3.6 are both steeper (β≈1.2–1.3, closer to treating each
sub-claim as an independent chance of rejection).

| Model | β (strict) | 95% CI | Flag rate, n=3→12 | Parse rate |
|---|---|---|---|---|
| gpt-4o-mini | 1.235 | [0.898, 1.670] | 43% → 95% | 100% |
| qwen3.6-35b-a3b | 1.298 | [0.926, 1.796] | 18% → 71% | 100% |
| llama-3.3-70b | 0.910 | [0.628, 1.274] | 30% → 73% | 100% |

All six preregistered tests (3 models × strict/lenient) returned `SUPPORTED`. Spend: $0.24 of
a $0.67 preregistered budget; no aborts triggered.

![F1, false-flag rate, and verdict-stability kappa across three model families](figures/fig4_cross_model_f1_kappa.png)

**Figure 6.** The model with the best raw recall (GPT-4o-mini, true-flag rate 1.000) has the
*worst* F1 (0.674) of the three, because its false-flag rate is also saturated (0.983) — it
is flagging nearly every passage, true or false, so its "perfect recall" is not
discriminating anything. Qwen3.6 and Llama-3.3 are both more conservative (false-flag rate
0.80 and 0.87) and both score higher F1 (0.702, 0.701) as a result.

| Model | False-flag rate | True-flag rate | F1 (strict, n=121) | κ(k0, k1) |
|---|---|---|---|---|
| gpt-4o-mini | 0.983 | 1.000 | 0.674 [0.590, 0.747] | **0.950** |
| qwen3.6-35b-a3b | 0.800 | 0.967 | 0.702 [0.616, 0.774] | **0.813** |
| llama-3.3-70b | 0.867 | 1.000 | 0.701 [0.613, 0.778] | **0.942** |

The κ column — agreement between two independent verification calls on the same claim, at
different sampling temperature — is the number most directly relevant to Varity's VSS
mechanism, since VSS is built on exactly this kind of cross-call agreement (generalized to
cross-depth and cross-provider agreement). **Qwen3.6's self-consistency (κ=0.81) is a full
tier below GPT-4o-mini and Llama-3.3 (κ=0.95, 0.94)** — still "substantial" agreement by
conventional thresholds, but a meaningfully larger disagreement rate between repeated checks
of the same claim.

### 5.4 Why this matters for Varity's design, specifically

1. **The false-flag problem is structural, not vendor-specific.** Because all three
   independently-trained model families show the same qualitative length-dependence, a
   "flag if any sub-claim trips" rule should be treated as inherently length-biased by
   design, regardless of which provider verifies the claims — this is an argument for
   normalizing flag rates by claim count, not for switching providers.
2. **The cheapest, most commonly used model in this comparison is the weakest
   discriminator.** GPT-4o-mini's apparent "perfect recall" is partly an artifact of
   flagging almost everything; F1, not raw recall, is the metric that exposes this.
3. **Verdict stability is not uniform across model families**, which is the most direct
   evidence in this report for Varity's specific design choice of cross-checking with a
   *second, different* provider rather than relying solely on same-model recursive
   self-verification: if a single model's self-agreement can be as low as κ=0.81, VSS
   computed purely from that model's own repeated calls would be measuring that model's
   self-consistency, not independent evidence of claim truth.
4. **Requiring agreement between two calls (the "strict" flag) did not fix the false-flag
   problem** (still 80–98%), precisely because the two calls from one model already
   agree with each other most of the time (κ 0.81–0.95) — including when they agree
   *wrongly*. Two correlated calls from the same model are not independent annotators;
   this limitation was stated before the run (§5.5) and the result confirms it directly.

### 5.5 Limitations

- **Not an independent sample.** All three models were evaluated on the same 56 passages
  used in the v0.2 pilot; the prefix design and strict flag were chosen *after* seeing the
  v0.2 result. Results are confirmatory only for the new model (Llama-3.3) and the new flag
  (strict); gpt-4o-mini/Qwen numbers under the lenient flag are a re-analysis of
  previously-collected data, not fresh evidence.
- **Shared decomposer confound.** Claim decomposition was performed by gpt-4o-mini for all
  three verifier models. Differences in F1 or κ could partly reflect decomposition-phrasing
  quality rather than verification quality in isolation.
- **Self-consistency ≠ accuracy.** κ(k0, k1) measures whether one model agrees with itself
  across two calls, not whether either call is correct against independent ground truth.
- **Modest sample.** n=56 passages for the β fit, n=121 passage-claims for F1/κ; six
  preregistered tests with no multiplicity correction.
- **WikiBio's factual class contains known minor inaccuracies** (noted in the
  preregistration), which inflates both false-flag and true-flag baselines somewhat.

---

## 6. Discussion

Taken together, the two studies point in a consistent direction without yet proving it:
Varity's architecture benefits measurably from giving the decomposition stage more room
(chunking, Study A) and from not trusting a single model's self-agreement as sufficient
evidence of claim correctness (cross-model stability gap, Study B). Neither study alone
would be strong enough to publish as a standalone venue contribution; together, they
describe a coherent and testable research program: decompose generously, verify
recursively, but corroborate across providers before trusting the result; the
cross-provider step is not a redundant safety margin but a response to a measured
difference in how reliably different models agree with themselves.

## 7. Limitations and next steps

1. Run the `max_claims`-only ablation (raise the global cap without chunking) to isolate
   chunking's true contribution in Study A (§4.4).
2. Replicate Study B on an independent passage sample, decoupled from the gpt-4o-mini
   decomposer, before treating the κ gap as more than a preliminary signal.
3. Extend both studies to additional model families accessible via OpenRouter (e.g. Gemini,
   Claude/Opus variants) to test whether the length-bias and stability findings continue to
   generalize or plateau.
4. Add a bootstrapped confidence interval to Study A's F1 estimates (currently a point
   estimate with an exact McNemar p-value only) and a domain-stratified breakdown (the
   5-domain pool has not been checked for a single dominant domain driving the effect).
5. Measure VSS directly — cross-depth and cross-provider flip_count on live Varity
   `CheckResult` output — rather than the κ proxy used in Study B, which was computed from
   two same-model, same-depth calls rather than Varity's actual recursive/cross-check
   mechanism.

## 8. Reproducibility

All figures in this document are generated by `make_figures.py` in this directory from:
- `../longdoc_chunking_results/largescale_batched_results.jsonl` (Study A raw results; the
  exact precision/recall/F1 point estimates used here are the values already verified and
  cited in `../longdoc_chunking_results/PUBLISHABLE_RESULTS.md` §4–5)
- `../benchmark_v0.3/results/analysis_v03.json` (Study B raw results, read directly, no
  transcription)

To regenerate:
```bash
cd benchmarking/preprint_draft
python make_figures.py
```

Full reproduction instructions for each underlying benchmark run (environment variables,
dataset build scripts, cost caveats) are in `../longdoc_chunking_results/PUBLISHABLE_RESULTS.md`
§8 and `../benchmark_v0.3/preregistration.md`.

---

## References

- Dhuliawala, S., Komeili, M., Xu, J., Raileanu, R., Li, X., Celikyilmaz, A., & Weston, J.
  (2023). *Chain-of-Verification Reduces Hallucination in Large Language Models.* arXiv:2309.11495.
- Huang, L., Yu, W., Ma, W., Zhong, W., Feng, Z., Wang, H., Chen, Q., Peng, W., Feng, X.,
  Qin, B., & Liu, T. (2025). A Survey on Hallucination in Large Language Models: Principles,
  Taxonomy, Challenges, and Open Questions. *ACM Transactions on Information Systems*, 43(2).
- Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A.,
  & Fung, P. (2023). Survey of Hallucination in Natural Language Generation. *ACM Computing
  Surveys*, 55(12), 1–38.
- Kadavath, S., Conerly, T., Askell, A., Henighan, T., Drain, D., Perez, E., Schiefer, N.,
  et al. (2022). *Language Models (Mostly) Know What They Know.* arXiv:2207.05221.
- Landis, J. R., & Koch, G. G. (1977). The Measurement of Observer Agreement for Categorical
  Data. *Biometrics*, 33(1), 159–174. (Source of the κ interpretation bands — e.g. "substantial
  agreement" at κ ≥ 0.8 — used in §5.3/Figure 6.)
- Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Küttler, H., et al.
  (2020). Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks. *Advances in
  Neural Information Processing Systems (NeurIPS)*, 33, 9459–9474.
- Li, J., Cheng, X., Zhao, W. X., Nie, J.-Y., & Wen, J.-R. (2023). HaluEval: A Large-Scale
  Hallucination Evaluation Benchmark for Large Language Models. *Proceedings of EMNLP 2023*.
- Lin, S., Hilton, J., & Evans, O. (2022). TruthfulQA: Measuring How Models Mimic Human
  Falsehoods. *Proceedings of the 60th Annual Meeting of the Association for Computational
  Linguistics (ACL)*, 3214–3252.
- Manakul, P., Liusie, A., & Gales, M. J. F. (2023). SelfCheckGPT: Zero-Resource Black-Box
  Hallucination Detection for Generative Large Language Models. *Proceedings of EMNLP 2023*.
- McNemar, Q. (1947). Note on the Sampling Error of the Difference Between Correlated
  Proportions or Percentages. *Psychometrika*, 12(2), 153–157. (Significance test used in
  §4.2/Figure 4.)
- Min, S., Krishna, K., Lyu, X., Lewis, M., Yih, W., Koh, P. W., Iyyer, M., Zettlemoyer, L.,
  & Hajishirzi, H. (2023). FActScore: Fine-grained Atomic Evaluation of Factual Precision in
  Long Form Text Generation. *Proceedings of EMNLP 2023*.
- Wang, X., Wei, J., Schuurmans, D., Le, Q., Chi, E., Narang, S., Chowdhery, A., & Zhou, D.
  (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models.
  *Proceedings of ICLR 2023* (originally arXiv:2203.11171, 2022).
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., et al. (2023).
  Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. *Advances in Neural Information
  Processing Systems (NeurIPS)*, 36.

*Citation check note: these are well-established, stable references recalled from training
knowledge rather than freshly looked up in this session — venue/year/page details should be
verified against the publisher record (e.g. ACL Anthology, NeurIPS proceedings, arXiv) before
this draft is submitted anywhere, especially the Huang et al. survey, whose exact
journal/volume has been revised across preprint versions.*

---

## Appendix A: Varity pipeline pseudocode (reference)

```text
class RecursiveChecker:
    def check(response_text, config):
        claims = ClaimDecomposer.decompose(response_text, config.max_claims)   # §2.2

        verification_steps = []
        for claim in claims:                           # asyncio.gather — parallel, never sequential
            steps = SelfVerifier.verify_recursive(claim, depth=config.max_depth)
            verification_steps.append(steps)

        cross_check_results = CrossChecker.verify(claims, provider=config.cross_check_provider)

        result = ConfidenceAggregator.aggregate(
            claims, verification_steps, cross_check_results
        )
        # result.vss computed from flip_count: verdict changes across
        # (a) recursion depth within one model, and
        # (b) self-check vs. cross-check provider disagreement
        return result   # CheckResult: claims, verdicts, confidence, vss, corrections
```

## Appendix B: Figure index

| Figure | File | Source data |
|---|---|---|
| 1 | `figures/fig5_architecture.png` | n/a (architecture diagram) |
| 2 | `figures/fig6_benchmark_workflow.png` | n/a (workflow diagram) |
| 3 | `figures/fig1_chunking_f1.png` | `longdoc_chunking_results/PUBLISHABLE_RESULTS.md` §4–5 |
| 4 | `figures/fig2_mcnemar_significance.png` | `longdoc_chunking_results/PUBLISHABLE_RESULTS.md` §4–5 |
| 5 | `figures/fig3_cross_model_beta.png` | `benchmark_v0.3/results/analysis_v03.json` |
| 6 | `figures/fig4_cross_model_f1_kappa.png` | `benchmark_v0.3/results/analysis_v03.json` |
