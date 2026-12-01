---
title: Staged Multilingual Harm Classifier - Document Review Record
type: review
date: 2026-08-21
topic: staged-multilingual-harm-classifier
reviews: docs/plans/2026-08-21-0041-feat-staged-multilingual-harm-classifier-plan.md
revision_produced: 2
---

# Document Review Record — Staged Multilingual Harm Classifier

Independent multi-persona review of the revision-1 plan. Seven reviewers read the full document plus the repository. Findings below are post-synthesis: deduplicated across personas, with cross-persona agreement noted.

## Coverage

| Reviewer | Raised | Actionable | FYI |
|---|---|---|---|
| ce-feasibility-reviewer | 12 | 11 | 1 |
| ce-adversarial-document-reviewer | 10 | 10 | 0 |
| ce-product-lens-reviewer | 7 | 6 | 1 |
| ce-design-lens-reviewer | 6 | 6 | 0 |
| ce-security-lens-reviewer | 5 | 3 | 2 |
| ce-scope-guardian-reviewer | 3 | 2 | 1 |
| ce-coherence-reviewer | 1 | 0 | 1 |

Merged actionable findings: 24 (1 P0, 14 P1, 9 P2). FYI observations: 6.
Chains: 1 root (promotion-branch premise) with 3 dependents. Restated: 5.
Auto-applied fixes: 0 — nothing reached silent-apply confidence.

Reviewers activated conditionally: product-lens (premise claims about staged replacement and the "profanity is branding" identity split), design-lens (R19–R21 dashboard surface), security-lens (R11 PII and licensing, model artifact handling), scope-guardian (21 requirements, 6 scope boundaries), adversarial (>5 requirements, 7 stated architectural decisions).

---

## P0 — Model-only severe labels inherit rule-tier severity

**Reviewers:** adversarial + feasibility + design-lens (3-way agreement)

`backend/config.py` maps `threat` and `self_harm` to fixed scores of 95–100 with an `urgent_review` action. Revision 1's R16 made exactly those two categories recall-first. The plan therefore honored "model probability does not determine severity" literally while inflating severity through the *category* mapping instead.

Today `backend/service.py` hardcodes every semantic-only finding to `demeaning_insult` at score 60 — an implicit guardrail. Five labels break it, and revision 1 supplied no replacement. A recall-tuned false positive would have surfaced in the severe band with `urgent_review` on model evidence alone.

---

## P1 findings

### 1. No available imported model emits the five-label taxonomy
**Reviewers:** feasibility + product-lens

Off-the-shelf multilingual toxicity classifiers ship the Jigsaw taxonomy (toxic / insult / threat / identity_attack / sexual_explicit). None has a `self_harm_encouragement` head. R2 demanded five independent outputs from *every* prediction, and R18 compared "severe-category regression against the imported baseline" — a baseline with no such category to regress from. A missing head is indistinguishable from a confident negative. The dependency section vetted candidates for license, footprint, and "usable multilingual behavior" but never for label coverage.

### 2. 2,000 examples cannot support per-slice promotion decisions
**Reviewers:** feasibility + adversarial + product-lens (3-way agreement)

Five labels across three language forms is fifteen cells. A 2,000-example set with a typical 20% holdout leaves roughly 27 examples per cell under *uniform* allocation; rare severe categories such as Hindi self-harm encouragement land far below that. Recall on a few dozen examples carries a confidence interval wider than any plausible gate margin, and per-slice calibration is not estimable at all. AE5's "regresses on Hindi self-harm recall" was a coin flip rather than evidence. The size was settled as a Key Decision on review-capacity grounds while allocation across cells was still deferred — nothing had checked that the size could carry the evaluation it was required to carry.

### 3. The promotion gate was gameable
**Reviewers:** adversarial

Staged replacement puts the imported baseline in the demo and builds the gold set first, so whoever writes the numerical gate at planning time already holds the baseline's per-slice scores. "Defined before training" does not prevent "defined after the baseline is scored." The gate was the only mechanism preventing a weak model from replacing the baseline, and the document supplied no independent anchor for it.

### 4. No limit on repeated evaluations against the held-out set
**Reviewers:** adversarial

After a failed promotion the obvious next action is retrain-and-rerun. Nothing capped how many candidates could be scored against the same held-out partition, so the run that eventually cleared the gate might clear it by selection against the test set. The plan protected the held-out set from synthetic contamination but not from repeated measurement — the more likely erosion path for a small gold set.

### 5. Fallback ships a confident clean verdict
**Reviewers:** adversarial + design-lens

Once the imported model is the only source of context-dependent harm detection, a failed model load turns the product into a profanity lexicon matcher that reports "No review required" and "No harm or abuse incidents were found" (`frontend/app.js:377,435`) on a Hinglish threat containing no lexicon term. The user reads a green clean result, not a degraded one. AE6 required only that the response identify semantic unavailability — a status flag, not a retraction of the verdict.

### 6. R21 requires spans the training objective cannot produce
**Reviewers:** feasibility

R13 fine-tunes a multilingual encoder as a sequence classifier, which produces no spans. Span output requires a token-classification head or a separate extraction model — a different training objective. The plan collected span annotations in R9 and scored span quality in R17 without ever requiring the model to learn spans, so the implementer would have discovered at promotion time that R21 was unimplementable.

### 7. Cross-system comparison needs an undeclared label mapping
**Reviewers:** feasibility

R14's comparison could not be produced for two of its four systems. The TF-IDF ablation emits a single binary probability. Rules-only emits seven policy categories including `ambient_profanity` and `directed_profanity`, which R3 explicitly excludes from the taxonomy — plus `demeaning_insult`, spelled `demeaning_or_insulting` in R2. Without a declared projection, each evaluator invents a different mapping and baselines are not comparable across runs.

### 8. Gold set is written text; the audio path feeds ASR output
**Reviewers:** adversarial + feasibility

Both permitted gold sources are written text, while the deployed audio flow scores ASR transcripts with no punctuation, recognition errors, and a script chosen by the recognizer rather than the speaker. Hindi speech may arrive as Devanagari or as garbled code-mix regardless of how the gold set defines language forms. Separately, `backend/asr.py` calls `model.transcribe(waveform, vad_filter=True)` with no language pinned and discards the returned info object, so per-language-form reporting has no data source on the audio path at all.

### 9. No acquisition, provisioning, or integrity path for the imported model
**Reviewers:** feasibility + security-lens

R1 made the imported model the default provider, but nothing stated how its weights reach disk, which packages are installed, whether the revision is pinned, or how integrity is verified. A fresh clone would silently fall back to rules on every request. The repo already has the pattern: `setup_asr.py` downloads into git-ignored `.models/`, `local_files_only=True` in `backend/asr.py` guarantees no runtime fetch, and `backend/semantic.py` validates `artifact_version` before trusting a joblib-deserialized (pickle-based) artifact.

### 10. Imported baseline may be trained on the gold set's source corpora
**Reviewers:** adversarial

Leakage control was scoped only to the project's own partitions while the imported model's pretraining corpora are unknown. Off-the-shelf toxicity classifiers are commonly trained on the same public research datasets the gold examples were to be drawn from, so the baseline might be scored on items it memorized. A failed promotion could not then be distinguished from baseline contamination.

### 11. Gold dataset has no PII screening or access control
**Reviewers:** security-lens

R11 prohibited PII, but no requirement or flow step detected or removed it, and no role or storage boundary was defined for a corpus that by design concentrates threats, sexual harassment, and self-harm content. PII screening was not listed among the Outstanding Questions either — overlooked rather than deferred.

### 12. Research contribution gated behind a comparison it likely loses
**Reviewers:** product-lens *(chain root)*

The team could execute the plan perfectly and end shipping a demo whose contextual intelligence is entirely a third-party model. The Objective named promotion as a committed outcome, but no requirement or success criterion required it, and AE5 already narrated the failure case. Nothing stated what the project delivers in that branch.

*Dependents:* no MVP tier in requirements (scope-guardian); success criteria contain no user-facing demo outcome (product-lens); context-turn ablation is justified by research value but consumed by no promotion or dashboard requirement (scope-guardian).

### 13. ADIMA fusion contribution dropped without replacement benchmark
**Reviewers:** product-lens

Every number the plan produced was measured on partitions of the project's own dataset, so results could not be compared to any published work — a weaker position for academic assessment than the prior plan, which named ADIMA (11,775 utterances, published 0.76 acoustic and 0.77–0.85 ASR+text baselines) and identified unpublished fusion of both signal families as the contribution. Revision 1 retired that contribution without saying so.

### 14. Dashboard transparency signals have no hierarchy or placement
**Reviewers:** design-lens

R19 listed three obligations as a flat bullet. Nothing in the dashboard renders provider identity today — `app.js` reads only `result.warnings`, `result.summary`, `result.incidents`, `result.transcript`. Two implementers would build different things: a persistent header badge, a line in the collapsed "Analysis notes and limitations" panel, or a tooltip. Since the field must change value across provider states, unspecified format means the same transition renders inconsistently.

---

## P2 findings

- **Honest-span rule defeated by existing rendering** (adversarial + design-lens). Model-only incidents already set the quote to the entire input with start 0 and end `len(text)` in `service.py`, rendered through the same `Matched <q>…</q>` affordance as exact lexicon hits (`app.js:448`). R20 could be satisfied by adding a disclosure sentence while the misleading rendering stayed unchanged. "Trustworthy phrase span" also had no stated criterion.
- **Multi-label harm has no home in the incident contract** (feasibility + design-lens). `Incident` carries exactly one `category`, and `_insights` counts one category per incident. AE2's "retained" is a data-model claim with no shape to hold it.
- **Team-authored vs synthetic boundary undefined** (feasibility). R11 admits team-authored cases; R12 bars synthetic examples from the holdout; nothing says which side team-authored text falls on. Decisive rather than academic: licensed Hindi/Hinglish corpora carry binary hate/offensive labels and essentially no self-harm-encouragement examples, so if team-authored counts as synthetic, the slice AE5 turns on is empty by construction.
- **Benign-profanity false positives never measured** (adversarial). R15 sliced by label and language but never by whether the example contains benign profanity. AE1 was a single anecdote, not a metric — the exact failure the profanity decision exists to prevent went unmeasured.
- **Shadow mode has no stated decision function** (adversarial). The gate is decided entirely from offline partitions while R18 separately demanded the candidate run as a shadow provider. If shadow inference ran on user-submitted demo input and retained anything, it collided with the plan's own prohibition on private data collection.
- **Span-limitation disclosure mechanism unspecified** (design-lens). The existing warnings pattern lives inside a collapsed `<details>` block; routing the disclosure there leaves a user viewing a highlighted segment with no visible reason for it.
- **Provider identity undefined during fallback** (design-lens). R19 said every analysis identifies the provider; AE6 never said what that field shows when none is running.
- **No per-example license tag** (security-lens). Source lineage was retained only for *excluded* examples, so no mechanical filter could separate redistributable from evaluation-only sources in a future release.
- **Branding split never reaches the paper and synopsis** (product-lens). The same evaluator reads a paper titled around profanity detection with a BERT+Whisper accuracy table, then a five-label harm taxonomy that deliberately excludes profanity, with no document explaining the relationship.
- **Annotation capacity asserted with no throughput basis** (feasibility). Multi-label annotation with character-level spans and context retention runs on the order of a minute or more per example; 2,000 plus double-annotation and adjudication is tens of person-hours, with no annotator count, per-example budget, or calendar window named. Because R7 said "exactly 2,000," a shortfall did not degrade gracefully.

---

## FYI observations

- Inter-annotator agreement appears in Outstanding Questions but is required nowhere in Requirements or Success Criteria (coherence).
- The TF-IDF model is retained indefinitely as a mandatory evaluation leg despite the plan's own Problem Frame discounting it (scope-guardian).
- Latency will be per-*segment* on the audio path — a one-minute clip issues ten to twenty forward passes per request on CPU — but the model-selection question names latency unqualified (feasibility).
- R19 makes the demo narrate a third-party model name at the moment the team is presenting its own work (product-lens).
- No rotation limits, opt-out rights, or support resources for annotators exposed to concentrated self-harm and threat content (security-lens).
- Always-visible provider/version disclosure could aid adversarial evasion beyond a local demo (security-lens).

---

## Decisions taken

| Question | Decision |
|---|---|
| Committed ML deliverable if the model never promotes | **Drop the fine-tune entirely** |
| Gold dataset sizing | **Derive from per-slice minimums** |
| Model-only severe-category findings | **Cap below the deterministic severe tier** |
| Imported-baseline slice as a milestone | **Yes — mark it the MVP tier** |

**Reconciliation applied:** dropping the fine-tune while still sizing the dataset from slice minimums only coheres if the gold set stops being training data and becomes an evaluation benchmark. Revision 2 is built on that reading.

## What revision 2 changed

**Cut:** R13 (encoder fine-tune), R16 (recall-first promotion criteria), R18 (promotion gate), R21 (post-promotion spans), shadow-mode machinery, AE5's failed-promotion example. This dissolves findings 3, 4, 6 and the shadow-mode P2 without separate fixes.

**Reframed:** the gold set is an evaluation benchmark. R7 names no number — size is derived from a frozen per-slice minimum, underpowered slices are declared non-gating, and R7a adds pilot-measured throughput plus a minimum viable size.

**Added:** R4a severity cap; R2a per-provider label support states; R1a pinned/verified/offline provisioning; R5a incomplete-coverage on fallback; R13a label-projection table; R13b contamination recording; R6a runtime language detection; R6b context threading; R14a ASR-transcript evaluation subset; R11a PII screening and access control; R11b per-example license flags; R11c team-authored/synthetic definition; R4b multi-label incident shape; R18 span kind; R15 benign-profanity false-positive metric; R17/R19 provider placement and visual hierarchy; a Delivery Milestones section splitting Tier 1 from Tier 2.

**Stated, not solved:** the ADIMA supersession is now explicit in Scope Boundaries, but retiring it means nothing in revision 2 measures against a published result. Model selection is the single blocking dependency — no candidate has been verified for five-label coverage.
