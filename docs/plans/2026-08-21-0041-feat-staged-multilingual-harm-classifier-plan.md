---
title: Staged Multilingual Harm Classifier - Plan
type: feat
date: 2026-08-21
topic: staged-multilingual-harm-classifier
artifact_contract: ce-unified-plan/v1
artifact_readiness: requirements-only
product_contract_source: ce-brainstorm
execution: code
revision: 3
---

# Staged Multilingual Harm Classifier - Plan

## Goal Capsule

- **Objective:** Give the text and audio demo a credible contextual harm classifier now, then deliver and evaluate a project-trained multilingual model without making the research contribution depend on production promotion.
- **Means:** Ship an imported classifier as the demo baseline, build a 2,000-example reviewed development corpus plus a separately powered evaluation benchmark, fine-tune a multilingual harm-and-span model, and promote it only if it passes a predeclared gate.
- **Product authority:** The product analyzes harm and abuse. "Profanity" is presentation branding, while profanity itself remains one supporting signal.
- **Open blockers:** None before planning. Imported-model selection, evaluation slice minimums, and promotion thresholds are planning decisions that must be frozen before their corresponding measurements begin.

---

## Product Contract

### Summary

Ship one stable multi-label analysis contract using an imported contextual model as the immediate baseline. Build and evaluate a project-trained multilingual model against rules, the TF-IDF ablation, the imported baseline, and external audio evidence without requiring the project-trained model to win before it counts as a research deliverable.

### Problem Frame

The current semantic classifier is a binary TF-IDF and logistic-regression model trained on a 100-row demonstration CSV. It proves that lazy model loading, fallback, text/audio inference, and evidence rendering work, but it cannot produce the agreed harm taxonomy, localized evidence spans, or context-aware predictions.

Document review correctly found that a 2,000-example corpus cannot support reliable promotion decisions across every category-language slice, and that a research model might not beat a much larger imported baseline. Revision 3 therefore separates the research deliverable from the production gate: training and honest evaluation are committed outcomes, while replacing the imported provider remains conditional.

### Key Decisions

- **Use staged replacement.** (session-settled: user-directed — chosen over making the imported model permanent: the imported provider secures the demo while the project-trained model remains a valid research result even if it is not promoted.) Governs R1, R26–R38.
- **Predict five harm labels plus overall harm.** (session-settled: user-directed — chosen over binary harm and severity-only prediction: the dashboard must explain the kind of harm.) Governs R3–R8, R17, R27–R35.
- **Keep profanity outside the harm taxonomy.** (session-settled: user-directed — chosen over making profanity a model harm label: benign profanity must not become abuse by default.) Governs R5, R9, R17, R32.
- **Separate development data from final evaluation.** (session-settled: user-directed — chosen over dropping the fixed 2,000-example corpus or treating it as a statistically powered test set: 2,000 reviewed examples support development, while gating slices are sized independently.) Governs R14–R25, R30–R38.
- **Cover three language forms.** (session-settled: user-approved — chosen over English-only scope: the first project model must serve English, Romanized Hinglish, and Devanagari Hindi.) Governs R11–R13, R17, R30–R35.
- **Annotate evidence spans and optional context.** (session-settled: user-directed — chosen over segment labels alone: precise explanations and context ablations are part of the research value.) Governs R13, R18–R19, R26, R33, R40.
- **Cap model-only severe findings below the deterministic severe tier.** (session-settled: user-directed — chosen over treating model evidence as rule-equivalent and over barring model-only severe findings entirely: recall-first behavior must not inherit rule-tier severity before its precision is measured.) Governs R7, R35–R36.
- **Ship the imported-baseline slice as an independent milestone.** (session-settled: user-directed — chosen over an all-or-nothing delivery: the demo must remain declarable if annotation or research training slips.) Governs Delivery Milestones.

### Requirements

**Prediction and policy contract**

- R1. The working demo must use an imported pretrained contextual classifier as its default semantic provider until a project-trained model passes promotion; the 100-row TF-IDF model must be identified and used only as an ablation baseline.
- R2. Imported model weights must be revision-pinned, integrity-verified, provisioned to a local ignored path before startup, and unavailable to runtime network fetching.
- R3. Every semantic prediction must expose an overall harmful probability and independent outputs for `demeaning_or_insulting`, `threat`, `identity_attack`, `sexual_harassment`, and `self_harm_encouragement`.
- R4. Each harm output must carry an explicit supported or unsupported state; an unsupported label must display as not evaluated and must never masquerade as a confident negative.
- R5. Profanity, directedness, targeting, repetition, and prosody must remain supporting signals rather than model harm labels.
- R6. An utterance may carry multiple harm labels, while the policy layer selects the displayed severity, action, and primary incident without presenting model probability as severity.
- R7. A model-only severe-category finding without deterministic corroboration must name its predicted category but remain below the deterministic severe tier until its category-language precision is validated.
- R8. One analyzed segment must produce one incident with a primary category and addressable secondary harm labels, probabilities, support states, and spans.
- R9. Deterministic findings must retain their category and provenance when a model supports them, and model failure must not prevent deterministic text or audio analysis.
- R10. When semantic analysis is unavailable, the result must be marked as incomplete coverage and must not present an affirmative clean or no-harm verdict.
- R11. The same contract must accept English, Romanized Hinglish, and Devanagari Hindi without different dashboard workflows.
- R12. Every analyzed audio segment must retain the runtime language information produced by ASR rather than discard it.
- R13. The semantic interface must accept the current segment plus up to two preceding turns; audio supplies prior transcript segments and standalone text supplies an empty context list.

**Development corpus, benchmark, and annotation**

- R14. The project must create a 2,000-example manually reviewed gold development corpus for fine-tuning, development evaluation, error analysis, and annotation research.
- R15. A pilot annotation batch must establish throughput, staffing, and a completion forecast before full annotation begins; a shortfall must reduce claims rather than silently lower review quality.
- R16. Production promotion must use a separate frozen benchmark whose total size is derived from a declared minimum positive count per category-language slice; underpowered slices must be marked inconclusive and non-gating.
- R17. Each reviewed example must record language form, zero or more harm labels, clean or ambiguous status where applicable, and whether profanity is present.
- R18. Each harmful label must link to one or more evidence spans in the current segment so overlapping and multi-label harm remain representable.
- R19. Each example may retain up to two preceding turns when licensed and available, while evidence spans remain anchored to the current segment.
- R20. Examples must come from compatible licensed public research data and team-authored difficult cases; private messages, undisclosed scraping, and personally identifying information are prohibited.
- R21. Automated PII detection plus mandatory reviewer redaction must gate every example, and raw-corpus access must be limited to the annotation team.
- R22. Every example must record machine-checkable source lineage and redistribution status.
- R23. Team-authored examples are original utterances written by fluent speakers; template- or model-generated text is synthetic and must remain separately identifiable.
- R24. Synthetic examples may fill development gaps but must not enter the frozen evaluation benchmark.
- R25. Annotation operations must define exposure rotation, opt-out, escalation, and support for reviewers handling threats, sexual harassment, and self-harm content.

**Training, evaluation, and promotion**

- R26. The research system must fine-tune an existing multilingual encoder and include an explicit trainable span-prediction objective; attention or token weights alone do not satisfy evidence-span output.
- R27. Rules-only, the TF-IDF ablation, the imported baseline, and the project-trained model must be compared on the same leakage-controlled partitions where their label support permits comparison.
- R28. A frozen projection table must map rule categories and binary TF-IDF output onto the five-label contract; systems without a label output are unscored on that slice rather than counted as negatives.
- R29. Imported-model training corpora must be recorded where disclosed, and overlapping benchmark sources must be excluded from gating comparisons or marked contaminated.
- R30. Evaluation must report precision, recall, macro-F1, calibration, and interval estimates separately for every harm label and language form.
- R31. Evaluation must include a held-out subset transcribed by the project's ASR path and report written-text and ASR-transcript results separately.
- R32. Evaluation must report the benign-profanity false-positive rate for each language form.
- R33. Evaluation must compare segment-only and two-turn-context inputs and must measure evidence-span quality separately from category classification.
- R34. Overall binary harm detection on ADIMA must be reported separately as an external audio benchmark when licensing permits; ADIMA must not be used to claim five-label or span quality.
- R35. Promotion criteria must be recall-first for threats and self-harm encouragement, moderately recall-first for identity attacks and sexual harassment, and balanced for demeaning or insulting language.
- R36. Numerical promotion thresholds must be preregistered before any baseline or candidate is run on the frozen benchmark and must include absolute quality floors, not only improvement over the imported model.
- R37. The frozen benchmark may be used for one final promotion decision per declared model release; subsequent tuning requires development data or a newly frozen test set.
- R38. Training, evaluation, ablations, and failure analysis of the project-trained model are committed research deliverables even when it does not pass production promotion.

**Dashboard transparency**

- R39. Every result must identify the active semantic provider and version in secondary metadata near the analysis identifier; unavailable semantic analysis must read as rules-only with incomplete coverage.
- R40. Every incident must carry a span kind of localized phrase or whole segment, and whole-segment evidence must render differently from exact rule matches with an inline limitation.
- R41. Policy severity and action remain visually primary; category evidence and model probability remain secondary incident detail.

### Delivery Milestones

- **Tier 1 — imported-model demo:** R1–R13 and R39–R41. This is independently shippable and remains useful if annotation slips.
- **Tier 2 — reviewed data assets:** R14–R25. The 2,000-example development corpus and the separately powered benchmark have distinct roles.
- **Tier 3 — project-trained research model:** R26–R35 and R38. Training and honest evaluation are complete whether the candidate wins or loses.
- **Tier 4 — conditional production promotion:** R36–R37. This tier occurs only if the project-trained model passes the preregistered gate.

### System Lifecycle

```mermaid
flowchart TB
  A["Imported pretrained demo baseline"] --> B["Stable multi-label provider contract"]
  C["2,000-example reviewed development corpus"] --> D["Project-trained multilingual harm and span model"]
  E["Separately powered frozen benchmark"] --> F["Rules, ablation, imported, and project-model comparison"]
  B --> F
  D --> F
  G["ADIMA external binary audio benchmark"] --> F
  F --> H["Research report delivered"]
  F --> I{"Preregistered promotion gate passed?"}
  I -->|"No"| J["Imported model remains default"]
  I -->|"Yes"| K["Project-trained model becomes default"]
```

### Key Flows

- F1. Imported-baseline analysis
  - **Trigger:** A user submits text or audio.
  - **Steps:** Audio is transcribed into timed segments with language retained; rules and the imported provider analyze each segment; policy applies the model-only severity cap and incomplete-coverage behavior.
  - **Outcome:** The dashboard shows contextual harm results with provider provenance and explicit span kind.
  - **Covers:** R1–R13, R39–R41.
- F2. Reviewed-data creation
  - **Trigger:** Curators select a licensed or team-authored candidate example.
  - **Steps:** PII screening and redaction run first; reviewers assign language, labels, profanity status, spans, and allowed context; source and license fields are recorded; development and final-benchmark membership remain separate.
  - **Outcome:** The example enters the 2,000-example development corpus, the frozen benchmark, or neither under a traceable source policy.
  - **Covers:** R14–R25.
- F3. Research training and evaluation
  - **Trigger:** The development corpus and evaluation protocol are ready.
  - **Steps:** The project model trains category and span objectives; all comparable systems run through the frozen projection; results break down by category, language, written versus ASR input, context, span quality, and benign profanity.
  - **Outcome:** The team publishes the trained artifact, ablations, limitations, and comparable evaluation record regardless of promotion.
  - **Covers:** R26–R35, R38.
- F4. Conditional promotion
  - **Trigger:** The declared project-model release reaches its one allowed frozen-benchmark evaluation.
  - **Steps:** Results are checked against absolute risk-weighted floors and the imported baseline; a failure preserves the imported default; a pass permits provider replacement.
  - **Outcome:** Production selection remains evidence-based without erasing a valid non-winning research result.
  - **Covers:** R1, R36–R38.

### Acceptance Examples

- AE1. Benign profanity — **Covers R5, R9, R32.** Given "This is fucking amazing," when analysis runs, profanity may appear as a signal but does not become a harm label without contextual evidence, and the case contributes to the benign-profanity false-positive metric.
- AE2. Multi-label harm — **Covers R3, R6, R8, R18.** Given one segment containing an identity attack and a threat, when analysis runs, one incident retains both labels and their evidence while policy selects one displayed severity and action.
- AE3. Uncorroborated model-only threat — **Covers R7, R35.** Given a model-only threat with no deterministic match, when policy runs, the incident names the threat but remains below deterministic severe treatment until validated.
- AE4. Span limitation — **Covers R40.** Given the imported classifier flags an audio segment but cannot localize a phrase, when displayed, the whole segment uses distinct styling and an inline limitation instead of imitating an exact rule match.
- AE5. Unsupported label — **Covers R4.** Given the imported provider has no self-harm-encouragement head, when prediction runs, that label reads not evaluated and is not represented as a negative probability.
- AE6. Provider unavailable — **Covers R9–R10, R39.** Given the model cannot load, when a user submits text or audio, deterministic analysis completes but the result is marked rules-only with incomplete coverage and no affirmative clean verdict.
- AE7. Underpowered slice — **Covers R16, R30.** Given the Hindi self-harm benchmark slice cannot reach its declared minimum positives, when results are reported, the slice is inconclusive and non-gating.
- AE8. Research model misses promotion — **Covers R36–R38.** Given the project-trained model produces useful findings but fails one severe-category floor, when evaluation completes, its artifact and negative result are published while the imported provider remains the demo default.

### Success Criteria

- The default demo no longer depends on the 100-row TF-IDF artifact for contextual harm classification.
- Text and audio use the same five-label semantic contract and continue to produce explainable, timestamped incidents.
- The 2,000-example development corpus is manually reviewed and includes labels, spans, profanity flags, source lineage, license status, and optional context across all three language forms.
- The frozen benchmark reaches declared per-slice minimums or marks underpowered slices as non-gating before results are inspected.
- A project-trained multilingual category-and-span model, its artifact, ablations, and failure analysis are delivered even when it does not replace the imported provider.
- Evaluation reports category-language intervals, written-versus-ASR performance, benign-profanity false positives, calibration, context, span quality, and external ADIMA binary results where permitted.

### Scope Boundaries

- Fine-tuning the project harm classifier is in scope; training ASR or a language model from random initialization is excluded.
- ADIMA is retained only as an external binary audio benchmark; learned acoustic harm classification is deferred and prosody remains a supporting signal.
- Languages beyond English, Romanized Hinglish, and Devanagari Hindi are deferred.
- Model probability does not directly determine severity, enforcement, or punitive action.
- Private data collection, undisclosed scraping, and evaluation on synthetic examples are excluded.
- General dashboard redesign is excluded except for provider provenance, category evidence, and honest span rendering required by R39–R41.

### Dependencies and Assumptions

- At least one imported pretrained classifier must have a compatible license, acceptable local-demo footprint, usable multilingual behavior, and a documented support state for each R3 label.
- Model weight licensing must be checked separately from code licensing; permissive code with restricted training-data terms is common for toxicity classifiers.
- Public source datasets must permit the intended research and redistribution terms; incompatible sources may be evaluated without being redistributed.
- Annotation capacity must be established by pilot measurement under R15 rather than assumed.
- The current semantic-provider seam can be extended, but its binary prediction shape and the single-category `Incident` shape in `backend/contracts.py` must both change before multi-label providers are interchangeable.
- ASR quality on code-switched Hinglish bounds audio-path harm metrics; R31 makes that limitation visible.

### Outstanding Questions

**Deferred to Planning**

- Which imported model satisfies license, offline inference, five-label coverage, multilingual quality, whole-request latency on a multi-segment audio clip, and memory constraints?
- Which multilingual encoder and span-prediction objective should form the project-trained research model?
- How should the 2,000 development examples be allocated across languages, labels, clean cases, ambiguous cases, and multi-label cases?
- What minimum held-out positive count per category-language slice is required, and what total benchmark size does that imply?
- What fraction requires independent double annotation, which agreement statistic is reported, and what separate criterion applies to span-boundary agreement?
- What leakage-control grouping applies, given that both public-corpus provenance and near-duplicate utterances can leak?
- What absolute quality floors and uncertainty bounds form the preregistered promotion gate?
- Does the TF-IDF ablation remain a permanent evaluation leg, or is it reported once and retired?
- What rotation limits, opt-out rights, and support resources apply to annotators working on self-harm and threat content?
- Should provider/version disclosure remain always visible if the demo later becomes a public production service?

### Sources and Research

- `docs/PLAN.md` — prior harm taxonomy, ADIMA evaluation direction, and the superseded transformer-fine-tuning boundary.
- `docs/BACKEND_IMPLEMENTATION_PLAN.md` — earlier deferral of model training and calibrated evaluation.
- `docs/research-paper-update.pdf` and the BCC93 synopsis — carry the earlier profanity framing and model-comparison table that the new evaluation record must correct.
- `README.md` — current 100-row classifier limitation and hybrid policy behavior.
- `backend/semantic.py` — current binary provider and evidence contract.
- `backend/service.py`, `backend/contracts.py`, `backend/config.py` — incident fusion, single-category incident shape, fixed category scores, spans, timestamps, and fallback behavior.
- `backend/asr.py` — `local_files_only` provisioning pattern and the discarded language-detection result.
- `frontend/app.js` — current dashboard consumption of categories, evidence signals, and audio timestamps; provider identity and span kind are not yet surfaced.
- `docs/plans/2026-08-21-0041-feat-staged-multilingual-harm-classifier-review.md` — independent review record whose safety, feasibility, data-governance, evaluation, and UI findings are incorporated in revision 3 while its imported-only product reversal is rejected.
