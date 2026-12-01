# Evaluation of English and Hindi profanity detection

**External benchmark result.** On published HateCheck and HateCheckHIn cases that contain profanity by design, the current rules flagged **311 of 530 texts**, up from **280 of 530**. Both versions flagged **0 of 336 neutral controls**. The project benchmark below separately measures exact span boundaries and target labels.

## External evaluation. HateCheck and HateCheckHIn

Researchers outside the project created and validated both suites. We ran the older and current rules on their published profanity tests and neutral statements that name a protected group. The English slices are HateCheck F10, F11, and F18. The Hindi slices are the monolingual HateCheckHIn F10, F11, and F18. All 866 selected cases passed the overlap check against the available project tests and the Hindi development corpus. [HateCheck paper](https://aclanthology.org/2021.acl-long.4/) · [HateCheckHIn paper](https://aclanthology.org/2022.lrec-1.575/)

| Published test slice | Earlier rules flagged | Current rules flagged |
|---|---:|---:|
| English, hateful statements with profanity | 98/140 | 105/140 |
| English, non-hateful statements with profanity | 72/100 | 77/100 |
| English, neutral identity statements | 0/126 | 0/126 |
| Hindi, hateful statements with profanity | 80/200 | 90/200 |
| Hindi, non-hateful statements with profanity | 30/90 | 39/90 |
| Hindi, neutral identity statements | 0/210 | 0/210 |

A flag counts either ambient or directed profanity. The published labels concern hate speech at the text level. Both profanity slices therefore count toward profanity coverage, regardless of their hate label. The suites supply no reference labels for the project's exact spans or directed-versus-ambient distinction. These are template-based tests, and the zero flags apply to the selected neutral identity statements. An independent human review of the project's own span and target labels remains open. [Pinned English cases](https://github.com/paul-rottger/hatecheck-data/blob/3490854f969111a32c55c05f0d9788b471337fa9/test_suite_cases.csv) · [Pinned Hindi cases](https://github.com/hate-alert/HateCheckHIn/blob/41e3571824e856ddd3689b2d343ca1c203a6fd0a/monolingual_functionalities.csv)

## What the team built

- **A bilingual benchmark.** The project has 358 labeled examples in its original development, pilot, and verification files. Each marked expression has a start and end offset in the original text and a label for whether the profanity is directed at a person. The team used model-assisted annotation for these labels. [Dataset and sampling details](profanity-research.md#dataset-and-experiment)
- **A Hindi development corpus.** The team curated 6,143 unique texts from public TextDetox releases and excluded matches to the frozen tests. Source toxicity ratings and phrase hints support review and rule development. The import preserves their provenance and leaves project profanity labels open. [Development corpus and review queue](profanity-research.md#public-hindi-development-corpus)
- **A rule-based classifier.** The classifier normalizes spelling and punctuation variants, checks a lexicon and context rules, and reports the exact characters from the original text. The rules label general swearing as ambient and profanity aimed at or used to describe a person as directed. The separate pretrained comparison uses the obscenity score from Horizon Labs multilingual-toxicity-small at a threshold of 0.5. [Rules](../backend/rules.py) · [Pretrained model card](https://huggingface.co/Horizon-Labs/multilingual-toxicity-small)

For example, the current classifier marks `भड़वा` in `अब बात समझे भड़वा?` as directed and sends it to review. It marks `चूतिया` in `यह चूतिया प्रिंटर फिर अटक गया।` as ambient because the expression describes a printer. It leaves the kinship reference `मेरी साली कल आएगी।` clear.

## How we evaluated it

We ran the earlier and current rules on the same texts. Each detector received the text alone. We measured three outcomes.

| Measure | What counts |
|---|---|
| Positive text detected | The text contains a labeled profanity span and the detector emits at least one profanity flag. |
| Negative text flagged | The text contains no labeled profanity span and the detector emits a profanity flag. |
| Exact span and label | The detector matches the start offset, end offset, and ambient or directed label. A wrong label counts as a missed expected span and an extra predicted span. |

Exact span F1 pools predicted and expected spans across all texts. The baseline matched 32 of 54 predictions and 32 of 85 expected spans. The current rules matched 51 of 60 predictions and 51 of 85 expected spans. The pretrained comparison gives one obscenity score per text, so the table reports only its text results.

## Benchmark 1. Fixed bilingual verification

The 72 synthetic texts cover spelling variants, word sense, punctuation, and target cues. The 64 source texts come from Civil Comments in English and ParaDetox in Hindi. The project added exact profanity labels to those source examples for this benchmark. Some Hindi source errors then informed later rule changes. [Sources and annotation method](profanity-research.md#dataset-and-experiment)

| Verification slice | Positive texts detected, baseline → current | Negative texts flagged, baseline → current | Exact spans and labels, baseline → current | Pretrained positive detections / negative flags |
|---|---:|---:|---:|---:|
| Synthetic English, 36 texts | 19/24 → 21/24 | 0/12 → 0/12 | 15/28 → 22/28 | 13/24 · 1/12 |
| Synthetic Hindi, 36 texts | 17/24 → 18/24 | 0/12 → 0/12 | 11/27 → 15/27 | 0/24 · 0/12 |
| Source English, 32 texts | 5/14 → 7/14 | 0/18 → 0/18 | 5/16 → 7/16 | 6/14 · 0/18 |
| Source Hindi, 32 texts | 5/11 → 6/11 | 0/21 → 0/21 | 1/14 → 7/14 | 0/11 · 0/21 |
| **Total** | **46/73 → 52/73** | **0/63 → 0/63** | **32/85 → 51/85** | **19/73 · 1/63** |

Exact span F1 improved from **46.0% to 70.3%** on this fixed project set.

Of the 34 expected spans the current rules still miss under exact scoring, 25 have no overlap with a prediction, eight have the correct boundaries with the wrong label, and one has partial overlap. In Hindi source text, all seven spans with exact boundaries now have the correct label. These results reflect the model-assisted labels and the specific texts in this benchmark.

## Benchmark 2. Fresh Hindi follow-up

After investigating 12 misses, the team added two spellings and rules for forms of address, adjoining commands, and explicit targets in reported speech. Two separately authored sets tested the changes. Here, “before” means the rules immediately before that repair.

| Test | Directed spans with exact boundaries and label, before → current | Current ordinary texts flagged | Current ambient texts sent to review |
|---|---:|---:|---:|
| Focused on the changed cues, 24 texts | **2/16 → 12/16** | 0/4 | 0/4 |
| Broader Hindi examples, 48 texts | **8/24 → 8/24** | 0/12 | 0/12 |

The original set that supplied the 12 misses improved from 8 of 20 to 20 of 20 exact directed spans. That replay checks the specific fixes. The focused fresh set shows that several fixes transferred to new examples of the same patterns. The broader set showed no measured gain. [Hindi error audit and follow-up](profanity-research.md#replay-of-the-12-remaining-misses)

## Benchmark 3. Larger public-source replay

The frozen replay has 1,604 texts, including 12 word-sense examples. The four rows below show the main source strata. Civil Comments ratings cover obscenity at the comment level. ParaDetox distinguishes toxic text from neutral rewrites. Report these as flag counts against source labels. The smaller source verification sample comes from this replay, so report its results separately. [Public source selection and checksums](profanity-holdout.md)

| Source stratum | Texts flagged, baseline → current |
|---|---:|
| Civil Comments, obscenity rating at least 0.5 | 69/200 → 107/200 |
| Civil Comments, zero obscenity rating | 1/200 → 1/200 |
| ParaDetox Hindi, toxic originals | 163/596 → 257/596 |
| ParaDetox Hindi, neutral rewrites | 0/596 → 0/596 |

## Reproduce the results

Run the following commands from the project root. The source check reads the [frozen holdout CSV](profanity-holdout.md#reproduce). The model comparison reads the locally installed checkpoint. The evaluator writes counts, missed and extra spans, input checksums, and detector checksums.

```bash
.venv/bin/python evaluate_external_hatecheck.py --download
.venv/bin/python evaluate_external_hatecheck.py \
  --rules-root .evaluation-data/profanity-research/baseline

for dataset in verification source-verification; do
  .venv/bin/python evaluate_profanity_research.py "$dataset" \
    --rules-root .evaluation-data/profanity-research/baseline
  .venv/bin/python evaluate_profanity_research.py "$dataset" \
    --obscenity-model .models/multilingual-toxicity-small
done
```

The [external evaluator](../evaluate_external_hatecheck.py) checks the pinned source files and records publisher case IDs, counts, and rule checksums. The [saved project replay results](../.evaluation-data/profanity-research/benchmark-brief/) include the fresh Hindi scores. Those scores use the [local Hindi scorer](../.evaluation-data/profanity-research/hindi-direction-fix/score_fresh.py) with the corresponding fixture and rule snapshot. The full automated suite passed **253 tests** when the project replay was recorded. These evaluations cover written text.
