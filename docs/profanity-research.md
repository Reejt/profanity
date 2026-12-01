# English and Devanagari Hindi profanity detection

17 November 2026

The first bilingual rule revision found profanity in **52 of 73 positive examples**, up from **46 of 73**, across two verification sets. Neither version flagged any of the 63 negative examples in those sets. That revision got the exact text span and direction right for **46 of 85 marked spans**, up from **32 of 85**. The [evaluation brief](profanity-benchmark.md) gives the latest results after the Hindi follow-up fixes.

## What changed

- The lexicon covers more English compounds, masks and idioms, and more Devanagari spellings and inflections. Context distinguishes ordinary senses of words such as `prick`, `bitch`, `साला` and `साली` from profane uses.
- The rules check wording next to each swear word. An imperative like `Fuck off` and the intensifier in `Get the fuck off the bus` get different labels. In Hindi, `तुम तो पक्के चूतिये हो` is directed, while `इस साले सर्वर ने आज फिर जवाब दे दिया` is ambient. A literal kinship reference such as `अरे साली कल आने वाली है` receives no profanity flag.
- A profanity incident still highlights the original characters. The rule keeps its existing review or monitor policy based on whether the speech is directed or ambient. The new research evaluator separately scores the existing multilingual model's obscenity output at 0.5. The model output is a sentence flag and has no span or direction label.

## Dataset and experiment

The [dataset directory](../backend/data/profanity_research/) contains 358 rows across five files. Each label marks the shortest complete swear word or idiom with zero-based, half-open Unicode code-point offsets. A span is **directed** when it is used as an epithet or hostile expression aimed at or describing a person. **Ambient** covers exclamations, intensifiers, vulgar idioms and mentions of a swear word. Negative rows can contain ordinary uses of ambiguous words or offensive language without profanity.

| Dataset | English | Hindi | Role |
|---|---:|---:|---|
| Development | 42 | 36 | Rule design and regression tests |
| Synthetic pilot | 40 | 40 | Separate first pass; errors informed the next revision |
| Source pilot | 32 | 32 | First source-text sample; errors informed the next revision |
| Synthetic verification | 36 | 36 | Separately authored examples frozen before final rule scoring |
| Source verification | 32 | 32 | Separate draw with exact span labels, frozen before scoring |

The synthetic sets vary word sense, target, spelling and punctuation, including written cases resembling unpunctuated transcripts. The functional slices follow the evaluation idea in [HateCheck](https://aclanthology.org/2021.acl-long.4/) and [Multilingual HateCheck](https://aclanthology.org/2022.woah-1.15/); those papers evaluate hate speech, and their labels were not reused here. A language model authored each synthetic verification set separately from rule development and assigned the source span labels without detector predictions. There is no human or inter-annotator agreement measurement. A word-boundary check exposed one incorrect English pilot offset, which was corrected before the final replay.

The source samples use the existing frozen [Civil Comments and Hindi ParaDetox replay](profanity-holdout.md). Sample 16 English rows from each reference rating stratum, then 16 complete Hindi toxic/neutral pairs from the remaining pair IDs, in CSV row order. Use one Python `random.Random(20261117)` instance for the pilot (English obscenity, English zero obscenity, then Hindi pairs) and repeat with seed `20261118` for verification, excluding every pilot source ID. The earlier word-sense focus examples are excluded from both samples. The source annotation files contain lookup keys and offsets only; the evaluator joins them to the checksum-verified local CSV. No normalized exact text is shared across the five new datasets.

## Verification results

A positive text is detected when a rule supplies at least one profanity span. The span column requires matching both boundaries **and** ambient or directed category. Wrong direction therefore counts as a miss for the expected category and as an extra labeled prediction. Fractions in the table are counts, not estimates of performance on all English or Hindi.

| Fresh set | Positive texts: before → after | Negative texts flagged: before → after | Exact span and direction: before → after | Model: positive / negative flags |
|---|---:|---:|---:|---:|
| Synthetic English | 19/24 → 21/24 | 0/12 → 0/12 | 15/28 → 22/28 | 13/24 · 1/12 |
| Synthetic Hindi | 17/24 → 18/24 | 0/12 → 0/12 | 11/27 → 15/27 | 0/24 · 0/12 |
| Source English | 5/14 → 7/14 | 0/18 → 0/18 | 5/16 → 7/16 | 6/14 · 0/18 |
| Source Hindi | 5/11 → 6/11 | 0/21 → 0/21 | 1/14 → 2/14 | 0/11 · 0/21 |

A review after the first verification run prompted additional medical, animal, kinship and direct-address regression cases. The replay lost one Hindi synthetic vocative after narrowing the kinship rule. The verification cases and labels stayed fixed, and the source results were unchanged.

On the broader 1,604-row replay, English flags rose from **69 to 107 of 200** comments with obscenity ratings ≥ 0.5, while the zero-rating slice stayed at **1 of 200**. Hindi flags rose from **163 to 256 of 596** toxic originals, while **0 of 596** neutral rewrites were flagged before and after. The source ratings apply to full comments, and the Hindi originals can be toxic without profanity. These results measure flag coverage against proxy labels. The 128 source diagnostic rows come from this replay, so the two results should not be combined or treated as independent.

## What the project can claim

We built a bilingual benchmark with annotated profanity spans and a repeatable comparison between rules and a pretrained model. The rules caught more profanity in both languages on the fresh tests, while the model's obscenity head at 0.5 missed all 35 positive Hindi verification texts. The [model card](https://huggingface.co/Horizon-Labs/multilingual-toxicity-small) reports training on Civil Comments and translated comments, so the English source comparison is in-domain for the checkpoint.

For source Hindi, exact boundaries improved from **6 to 7 of 14** spans, and **2 of 14** had both exact boundaries and the correct direction. There was also one unmatched Hindi offset in a positive source text.

## Audit of Hindi direction on source text

The audit traced the same 32 texts to the original sentence and neutral rewrite fields of the published Hindi ParaDetox Parquet. The file matched the pinned SHA-256, and every scored text matched the source after the existing whitespace trim, which affected three rows. Two independent model runs labeled the shuffled texts with the pair IDs, original labels, and detector predictions hidden. Each run marked character offsets and direction and recorded disputed uses separately. [Pinned Hindi Parquet](https://huggingface.co/datasets/textdetox/multilingual_paradetox_test/resolve/6b7c50a063cbc902f3260532fd1d38045b2cbb29/data/hi-00000-of-00001.parquet)

| Outcome for the 14 originally marked spans | Baseline | Revised |
|---|---:|---:|
| Exact boundaries and correct direction | 1 | 2 |
| Exact boundaries and wrong direction | 5 | 5 |
| Partial overlap with a detected span | 1 | 1 |
| No overlap with a detected span | 7 | 6 |

The two blind passes agreed on exact spans and direction in **30 of 32 texts**. Both independently identified the same **five spans across three texts** that the original labels mark as directed and the revised detector calls ambient. The passes differed on whether a general insult counted as profanity in two texts. Both also chose a longer span for one idiom than the original annotation did. At least one failure is specific enough for a regression case: on ParaDetox pair **195**, the revised rules find the whole profanity span but miss the address particle immediately before it. The original labels remain the reference for the published benchmark. The blind passes are an audit of label sensitivity and use model judgments.

The local Python audit reruns both frozen detector versions and measures exact boundaries, direction on matching spans, and character overlap. A paired permutation test swaps detector versions within whole ParaDetox pairs. The gain in positive texts rests on **one changed pair** under each reference, so this sample offers little evidence about the size of the gain beyond these examples. Character overlap is reported separately alongside the stricter exact span measure. [SemEval span evaluation](https://aclanthology.org/2021.semeval-1.6/) · [Paired permutation tests in NLP](https://arxiv.org/abs/2205.01416)

For independent validation, two fluent Hindi annotators can mark the shortest profane expression and its target in Label Studio while blind to the predictions and to each other. A third annotator can adjudicate disputed senses, idiom boundaries, and unclear targets. On a fresh set frozen before any rule changes, compare both versions against those adjudicated labels and count any ordinary or ambient text newly sent to review. The result needs reproducible gains in exact directed spans on those examples, with the tolerance for extra review flags decided before scoring. [Label Studio text span template](https://labelstud.io/templates/named_entity.html)

The [local audit results](../.evaluation-data/profanity-research/direction-audit/results.json) include checksums, scores for each set of labels, and paired counts. The same folder holds the annotation packet and both submissions. To reproduce this historical audit, run the command below from the repository root. The last argument selects the rule snapshot from before the direction fix.

```bash
uv run --with pyarrow==26.0.1 --python .venv/bin/python python \
  .evaluation-data/profanity-research/direction-audit/audit.py \
  . .evaluation-data/profanity-research/hindi-direction-fix/before
```

## Follow-up fix for Hindi direction

The rules already found the correct text for the five spans in the audit. The direction checks missed Hindi forms of address, including `बे` and `समझे`, and lost cues at commas and quotation marks. The rules now also check for an explicit personal description, a reported reaction with a repeated epithet, or a nearby question that identifies a person as the target. The same five source spans now have the directed label at their original offsets. The other nine source labels have the same scores as before the fix, and all 21 negative source texts remain clear.

Three separately authored synthetic sets added 84 Hindi examples. The second set stayed blind through the direction changes and included 20 directed spans. Exact spans with the correct direction increased from **6 to 8 of 20** on that set. The first set informed refinements to commands and quoted speech. The final pass across all three sets flagged **0 of 24 ordinary texts**, compared with 5 before the fix. No ambient text went to review after the fix, compared with 2 of 24 before it. The ordinary-use checks cover surnames, community names, and kinship. The labels are model-authored. [Local scores and fixtures](../.evaluation-data/profanity-research/hindi-direction-fix/)

## Replay of the 12 remaining misses

The 12 misses occurred in 11 texts. The rules omitted two spellings, `चुतिए` and `चूतियो`. They found the exact boundaries of the other ten spans and labeled each one ambient. The rules now recognize both spellings and use forms of address, paired commands, and clear references to a person in attributed speech. All 20 directed spans in that set now match the original labels and offsets. A denied use of a swear word and an exclamation about a failed device stay ambient in the regression tests.

Two independently authored sets tested the fix on new examples. On the set that tested the changed cues, the number of directed spans with exact boundaries and the correct label rose from **2 to 12 of 16**. On the broader set, the number stayed at **8 of 24**. Across both new sets, the rules flagged **0 of 16 ordinary texts** and sent **0 of 16 ambient texts** to review. The sets use model-authored labels. [Local replay scores and fixtures](../.evaluation-data/profanity-research/hindi-clear-misses/)

## Public Hindi development corpus

The local development corpus adds **6,143 unique texts** for finding missing spellings, missed targets, and false flags. It uses the Devanagari filter from the earlier evaluation and includes eligible code-mixed texts. Each record retains the publisher's row index and original label or phrase hints.

| Source | New texts | Publisher labels |
|---|---:|---|
| TextDetox Hindi toxicity split | 4,767 | Toxicity for the whole text |
| TextDetox Hinglish toxicity split, Devanagari filter | 978 | Toxicity for the whole text |
| TextDetox Hindi toxic spans | 398 | Negative words and phrases suggested by GPT-4 |

The import checked downloaded file hashes and excluded copies of all 600 frozen ParaDetox pairs and the available project fixtures. The overlap check ignores differences in case, Unicode compatibility forms, punctuation, and spacing. It removed 720 source rows that matched protected text. Duplicate development texts retain all their source references. Both publisher cards list OpenRAIL++. The downloaded source files and generated text stay in the Git-ignored evaluation folder. [TextDetox toxicity dataset](https://huggingface.co/datasets/textdetox/multilingual_toxicity_dataset) · [TextDetox span dataset](https://huggingface.co/datasets/textdetox/multilingual_toxic_spans)

The detector flagged at least one profanity span in 374 texts. The queue holds 3,082 texts. It ranks 288 texts that contain a source phrase hint with no overlapping profanity flag ahead of broader label disagreements. It also includes cases where a source phrase overlaps general swearing and the target needs review. Source toxicity and phrase hints leave both the profanity label and its target open. Keep reviewed labels in a separate file keyed by the record ID.

A blind model review marked 20 candidate profanity spans in a sample of 32 texts from the 288 priority cases. The detector had no overlapping span for 14 candidates. It found the exact words for five more candidates and assigned a different direction. These counts describe a sample selected for likely misses and use model judgments. The [sample results](../.evaluation-data/hindi-development-corpus/review-sample-results.json) preserve the record IDs and offsets for a human check.

```bash
uv run --with pyarrow==26.0.1 --python .venv/bin/python python prepare_hindi_development.py --download
```

The local [development corpus](../.evaluation-data/hindi-development-corpus/development.jsonl), [review queue](../.evaluation-data/hindi-development-corpus/review-queue.jsonl), and [build summary](../.evaluation-data/hindi-development-corpus/summary.json) preserve the data, detector outputs, and input checksums.

## Reproduce

Run these from the repository root. The synthetic evaluation needs only Python. The source evaluation also requires the local `holdout.csv` prepared as described in the [source replay instructions](profanity-holdout.md#reproduce).

```bash
python evaluate_profanity_research.py verification
python evaluate_profanity_research.py source-verification
python evaluate_profanity_research.py verification --obscenity-model .models/multilingual-toxicity-small
python -m pytest -q
```

The evaluator emits per-language and per-slice counts, false flags, missed and extra labeled spans, and checksums. The working copy's baseline predates this session's changes and includes the previous local research edits. It is saved under `.evaluation-data/profanity-research/baseline`; use `--rules-root .evaluation-data/profanity-research/baseline` to rerun the comparison locally. The same directory contains the before and after JSON reports and the first verification results before the code review fixes. It contains no exported meeting or browser data.
