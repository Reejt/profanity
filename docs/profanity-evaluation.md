# Devanagari Hindi and English profanity detection

The [challenge CSV](../backend/data/profanity_challenge.csv) contains 80 synthetic sentences. Each language has 20 positive and 20 negative examples. A positive example has an expected text span. Quoted and non-targeted profanity count as positive. An insult or threat without a swear word can be negative for this task. A false flag means the detector marked a negative example as containing profanity.

The [lexicon](../backend/data/lexicon.json) includes selected English words and Devanagari spellings informed by the Romanized Hindi list. It also includes project-authored variants, compounds, spellings, and masks. The source lists belong to Shutterstock, Inc., under CC BY 4.0. The Hindi source uses Roman script. [Pinned source](https://github.com/LDNOOBW/List-of-Dirty-Naughty-Obscene-and-Otherwise-Bad-Words/tree/5faf2ba42d7b1c0977169ec3611df25a3c08eb13) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Development results

| Detector | English caught | English false flags | Devanagari caught | Devanagari false flags |
|---|---:|---:|---:|---:|
| Previous lexicon | 5/20 | 0/20 | 0/20 | 0/20 |
| Pretrained obscenity output, threshold 0.5 | 13/20 | 1/20 | 0/20 | 0/20 |
| Updated lexical detector | 19/20 | 0/20 | 19/20 | 0/20 |

All 38 positive matches from the updated detector matched the expected original spans. The pretrained comparison used the `obscene` output of the existing pinned multilingual model. This output supplies a sentence score and has no text spans. [Multilingual model card](https://huggingface.co/Horizon-Labs/multilingual-toxicity-small)

The lexical-only run missed `prick` as an insult and `साला` as an exclamation. Both words also have common literal uses. The detector leaves those forms out of the unconditional list. The detector checks Unicode word boundaries, including Devanagari vowel marks. It recognizes selected masks and separates clear mentions of the Chutia community from a swear word with the same spelling. [Assam government reference](https://personnel.assam.gov.in/sites/default/files/swf_utility_folder/departments/personnel_webcomindia_org_oid_3/menu/document/eo._abp.674664.81_dated_17.02.2026.pdf)

The challenge examples guided development. Use a separate, human-labeled set of natural Hindi and English text to estimate accuracy. That set should include literal and profane uses of the same ambiguous word, with the exact swear word marked. Audio needs a separate evaluation because speech recognition can change the word before the detector receives it.

## Rerun

Run the challenge from the repository root:

```bash
python evaluate_profanity.py
```

## Context for ambiguous words

The context rules check for person-directed language around `prick`. They look for an insult, direct address, or exclamation around `साला` and `साले`. Without punctuation, the exclamation rule also checks whether a device is the subject of a failure statement. The rules preserve the exact original text span and use the existing directed and ambient profanity categories.

The [21 development examples](../backend/data/profanity_context_dev.csv) include literal needle uses, common kinship references, and Hindi exclamations with and without punctuation. The [21 synthetic test examples](../backend/data/profanity_context_test.csv) are separate from development. The test file stayed fixed during implementation. Its SHA-256 is `3f534c4da38158e4c7cacae164f14a224c0b8161f46119bfd5571390b7aa3c30`.

| Evaluation | Profane targets caught before → after | Ordinary targets falsely flagged before → after |
|---|---:|---:|
| Synthetic test, English | 0/5 → 5/5 | 0/6 → 0/6 |
| Synthetic test, Hindi | 0/4 → 4/4 | 0/6 → 0/6 |
| Source replay, English | 0/4 → 3/4 | 0/1 → 0/1 |
| Source replay, Hindi | 0/5 → 3/5 | 0/2 → 0/2 |

The source replay uses the previously inspected [source holdout](profanity-holdout.md). Three profane uses still escape detection. They include a slash-separated English insult and two Hindi uses inside a sentence. The small test measures the covered constructions.

```bash
python evaluate_profanity_context.py
python evaluate_profanity_context.py --replay-source
```
