# Hindi and Hinglish development evaluation

## Data

- **TRAC-1 sample.** 300 labeled Facebook posts and comments from the official Hindi development file. The sample contains 50 examples for each combination of script and source label. The source labels are overt aggression (OAG), covert aggression (CAG), and non-aggression (NAG). This evaluation uses OAG and CAG as a broad positive label. The source does not label direct threats or distinguish benign profanity. [Corpus paper](https://aclanthology.org/L18-1226/) · [Pinned source file](https://github.com/kmi-linguistics/trac-1/blob/cc0ec40468e2bbe9549c30ee8d016424479cd9bf/hindi/agr_hi_dev.csv)
- **Threat and false-positive cases.** 26 scenarios, each written in Devanagari Hindi and Roman-script Hindi or Hinglish. Each script has nine direct threats, five reported or quoted threats, five harmless uses of violent words, three cases of benign profanity, two direct insults, and two ordinary messages. Five pairs repeat cases from the earlier smoke test. The remaining 21 pairs contain new synthetic text. The labels reflect whether the speaker directs harm at someone. An example that reports or quotes a threat is negative for this test. [Challenge CSV](../backend/data/hindi_hinglish_challenge.csv)

The workshop identifies the TRAC-1 dataset as CC BY-NC-SA 4.0. The GitHub repository displays Apache-2.0. This evaluation follows the workshop's dataset terms for noncommercial research. The script writes the derived sample to the local `.evaluation-data` directory, which Git ignores. [Workshop dataset terms](https://sites.google.com/view/trac1/shared-task) · [Source repository](https://github.com/kmi-linguistics/trac-1)

The sample uses a fixed random seed. The script removes normalized exact duplicates and texts with conflicting source labels. It also excludes exact matches to the demo training CSV and both challenge sets. It filters obvious handles, URLs, and phone-like strings. Names and other identifiers may remain. No human reviewer checked the sample. The script groups Devanagari rows by script and requires at least two Romanized Hindi markers for the Latin-script group. That group includes Romanized Hindi and Hinglish. The script does not verify code-switching.

## Results

Both systems received identical text and used the same deterministic rules. The TF-IDF model used its stored threshold of 0.55. The multilingual model used its existing threshold of 0.5. This run used the existing weights and policy. It evaluated written text and did not test the speech recognizer.

### Threat and false-positive cases

| Script | Model | Direct threats flagged as harm | Direct threats labeled threat | Reported threats flagged | Harmless uses of violent words flagged | Benign profanity flagged |
|---|---|---:|---:|---:|---:|---:|
| Devanagari | TF-IDF | 0/9 | 0/9 | 0/5 | 0/5 | 0/3 |
| Devanagari | Multilingual | 5/9 | 5/9 | 2/5 | 2/5 | 0/3 |
| Roman | TF-IDF | 4/9 | 0/9 | 1/5 | 1/5 | 0/3 |
| Roman | Multilingual | 1/9 | 1/9 | 1/5 | 3/5 | 0/3 |

### TRAC-1 aggression labels

| Script | Model | Aggressive rows flagged | Non-aggressive rows flagged | Positive-class F1 | Rows over model limit |
|---|---|---:|---:|---:|---:|
| Devanagari | TF-IDF | 1/100 | 0/50 | 0.020 | 0 |
| Devanagari | Multilingual | 2/100 | 1/50 | 0.039 | 9 |
| Roman | TF-IDF | 68/100 | 22/50 | 0.716 | 0 |
| Roman | Multilingual | 10/100 | 1/50 | 0.180 | 2 |

For the multilingual model, the API used rules alone on rows over 256 tokens. Those rows remain in the totals. The F1 scores describe this balanced sample and its aggression labels. The source labels, uncertain training overlap, and script filter limit what these scores say about production harm detection. The synthetic cases still need review by fluent speakers before use in a benchmark.

## Reproduce

From the repository root, use the environment with the dependencies and both model files installed. See the [model setup](../README.md#multilingual-model).

```bash
.venv/bin/python evaluate_hindi.py
```

Use `--trac-file /path/to/agr_hi_dev.csv` to run offline with a local copy of the pinned source. The script checks the source checksum before it samples rows. It writes the TRAC-1 sample, counts by script and case type, and paired predictions to `.evaluation-data/hindi-hinglish/`. The paired prediction files contain case IDs, labels, and outputs. They omit the source text.

The local TF-IDF artifact used for this run has SHA-256 `5b6411976758c49e67bb64138a5112f54197af45e005758a5ebce56f564d2fcd`. The multilingual model uses revision `4742b1ba339a57dfd0af47c47bcb51dda7a39441`.
