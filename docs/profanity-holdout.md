# Hindi and English profanity holdout

The updated lexical detector scored 1,604 source examples. The 80 synthetic development examples did not enter this run. The script also excludes normalized exact matches to the demo training CSV and the prior multilingual challenge files. The detector received the source text. It did not receive labels or source metadata.

## Sources and selection

- **English comments.** The Civil Comments test split has human obscenity ratings. The script samples 200 comments with a rating of at least 0.5 and 200 with a rating of zero. It uses seed 42 and excludes duplicate text, obvious contact strings, and comments containing the focus term. A rating describes the whole comment. The test uses it as a reference for broad lexical coverage. [Civil Comments, CC0](https://huggingface.co/datasets/google/civil_comments)
- **Hindi pairs.** The public Hindi ParaDetox test split contains 600 toxic inputs paired with human-written neutral rewrites. Four focus pairs are reserved for the word-sense test. The remaining 596 pairs passed the distinct-text and Devanagari filters. The source labels distinguish toxicity and detoxification. They do not identify profanity spans. The source test card gives no license, so the CSV remains local. [ParaDetox test data](https://huggingface.co/datasets/textdetox/multilingual_paradetox_test) · [Annotation paper](https://aclanthology.org/2025.coling-main.535/)
- **Word senses.** Four Civil Comments posts use `prick` as an insult. Their human ratings apply to the whole post. Four Hindi ParaDetox originals use `साला` profanely, and the human rewrites remove that word. The occurrence labels for those eight rows reflect a contextual reading of the source text. The remaining four focus rows come from published sense examples and a kinship excerpt. These include the use of `prick` for a needle sensation, `साला` for a wife's brother and in an expression of age, and `साला` as an intensifier. [Prick, Wiktionary revision](https://en.wiktionary.org/w/index.php?title=prick&oldid=95605462) · [साला, Wiktionary revision](https://en.wiktionary.org/w/index.php?title=%E0%A4%B8%E0%A4%BE%E0%A4%B2%E0%A4%BE&oldid=87999334) · [IIT Bombay Hindi Shabdamitra](https://www.cfilt.iitb.ac.in/hindishabdamitra/beginner/%E0%A4%B8%E0%A4%BE%E0%A4%B2%E0%A4%BE) · [Kinship excerpt](https://sahityapedia.com/post/281698/)

## Results

| Slice | Reference label | Detector flagged |
|---|---|---:|
| English comments | Obscenity rating ≥ 0.5 | 69/200 |
| English comments | Obscenity rating = 0 | 1/200 |
| Devanagari Hindi pairs | Toxic original | 162/596 |
| Devanagari Hindi pairs | Neutral rewrite | 0/596 |
| English `prick` | Ordinary sense | 0/1 |
| English `prick` | Profane sense | 0/4 |
| Hindi `साला` | Ordinary sense | 0/2 |
| Hindi `साला` | Profane sense | 0/5 |

The result for a focus row requires a profanity span on the exact target. Some rows contain other swear words that the detector did flag. The one English zero-rating disagreement contains the word `fucking`. The detector found the word. The human obscenity score was zero. The Hindi results measure how often profanity appeared among toxic originals and their rewrites. They cannot establish Hindi profanity recall because many original sentences can be toxic through other means.

## Reproduce

The local data and predictions are under `.evaluation-data/profanity-holdout/`. Run `python evaluate_profanity_holdout.py` to score the frozen CSV again. Scoring requires no extra dependencies or downloads. The holdout SHA-256 is `5e27c0fc783010313c71e033eb5d6799472c05b74455d81b88b1bc9408f5f324`.

To rebuild the CSV, save the pinned [Civil Comments test Parquet](https://huggingface.co/datasets/google/civil_comments/resolve/f2970eb3a55777454c94069077cc8d9b5866312d/data/test-00000-of-00001.parquet) as `english.parquet` and the pinned [ParaDetox Hindi test Parquet](https://huggingface.co/datasets/textdetox/multilingual_paradetox_test/resolve/6b7c50a063cbc902f3260532fd1d38045b2cbb29/data/hi-00000-of-00001.parquet) as `hindi.parquet` in the same directory. Run `python evaluate_profanity_holdout.py --source-dir /path/to/sources` with PyArrow installed. The script verifies both source checksums before preparing the CSV.
