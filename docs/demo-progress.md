# Multilingual harm detection demo

Progress recorded on 16 November 2026.

## Working demo

- The multilingual demo is the default launch. From the repository root, run `python -m backend.app` in the project environment. Paste text, upload a WAV file, or record from the microphone. [Launch instructions](../README.md#install-and-run) · [Local demo](http://127.0.0.1:5002/)
- Faster-Whisper `large-v3-turbo` transcribes audio locally. The rules and the Horizon Labs multilingual classifier then analyze the same text or transcript segment. Rules detect profanity and other explicit harm. The classifier can supply evidence for demeaning insults, threats, and identity attacks. The policy assigns severity. A model-only finding normally starts at 60. [Analysis service](../backend/service.py)
- The profanity rules use nearby words to distinguish person-directed uses of `prick` from ordinary uses such as a needle prick. Hindi rules distinguish kinship uses of `साला` from profane uses. They can recognize an exclamation such as `साला लिफ्ट फिर बंद हो गई` after transcription drops the comma. [Context rules and examples](profanity-evaluation.md#context-for-ambiguous-words)

## Dataset work and checks

- Compared the character TF-IDF and logistic regression baseline with the multilingual classifier on the same 300 labeled TRAC-1 examples and 52 Hindi and Hinglish challenge examples. The challenge covers direct threats, reported threats, harmless uses of violent words, and false positives. [Hindi and Hinglish evaluation](hindi-hinglish-evaluation.md)
- Built a separate source-based evaluation of 1,604 Hindi and English examples from public text and sense references. The source labels describe obscenity or toxicity at the text level. The focused word-sense rows check the target word in context. [Source holdout](profanity-holdout.md)
- Reran the 21 synthetic word-sense test examples. The rules found all 5 English and all 4 Hindi profane uses and left all 12 ordinary uses clear. The earlier source replay caught 3 of 4 English insults and 3 of 5 Hindi profane uses. These counts apply to the listed examples. [Context evaluation](profanity-evaluation.md#context-for-ambiguous-words)

## Human feedback

1. Open a new **Model-only · Needs review** flag in the [local flag log](http://127.0.0.1:5002/flags.html#flag-log).
2. Choose a category or **No harm / ordinary use**. Select **Save example**. Reopen the same flag to correct its label.
3. Select **Download reviewed examples (JSONL)** to export the dataset. Each row includes the full analyzed text or transcript segment, the human label, the model's original category and version, and the input type.

The demo keeps flag history and saved reviews in `instance/flags.sqlite3`. The default launch and the app factory use the same file. Rerun older analyses to make their model-only flags eligible for review. Rule updates, model training, and independent evaluation are separate steps. [Feedback storage](../backend/flag_history.py)

Browser testing verified that a live model-only threat could be labeled, corrected, reopened after a reload, and downloaded as one row. The test used a temporary database. At the time of this record, the local feedback dataset had zero saved reviews. The automated suite passed 115 tests. [API tests](../tests/test_api.py)
