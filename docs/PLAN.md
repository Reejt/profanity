# Harm Detection in Audio Conversations — Build Plan

Group BCC93 · MIT ADT University · v2 rebuild for Round 2

---

## 1. The reframe

The current system asks **"did someone say a bad word?"** That is the wrong question:

| Utterance | Profanity | Actual harm |
|---|---|---|
| "This is fucking amazing." | maximum | none |
| "Nobody would miss you if you were gone." | none | maximum |

Every profanity detector scores these backwards. We score **harm** instead, using profanity as one signal among four rather than as the target.

This is not a metric we invented — moderation taxonomies already tier mild profanity → *directed* insults → threats and slurs, and treat "directed profanity" as its own category. We are implementing an established severity framework that detection systems routinely ignore.

**Scope:** English + Hinglish (Hindi-English code-mixed). Hinglish is in scope because we are native code-switchers with access to data and intuitions that published systems lack.

---

## 2. The four signals

| Signal | What it catches | How | Cost |
|---|---|---|---|
| **Lexical** | explicit profanity, slurs | normaliser + tiered wordlist (EN + romanised HI) | text file, no ML |
| **Semantic** | abuse with no profanity | char n-gram TF-IDF + LogisticRegression | ~2 MB, trains in seconds |
| **Targeting** | directed vs ambient | 2nd-person pronouns, vocatives, imperatives | ~40 lines of rules |
| **Prosodic** | shouting, agitation | z-scored loudness / speech rate from openSMILE | no training |

**Why char n-grams for the semantic signal:** romanised Hindi has no standard spelling — *bhenchod / behenchod / bc / bhen ke lode*. Word-level features shatter on that variance; character 3–5 grams degrade gracefully. The Hinglish requirement decides this, not preference.

**Why prosody is not a classifier:** in a harm model, loudness and rate are a *modifier* on severity, not an independent verdict. No training data needed. (Published work shows acoustic-only detection reaches F1 0.76 on ADIMA, so a trained variant is a credible later upgrade — but it is not on the critical path.)

---

## 3. The harm model

Signals produce evidence → rules assign one category → category severity × prosodic intensity = harm score.

```
harm = 100 × severity[category] × intensity
```

| Category | Severity |
|---|---|
| ambient profanity ("this traffic is shit") | 0.20 |
| directed profanity ("you're shit") | 0.45 |
| insult / demeaning | 0.60 |
| sexual harassment | 0.80 |
| identity slur | 0.85 |
| threat / self-harm encouragement | 1.00 |

```
intensity = clip(0.85 + 0.35 × loudness_z, 0.85, 1.20)
```

Direction is baked into the categories, so it is never double-counted.

| Band | Score | Action |
|---|---|---|
| none | 0–20 | — |
| low | 20–40 | log |
| moderate | 40–65 | flag |
| high | 65–85 | warn |
| severe | 85–100 | escalate |

Every score carries **provenance**: which signals fired, which lexicon entry matched, which semantic features weighted highest, what the loudness was. Any flag can be explained in one plain sentence — *"Directed insult, shouted, no profanity."*

---

## 4. Structure

Built fresh in `v2/`, alongside the existing app. The old app keeps working until we switch.

```
v2/
  core/                  framework-free, importable by CLI + server + eval
    schema.py            Segment, Signal, Incident, SessionResult
    normalize.py         unicode, leet, separators, repeats
    lexicon.py           tiered wordlist loader + fuzzy match
    signals.py           lexical · semantic · targeting · prosodic
    harm.py              category assignment, scoring, bands
    asr.py               faster-whisper wrapper
    pipeline.py          audio → segments → signals → incidents
  data/
    lexicon_en.txt  lexicon_hi.txt  semantic_model.joblib
  server/
    app.py  db.py        Flask + sqlite3 (stdlib)
  web/
    index.html  style.css  js/{state,api,views,components}
  eval/
    train_semantic.py  run_eval.py
  tests/
```

**One code path.** CLI, server, and eval all import `core`. The numbers we report are the numbers the demo produces.

### Dependencies — no torch

```
faster-whisper      CTranslate2, not torch
scikit-learn        semantic classifier
opensmile           prosodic features (research/edu licence)
numpy soundfile flask
```

Python 3.11 venv via `uv` (3.14 is too new for these wheels).

---

## 5. Dashboard — three views

**Analyze.** Timeline strip: waveform with loudness envelope, incident markers positioned in time, **height = harm score, colour = category**. Transcript below, synced, click-to-seek. Click a marker → signal breakdown, provenance, plain-English explanation. Sensitivity presets (child-safe / standard / adult) re-band instantly from stored scores, no re-inference.

**Incidents.** Table of everything detected: time, category, harm, signals fired, status (pending / reviewed / dismissed). Filters, CSV export. Header carries the running stats.

**Settings.** Severity weights, band thresholds, band → action policy. Editable live.

Vanilla JS, ES modules, hand-rolled SVG charts. No build step, no CDN — venue wifi is a real risk.

---

## 6. Phases

Each phase ends in something demonstrable.

| # | Phase | Delivers |
|---|---|---|
| 0 | Setup — venv, deps, skeleton, `v2/` scaffold | `pytest` runs |
| 1 | **Text core** — normalise + lexicon + targeting + harm | CLI scores text, **fully demoable, zero ML** |
| 2 | Semantic signal — train on HEOT + Jigsaw | catches non-profane abuse |
| 3 | Audio — faster-whisper + prosodic intensity | timestamps, loudness, end-to-end audio |
| 4 | Server + SQLite | API + persistence |
| 5 | Dashboard — three views | **the demo** |
| 6 | Evaluation — ADIMA benchmark + ablation | the numbers |

Phase 1 alone beats the current app. Phase 5 is the presentation. Phase 6 is what makes it defensible.

---

## 7. Evaluation (Phase 6)

**[ADIMA](https://github.com/ShareChatAI/ADIMA)** — 11,775 utterances, 65 hours, 10 Indic languages incl. Hindi, balanced abusive/non-abusive, real ShareChat conversations. Research licence. Mirror: [`callmesan/ADIMA`](https://huggingface.co/datasets/callmesan/ADIMA).

Published baselines on the same data:

| Approach | F1 |
|---|---|
| Acoustic only | 0.76 |
| ASR + text | 0.77 – 0.85 |
| **Fused (ours)** | **the open question** |

Two independent signal families score comparably; nobody published the fusion. That is the contribution, and it comes with a number to beat.

**Ablation:** disable each signal, report the delta. Answers "does each part earn its place?" — and if one doesn't, that is a finding, not a failure.

**Known limitation:** ADIMA is binary, so it validates *detection*, not *severity*. Optional extension — the four of us annotate a few hundred clips against the severity rubric and report inter-annotator agreement (Cohen's κ). Small but genuine dataset contribution. Decide with the guide before committing.

---

## 8. Explicitly out of scope

Speaker diarization · real-time streaming · languages beyond EN/HI · audio muting or rephrasing · edge deployment · training our own ASR · fine-tuning any transformer.

All of it stays in Future Scope on the slide.

---

## 9. Demo narrative (~3 min)

1. **Frame it** — the two sentences from §1. State that we score harm, not profanity.
2. **Type "this is fucking amazing"** → profanity detected, harm *low*, ambient. The old system flags this; ours doesn't.
3. **Type "nobody would miss you"** → no profanity, harm *high*, threat. The old system misses this entirely; ours catches it.
4. **Play a Hinglish clip** → transcript appears with timestamps, markers on the timeline, one flagged incident.
5. **Click the marker** → four signal bars, matched lexicon entry, loudness trace, plain-English explanation.
6. **Drag sensitivity to child-safe** → everything re-bands instantly, no recompute.
7. **Incidents tab** → it is a moderation system, not a text box.
8. **One slide** — ADIMA numbers, ablation table, honest limitations.

---

## 10. Fixes carried over

- `/api/analyze-audio` was called by the frontend but never implemented — real endpoint in Phase 4.
- Asterisk hack (`detect_abuse.py:112`) flagged any text containing `*` — replaced by the normaliser in Phase 1.
- Paper's SVM/LSTM/BERT table is unreproducible — replaced by measured ADIMA numbers in Phase 6.
- Web Speech API was the only "ASR" — replaced by faster-whisper in Phase 3.
