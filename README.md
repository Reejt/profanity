# Hybrid harm-analysis demo

This repository provides an explainable, offline-first text and WAV-audio harm-analysis demo. Reviewed rules identify explicit categories and severity; a small local character n-gram ML model adds evidence for abusive language that contains no profanity. No hosted inference is used.

## Install and run

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

Train the bundled demo semantic model, install the higher-quality local speech model once, then start the web app:

```bash
python train_semantic.py
python setup_asr.py
python -m backend.app
# or
python backend/app.py
```

Open `http://127.0.0.1:5000` to use the responsive dashboard. It supports canonical text analysis, WAV upload, browser microphone recording, risk/category summaries, evidence cards, and timestamped transcript insights. Microphone recordings are encoded as PCM16 WAV in the browser before they are sent to the local Flask process.

Analyze text from the compatibility CLI:

```bash
python detect_abuse.py --text "You are useless" "This is fine"
python detect_abuse.py --input-file examples.txt --output-json results.jsonl
```

The CLI's `--threshold` option remains for callers supplying a legacy callable detector. The built-in hybrid service uses the fixed policy below. Non-default `--model` and `--device` values are rejected because no Transformers classifier or accelerator is loaded.

## Deterministic policy

Every incident has a fixed base score: ambient profanity 20, directed profanity 50, demeaning insult 60, sexual harassment 80, identity attack 85, threat 95, and self-harm encouragement 100. A second independent text signal can add at most 5 points to the summary. For audio, elevated clipping in that transcript segment can add at most 5 points once to its summary and incidents; clipping is elevated only when at least 1% of the normalized segment samples are near PCM16 full scale.

The semantic classifier is supporting evidence, not the scoring policy. A prediction above its stored threshold may create a moderate `demeaning_insult` incident when rules found no harm, or support an existing rule incident. It never reclassifies a rule-based threat, identity attack, sexual harassment finding, or self-harm finding, and its probability is never presented as the 0–100 harm score.

Score bands are fixed: `none` 0-19, `low` 20-39, `moderate` 40-64, `high` 65-84, and `severe` 85-100. Scores at or above 40 set `harm_detected` and `abusive` to true. These are policy values, not probabilities.

Text input is limited to 20,000 characters and serialized incidents are capped at 100 while the summary retains the full match count.

## HTTP API

- `GET /api/v1/health` reports ASR and semantic-model readiness.
- `POST /api/v1/analyze-text` accepts a JSON object such as `{"text":"You are useless"}` and returns the canonical versioned analysis.
- `POST /api/v1/analyze-audio` accepts multipart field `audio` and returns the same summary/incident contract plus timestamped transcript segments.
- `POST /api/detect` is the legacy text facade retained for older Python-shaped clients. Missing or blank text remains a clean result.
- `POST /api/analyze-audio` is the legacy nested audio response facade.

Canonical responses include policy/API versions, input metadata, a summary, transcript, explainable incidents and signals, aggregate insights, and limitations warnings. Errors use `{"error":{"code":"...","message":"..."}}` with stable HTTP status codes.

## Audio and ASR

Audio must be an uncompressed RIFF/WAVE file containing 16-bit PCM, mono or stereo, sampled from 8 kHz through 48 kHz, 0.25 through 120 seconds long, and no larger than 10 MiB. Accepted audio is downmixed, resampled to 16 kHz mono, validated for post-normalization silence, measured, and transcribed entirely in memory.

The dashboard uses a local multilingual Faster-Whisper `small` model when it is available. The setup command downloads it into the git-ignored `.models/faster-whisper-small` directory:

```bash
python setup_asr.py
```

Model loading is lazy, the loaded model is reused across requests, and analysis never downloads a model at request time. If the local model is absent, `auto` mode falls back to PocketSphinx. Override provider selection or the model directory with environment variables when needed:

```bash
PROFANITY_ASR_PROVIDER=faster_whisper \
PROFANITY_ASR_MODEL_PATH=/absolute/path/to/model \
python -m backend.app
```

PocketSphinx remains the lightweight offline fallback. Its recognition quality is lower, especially for natural speech and Hinglish.

## Semantic ML model

`train_semantic.py` fits a scikit-learn `TfidfVectorizer` over character 3–5 grams and a class-balanced logistic regression model. It prints held-out metrics and writes a versioned artifact to the git-ignored `.models/semantic-harm.joblib` path. The service loads that trusted local artifact lazily and falls back to deterministic rules if it is missing, corrupt, or incompatible.

The bundled 100-row English/Hinglish corpus exists to make the demo reproducible; it is not a research-grade training set. Replace it with a reviewed CSV containing `text,label` columns when better licensed data is available:

```bash
python train_semantic.py --dataset /path/to/reviewed.csv --output .models/semantic-harm.joblib
```

ADIMA is a multilingual audio dataset and baseline, not a drop-in harm-severity model. It belongs in the evaluation path after audio transcription; its binary label can measure detection but should not define this dashboard's severity categories. See the [official ADIMA repository](https://github.com/ShareChatAI/ADIMA).

## Tests

The normal suite is deterministic and offline. It trains temporary semantic artifacts for model tests; when PocketSphinx is installed, it also runs a production-provider smoke test.

```bash
python -m pytest -q
```

## Limitations

This is a demonstration policy with a small demo-trained classifier, not a calibrated moderation model or a substitute for human review. It can miss euphemisms, sarcasm, novel obfuscation, conversational context, and unsupported languages, and it can produce false positives. ASR errors compound text-analysis errors. Do not interpret policy scores as probabilities, or model probabilities as severity, and do not use either alone for high-stakes decisions.
