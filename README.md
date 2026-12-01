# Hybrid harm-analysis demo

This repository provides a local multilingual harm-analysis demo for text and WAV audio. Rules identify profanity and other explicit harm. A multilingual classifier adds evidence for insults, threats, and identity attacks. Inference runs offline.

See the [demo progress record](docs/demo-progress.md) for the current setup, dataset results, and feedback workflow.

## What's in this repository

| Path | Contents |
|---|---|
| `backend/` | Flask API and analysis pipeline: text normalization, rules and lexicon (`rules.py`, `data/lexicon.json`), multilingual and TF-IDF classifiers, audio validation and ASR, flag history, and the Meet bot integration |
| `frontend/` | Dashboard (`index.html`), flag log and review (`flags.html`), and the scripted audio demo (`demo.html`) |
| `extension/` | Chrome extension that records a browser tab and sends the clip to the local analyzer |
| `demo/meet_bot.py` | Terminal command for recording a Google Meet call or replaying a saved recording |
| `backend/data/` | Lexicon, demo training CSV, and the challenge and research datasets used by the evaluation scripts |
| `evaluate_*.py`, `compare_multilingual.py`, `prepare_hindi_development.py` | Evaluation and data-preparation scripts (see [Evaluation](#evaluation)) |
| `setup_asr.py`, `setup_multilingual.py`, `train_semantic.py` | One-time model setup and the TF-IDF baseline trainer |
| `detect_abuse.py` | Compatibility CLI for text analysis |
| `Dockerfile`, `railway.json` | Container build and Railway deployment |
| `docs/` | Evaluation reports, research notes, plans, and project presentation material |
| `tests/` | Offline pytest suite |

## Install and run

On this Mac, after setup, double-click `start-demo.command` or run `./start-demo.command`.
It uses the existing virtual environment and opens the dashboard automatically.
Keep its Terminal window open; press **Ctrl+C** there to stop the server.
Running it again opens the existing server.

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup_multilingual.py
python setup_asr.py
```

Run the setup commands once to download the local model files. Start the demo from the repository root:

```bash
python -m backend.app
```

Open [the multilingual demo](http://127.0.0.1:5002/). The dashboard supports text, WAV uploads, and microphone recordings. It shows risk summaries, matched text, and timestamped transcript evidence. The browser converts microphone recordings to PCM16 WAV.

Open **Flag dashboard** to see detections from the local analyzer. Text and audio analyses automatically record detected excerpts, including low-risk profanity, in `instance/flags.sqlite3`. The log stores evidence and optional source and attribution supplied with the analysis. Uploaded recordings stay in memory during analysis. The dashboard history is available over direct localhost connections.

When a new flag says **Model-only · Needs review**, open it and choose a category or **No harm / ordinary use**. Select **Save example** to add the full text or transcript segment to the feedback dataset. You can reopen the same flag to correct its label. Use **Download reviewed examples (JSONL)** in the flag log to export the dataset for later development. Reviews go into the local SQLite database. Rule updates and model training remain separate steps. Rerun older analyses to review their model-only findings.

## Project demo

For the Chrome extension or the Meet terminal command, start the analyzer with a local demo token. If the analyzer is already running on port 5002, stop it first. The dashboard's Meet controls work with the normal analyzer startup.

```bash
export PROFANITY_DEMO_TOKEN="$(python -c 'import secrets; print(secrets.token_hex(24))')"
printf 'Browser extension token: %s\n' "$PROFANITY_DEMO_TOKEN"
python -m backend.app &
PROFANITY_SERVER_PID=$!
```

### Chrome extension

In Chrome 116 or later, open `chrome://extensions`, enable **Developer mode**, and use **Load unpacked** to select the repository's `extension/` folder. Pin **Profanity Demo Capture**. On the first click, its settings ask for the demo token. Save the token and open the [scripted audio demo](http://127.0.0.1:5002/demo.html).

Click the extension icon, play the clip while the badge shows `REC`, then click again to analyze. Capture stops automatically at 20 seconds. The badge shows the number of detections when analysis completes. Open [Backend flags](http://127.0.0.1:5002/flags.html?data=backend) and look for **Chrome extension**.

### Google Meet bot

On macOS, run `./start-demo.command --meet` to enter your Nylas API key at a hidden Terminal prompt and open the Meet controls. If the dashboard already shows **Setup required**, stop that server with Ctrl+C before running this command. You can also start the server with `NYLAS_API_KEY` already set in its environment.

Join the test meeting first. In [Google Meet on the Flag Dashboard](http://127.0.0.1:5002/flags.html?data=backend#meet-control), paste its link and click **Start bot**. Admit **Profanity Demo Bot** in Meet. The bot records until the meeting ends, with **Stop recording** available to finish early. The detector analyzes the full recording and saves flags with meeting-relative timestamps under **Google Meet bot**. Nylas may also end capture after one hour of continuous silence.

Use a test meeting that admits external guests. Tell participants the call will be recorded, and use scripted dialogue. Live Meet capture requires internet and a Nylas API key. The default application region is `us`. Set `NYLAS_API_REGION=eu` for an EU application.

To run from the terminal or save rehearsal audio, set `NYLAS_API_KEY` or enter it at the command's hidden prompt.

```bash
python -m demo.meet_bot --meet 'https://meet.google.com/abc-defg-hij' \
  --save-audio /tmp/profanity-meet-rehearsal.mp3
```

Replace the example URL with your meeting link and admit **Profanity Demo Bot**. End the meeting when done, or press Enter to finish recording early. The command waits up to 15 minutes for Nylas to make the audio available, then sends it to the local analyzer. Nylas retains the demo recording for one hour. The dashboard source is **Google Meet bot**. Both capture methods use mixed audio, so the speaker is shown as **Unknown**.

The optional `--save-audio` writes a private copy after the bot leaves. With the analyzer running, you can reuse that recording if the venue connection fails. Replay requires the local demo token and appears as **Google Meet bot · Replay**.

```bash
python -m demo.meet_bot --replay /tmp/profanity-meet-rehearsal.mp3
```

When the demo is over, stop the server started above with `kill "$PROFANITY_SERVER_PID"`.

Analyze text from the compatibility CLI:

```bash
python detect_abuse.py --text "You are useless" "This is fine"
python detect_abuse.py --input-file examples.txt --output-json results.jsonl
```

The CLI's `--threshold` option remains for callers supplying a legacy callable detector. The built-in hybrid service uses the fixed policy below. Non-default `--model` and `--device` values are rejected because no Transformers classifier or accelerator is loaded.

## Deterministic policy

Every incident has a fixed base score: ambient profanity 20, directed profanity 50, demeaning insult 60, sexual harassment 80, identity attack 85, threat 95, and self-harm encouragement 100. A second independent text signal can add at most 5 points to the summary. For audio, elevated clipping in that transcript segment can add at most 5 points once to its summary and incidents; clipping is elevated only when at least 1% of the normalized segment samples are near PCM16 full scale.

The classifier adds evidence to an existing rule finding or creates a moderate finding when the rules did not flag harm. The policy gives the finding its 0–100 score.

Score bands are fixed: `none` 0-19, `low` 20-39, `moderate` 40-64, `high` 65-84, and `severe` 85-100. Scores at or above 40 set `harm_detected` and `abusive` to true. These are policy values, not probabilities.

Text input is limited to 20,000 characters and serialized incidents are capped at 100 while the summary retains the full match count.

## HTTP API

- `GET /api/v1/health` reports ASR and semantic-model readiness.
- `GET /api/v1/flags` returns the local dashboard's recorded incidents, including severity and audio positions. Text and audio POST requests accept optional `source`, `context`, and `person` fields. For microphone input, set the audio form field `input_source` to `microphone`.
- `PUT /api/v1/flags/<flag_id>/review` saves a human `label` for a model-only flag. The label can be a policy category or `no_harm`.
- `GET /api/v1/feedback.jsonl` downloads one UTF-8 JSON object per saved review. Each object includes the text, human label, and original model category.
- `POST /api/v1/analyze-text` accepts a JSON object such as `{"text":"You are useless"}` and returns the canonical versioned analysis.
- `POST /api/v1/analyze-audio` accepts multipart field `audio` and returns the same summary/incident contract plus timestamped transcript segments.
- `POST /api/v1/demo/audio` accepts a multipart WebM/Opus clip (`capture_source=chrome_tab`) or short MP3 clip. For full meetings, send the MP3 as `audio/mpeg` with `capture_source=meet_bot` or `capture_source=meet_replay` in the query string. The direct localhost request must supply `X-Profanity-Demo-Token` matching the server's configured token. `HEAD` checks access before capture.
- `POST /api/detect` is the legacy text facade retained for older Python-shaped clients. Missing or blank text remains a clean result.
- `POST /api/analyze-audio` is the legacy nested audio response facade.

Canonical responses include policy/API versions, input metadata, a summary, transcript, explainable incidents and signals, aggregate insights, and limitations warnings. Errors use `{"error":{"code":"...","message":"..."}}` with stable HTTP status codes.

## Audio and ASR

Audio must be an uncompressed RIFF/WAVE file containing 16-bit PCM, mono or stereo, sampled from 8 kHz through 48 kHz, 0.25 through 120 seconds long, and no larger than 10 MiB. Accepted audio is downmixed, resampled to 16 kHz mono, validated for post-normalization silence, measured, and transcribed entirely in memory.

The dashboard uses Faster-Whisper `large-v3-turbo` by default. The setup command downloads about 1.6 GB into the git-ignored `.models/faster-whisper-turbo` directory:

```bash
python setup_asr.py
```

Restart the demo after setup. The health endpoint shows the active local speech model. The server loads it on the first audio request and reuses it. When Turbo is absent, the demo uses a provisioned Whisper `small` model if available. If neither model is available, `auto` mode uses PocketSphinx. Set these environment variables to select a specific provider and model directory:

```bash
PROFANITY_ASR_PROVIDER=faster_whisper \
PROFANITY_ASR_MODEL_PATH=/absolute/path/to/model \
python -m backend.app
```

PocketSphinx remains the lightweight offline fallback. Its recognition quality is lower, especially for natural speech and Hinglish.

## TF-IDF research baseline

`train_semantic.py` fits a scikit-learn `TfidfVectorizer` over character 3–5 grams and a class-balanced logistic regression model. It prints held-out metrics and writes a versioned artifact to `.models/semantic-harm.joblib`. The compatibility CLI and model comparison can use this artifact.

The bundled 100-row English/Hinglish corpus exists to make the demo reproducible; it is not a research-grade training set. Replace it with a reviewed CSV containing `text,label` columns when better licensed data is available:

```bash
python train_semantic.py --dataset /path/to/reviewed.csv --output .models/semantic-harm.joblib
```

ADIMA is a multilingual audio dataset and baseline, not a drop-in harm-severity model. It belongs in the evaluation path after audio transcription; its binary label can measure detection but should not define this dashboard's severity categories. See the [official ADIMA repository](https://github.com/ShareChatAI/ADIMA).

## Multilingual model

The demo uses [Horizon Labs multilingual-toxicity-small](https://huggingface.co/Horizon-Labs/multilingual-toxicity-small), an Apache-2.0 model. The setup command verifies SHA-256 checksums before it installs the pinned model in `.models/multilingual-toxicity-small`. Allow about 300 MB of disk space. Inference uses the local CPU.

The health endpoint reports the active provider, revision, threshold, and label coverage. Text and audio transcripts use the same classifier. For segments above 256 tokens or when the model fails, the API uses rules and reports incomplete coverage.

The model contributes evidence for insults, threats, and identity attacks at a provisional threshold of 0.5 per label. Model-only findings start at a score of 60 and cite the entire segment. Rules keep their existing priority and still check sexual harassment and self-harm encouragement. The model has no labels for those categories. General toxicity and obscenity scores do not trigger a harm finding by themselves.

Compare the multilingual model with the TF-IDF baseline and rules:

```bash
python train_semantic.py  # Create the comparison baseline if absent.
python compare_multilingual.py
```

The [36 development cases](backend/data/multilingual_smoke.csv) support failure analysis. Production accuracy requires a separate, reviewed benchmark.

## Evaluation

The evaluation scripts run from the repository root and evaluate written text, not speech recognition. Scripts that download public data verify pinned checksums and write to the git-ignored `.evaluation-data/` directory. Each report explains its data sources, licences, and limitations.

| Script | What it measures | Report |
|---|---|---|
| `evaluate_profanity.py` | Lexical detector on the 80-sentence English and Devanagari challenge set | [Profanity evaluation](docs/profanity-evaluation.md) |
| `evaluate_profanity_context.py` | Context rules for ambiguous words such as `prick` and `साला` on a frozen 21-example test | [Context for ambiguous words](docs/profanity-evaluation.md#context-for-ambiguous-words) |
| `evaluate_profanity_holdout.py` | Rules on 1,604 public-source texts (Civil Comments, Hindi ParaDetox) | [Profanity holdout](docs/profanity-holdout.md) |
| `evaluate_profanity_research.py <dataset>` | Exact span and directed/ambient labels on the bilingual research sets in `backend/data/profanity_research/` | [Profanity research](docs/profanity-research.md) |
| `evaluate_external_hatecheck.py --download` | Profanity coverage on published HateCheck and HateCheckHIn slices | [Benchmark summary](docs/profanity-benchmark.md) |
| `evaluate_hindi.py` | TF-IDF baseline vs. multilingual model on TRAC-1 and the Hindi/Hinglish threat challenge | [Hindi and Hinglish evaluation](docs/hindi-hinglish-evaluation.md) |
| `prepare_hindi_development.py --download` | Builds the Hindi development corpus and review queue from TextDetox releases | [Development corpus](docs/profanity-research.md#public-hindi-development-corpus) |

Headline results, with full context in the [benchmark summary](docs/profanity-benchmark.md):

- On the fixed bilingual verification set, exact span-and-label F1 improved from 46.0% to 70.3%, with 0 of 63 negative texts flagged.
- On the published HateCheck and HateCheckHIn profanity slices, the current rules flagged 311 of 530 texts and 0 of 336 neutral identity statements.

These are counts on specific project and public test sets. The project's own span labels were model-assisted and still need independent human review.

## Configuration

| Variable | Purpose |
|---|---|
| `PROFANITY_ASR_PROVIDER` | Speech provider: `auto` (default), `faster_whisper`, or `pocketsphinx` |
| `PROFANITY_ASR_MODEL_PATH` | Directory of the speech model to load |
| `PROFANITY_MULTILINGUAL_MODEL_PATH` | Directory of the multilingual classifier (default `.models/multilingual-toxicity-small`) |
| `PROFANITY_SEMANTIC_MODEL_PATH` | TF-IDF artifact path (default `.models/semantic-harm.joblib`) |
| `PROFANITY_FLAG_HISTORY_PATH` | SQLite file for flags and reviews (default `instance/flags.sqlite3`) |
| `PROFANITY_DEMO_TOKEN` | Shared token for the Chrome extension and Meet bot demo endpoint |
| `NYLAS_API_KEY`, `NYLAS_API_REGION` | Nylas credentials for the Google Meet bot; region is `us` (default) or `eu` |
| `PORT` | Listening port inside the Docker image (default 5000) |

## Deploy with Docker

The `Dockerfile` installs all runtime dependencies and bakes the Faster-Whisper and multilingual models into the image, so the container needs no downloads at request time. It serves the app with Gunicorn on `$PORT`.

```bash
docker build -t profanity-demo .
docker run --rm -p 5000:5000 profanity-demo
```

Then open http://localhost:5000/. The build downloads about 2 GB of model files.

`railway.json` deploys the same image on [Railway](https://railway.com) and uses `/api/v1/health` as the health check. Text and audio analysis work in a deployment. The flag history, review, and demo-capture endpoints accept only direct localhost connections, so they are unavailable behind Railway's proxy and through Docker's port mapping. Run `python -m backend.app` outside a container for the flag dashboard, Chrome extension, and Meet bot.

## Tests

The normal suite is deterministic and offline. It trains temporary semantic artifacts for model tests; when PocketSphinx is installed, it also runs a production-provider smoke test.

```bash
pip install -r requirements-dev.txt
python -m pytest -q
```

## Limitations

The demo can miss euphemisms, sarcasm, novel obfuscation, conversational context, and unsupported languages. It can also flag harmless text. Speech recognition errors can affect text analysis. Findings need human review.
