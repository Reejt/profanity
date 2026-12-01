# Demo Backend Implementation Plan

## Goal

Build one locally runnable, end-to-end backend for harm and abuse analysis. It must analyze text and PCM WAV audio, return timestamped transcript incidents and explanations for the dashboard, preserve the current frontend's legacy API calls, and run its normal test suite without network access or model downloads.

The score is an explainable demo heuristic, not a probability or a scientifically calibrated measure of harm.

## Scope

### Included

- Framework-free harm-analysis core shared by CLI and HTTP routes
- English and romanized-Hindi lexical aliases
- Contextual patterns for selected non-profane insults, threats, harassment, and self-harm encouragement
- Targeting detection so ambient profanity is distinguished from directed abuse
- PCM16 WAV validation, duration/silence checks, downmixing, resampling, and simple prosodic evidence
- Injectable ASR adapter with an offline production provider and deterministic test fake
- Versioned text and audio APIs with a common response contract
- Compatibility routes for the existing frontend
- Health/readiness endpoint and structured API errors
- Unit, API, compatibility, and end-to-end multipart tests

### Deferred

- Frontend/dashboard changes
- Speaker diarization and streaming
- MP3, M4A, or OGG decoding
- User accounts, moderation workflow, and server-side history
- Model training, calibrated probabilities, and evaluation claims
- Comprehensive Hinglish audio recognition

## Package layout

```text
backend/
  __init__.py
  app.py
  config.py
  contracts.py
  normalization.py
  rules.py
  audio.py
  asr.py
  service.py
  data/lexicon.json
detect_abuse.py
requirements.txt
requirements-dev.txt
requirements-whisper.txt
tests/
```

Dependency direction is `Flask app -> service -> rules/audio/ASR`. Core modules do not import Flask. ASR is injected into `create_app`, so imports and tests never initialize or download a model.

## API contract

- `GET /api/v1/health`
- `POST /api/v1/analyze-text` with JSON `{ "text": "..." }`
- `POST /api/v1/analyze-audio` with multipart field `audio`
- `POST /api/detect` as the current text compatibility adapter
- `POST /api/analyze-audio` as the current audio compatibility adapter

Text and audio analysis return the same top-level shape:

- `analysis_id`, `api_version`, and `policy_version`
- `input` metadata
- `summary`: maximum score, band, primary category, abusive/harm flags, incident count
- `transcript`: segments with `start_ms`, `end_ms`, text, and confidence
- `incidents`: quote, category, score, band, action, explanation, and evidence signals
- `insights`: category and signal counts plus highest-risk segment
- `warnings`: limitations relevant to the result

Audio is accepted only when it is RIFF/WAVE PCM16, mono or stereo, 8-48 kHz, 0.25-120 seconds, at most 10 MiB, and not silent. Raw audio is processed in memory and never persisted.

## Harm policy

| Category | Base score |
| --- | ---: |
| ambient profanity | 20 |
| directed profanity | 50 |
| demeaning insult | 60 |
| sexual harassment | 80 |
| identity attack | 85 |
| threat | 95 |
| self-harm encouragement | 100 |

Bands are none `0-19`, low `20-39`, moderate `40-64`, high `65-84`, and severe `85-100`. `harm_detected` and the legacy `abusive` flag mean score `>= 40`. The highest-severity matched rule wins. Independent harmful text signals may add at most 5 points; elevated audio agitation may add at most 5 points. Prosody can strengthen an incident but never create one.

## Implementation units

1. **Contracts and text core**
   - Add normalized schemas, lexicon loading, targeting/context rules, category precedence, scoring, explanations, and the compatibility CLI facade.
   - Proof: focused tests for normalization, safe word boundaries, ambient versus directed profanity, non-profane harm, precedence, band edges, and the old asterisk regression.

2. **Audio and ASR core**
   - Add byte-level WAV validation, PCM conversion, silence/duration checks, basic prosody, the ASR protocol, and offline provider selection.
   - Proof: generated in-memory WAV tests for valid mono/stereo audio, resampling, malformed/truncated files, unsupported formats, silence, and limits; fake ASR tests remain deterministic and offline.

3. **Service and HTTP API**
   - Orchestrate per-segment analysis and aggregates, add the Flask application factory, canonical endpoints, errors, limits, and legacy adapters.
   - Proof: API tests for all success/error contracts and a real multipart WAV request through Flask with injected ASR.

4. **End-to-end verification**
   - Run the full test suite, verify imports do not load models, smoke-test the CLI and server health route, then perform code review and fix actionable findings.

## Definition of done

- The current frontend's text and audio fetch calls receive compatible responses.
- Text analysis demonstrates both key cases: ambient profanity is visible but not abusive, while selected non-profane harmful language is detected.
- Audio upload produces timestamped transcript segments and incidents through an injected or available offline ASR provider.
- Invalid and unavailable paths return stable structured errors with appropriate status codes.
- The normal test suite is deterministic, offline, and passes from a clean environment with documented development dependencies.
