"""Flask application factory for the local harm-analysis demo."""

from __future__ import annotations

import json
import os
from pathlib import Path
from secrets import compare_digest
from shutil import copyfileobj
import sqlite3
import sys
from tempfile import TemporaryFile
from typing import Any, BinaryIO, Mapping, Optional
from urllib.parse import urlsplit

from flask import Flask, Response, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.wsgi import get_input_stream

if __package__:
    from .asr import ASRProvider, create_asr_provider, default_asr_model_path
    from .audio import MAX_AUDIO_BYTES
    from .demo_audio import DEMO_AUDIO_SOURCES, MAX_DEMO_AUDIO_BYTES, demo_audio_to_wav, meeting_audio_windows
    from .flag_history import REVIEW_LABELS, FlagHistory
    from .meet_demo import MeetDemo
    from .multilingual import DEFAULT_PATH as DEFAULT_MULTILINGUAL_MODEL_PATH
    from .multilingual import MultilingualClassifier
    from .service import AnalysisError, HarmAnalysisService, legacy_text_payload
    from .semantic import SemanticClassifier, SemanticProvider
else:  # Support ``python backend/app.py`` without changing package imports.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from backend.asr import ASRProvider, create_asr_provider, default_asr_model_path
    from backend.audio import MAX_AUDIO_BYTES
    from backend.demo_audio import DEMO_AUDIO_SOURCES, MAX_DEMO_AUDIO_BYTES, demo_audio_to_wav, meeting_audio_windows
    from backend.flag_history import REVIEW_LABELS, FlagHistory
    from backend.meet_demo import MeetDemo
    from backend.multilingual import DEFAULT_PATH as DEFAULT_MULTILINGUAL_MODEL_PATH
    from backend.multilingual import MultilingualClassifier
    from backend.service import AnalysisError, HarmAnalysisService, legacy_text_payload
    from backend.semantic import SemanticClassifier, SemanticProvider


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def _error_response(code: str, message: str, status_code: int):
    return jsonify({"error": {"code": code, "message": message}}), status_code


def _request_json() -> dict[str, Any]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise AnalysisError("invalid_json", "Request body must be a JSON object.", 400)
    return body


def _request_audio(limit: int = MAX_AUDIO_BYTES) -> bytes:
    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        raise AnalysisError("missing_audio", "Multipart form field 'audio' is required.", 400)
    return upload.read(limit + 1)


def _direct_loopback_request() -> bool:
    return (
        request.remote_addr in {"127.0.0.1", "::1"}
        and urlsplit(request.host_url).hostname in {"localhost", "127.0.0.1", "::1"}
        and not any(header in request.headers for header in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host"))
    )


def _local_history_request() -> bool:
    return _direct_loopback_request() and request.headers.get("Origin") in {None, request.host_url.rstrip("/")}


def create_app(
    config: Optional[Mapping[str, Any]] = None,
    asr: Optional[ASRProvider] = None,
    semantic: Optional[SemanticProvider] = None,
) -> Flask:
    """Create an app without importing or initializing an ASR model."""
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="", instance_path=str(BASE_DIR / "instance"))
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=MAX_AUDIO_BYTES + 1024 * 1024,
        ASR_PROVIDER=os.environ.get("PROFANITY_ASR_PROVIDER", "auto"),
        ASR_MODEL_PATH=os.environ.get("PROFANITY_ASR_MODEL_PATH"),
        SEMANTIC_MODEL_PATH=os.environ.get("PROFANITY_SEMANTIC_MODEL_PATH"),
        MULTILINGUAL_MODEL_PATH=os.environ.get("PROFANITY_MULTILINGUAL_MODEL_PATH"),
        FLAG_HISTORY_PATH=os.environ.get("PROFANITY_FLAG_HISTORY_PATH", str(Path(app.instance_path) / "flags.sqlite3")),
        DEMO_TOKEN=os.environ.get("PROFANITY_DEMO_TOKEN", ""),
        NYLAS_API_KEY=os.environ.get("NYLAS_API_KEY", ""),
        NYLAS_API_REGION=os.environ.get("NYLAS_API_REGION", "us"),
    )
    if config:
        app.config.update(config)

    def configured_asr_provider() -> ASRProvider:
        configured_path = app.config.get("ASR_MODEL_PATH")
        model_path = Path(configured_path).expanduser() if configured_path else default_asr_model_path()
        return create_asr_provider(str(app.config["ASR_PROVIDER"]), model_path)

    def configured_semantic_classifier() -> SemanticProvider:
        multilingual_path = app.config.get("MULTILINGUAL_MODEL_PATH")
        if multilingual_path:
            return MultilingualClassifier(Path(multilingual_path).expanduser())
        baseline_path = app.config.get("SEMANTIC_MODEL_PATH")
        if baseline_path:
            return SemanticClassifier(Path(baseline_path).expanduser())
        return MultilingualClassifier(DEFAULT_MULTILINGUAL_MODEL_PATH)

    service = HarmAnalysisService(
        asr=asr,
        asr_factory=configured_asr_provider,
        semantic=semantic,
        semantic_factory=configured_semantic_classifier,
    )
    app.extensions["harm_analysis_service"] = service
    history = FlagHistory(Path(app.config["FLAG_HISTORY_PATH"]).expanduser())

    def record_flags(
        result: dict[str, Any], metadata: Mapping[str, Any], *, authorized_demo: bool = False,
    ) -> dict[str, Any]:
        if result["incidents"] and (authorized_demo or _local_history_request()):
            try:
                history.record(result, metadata)
            except (OSError, sqlite3.Error):
                app.logger.exception("Could not record analysis flags")
                if authorized_demo:
                    raise AnalysisError("flag_history_unavailable", "Detected flags could not be saved to the dashboard.", 503)
                result["warnings"].append("The analysis completed, but its flags could not be recorded in the dashboard.")
        return result

    def record_meeting_audio(audio: BinaryIO, source: str) -> dict[str, Any]:
        _, label = DEMO_AUDIO_SOURCES[source]
        result = service.analyze_audio_windows(meeting_audio_windows(audio))
        return record_flags(result, {"source": label, "input_source": source}, authorized_demo=True)

    def analyze_meeting_audio(audio: BinaryIO) -> int:
        return len(record_meeting_audio(audio, "meet_bot")["incidents"])

    meet_demo = MeetDemo(app.config["NYLAS_API_KEY"], app.config["NYLAS_API_REGION"], analyze_meeting_audio)

    @app.errorhandler(AnalysisError)
    def handle_analysis_error(error: AnalysisError):
        return _error_response(error.code, error.message, error.status_code)

    @app.errorhandler(RequestEntityTooLarge)
    def handle_request_too_large(error: RequestEntityTooLarge):
        return _error_response("request_too_large", "Request exceeds the configured upload limit.", 413)

    @app.get("/")
    def index():
        return send_from_directory(FRONTEND_DIR, "index.html")

    @app.get("/api/v1/health")
    def health():
        return jsonify({
            "status": "ok",
            "asr": service.provider_readiness(),
            "semantic": service.semantic_readiness(),
        })

    @app.post("/api/v1/analyze-text")
    def analyze_text():
        body = _request_json()
        result = service.analyze_text(body.get("text"), missing="text" not in body)
        return jsonify(record_flags(result, body))

    @app.post("/api/v1/analyze-audio")
    def analyze_audio():
        return jsonify(record_flags(service.analyze_audio(_request_audio()), request.form))

    @app.route("/api/v1/demo/meet", methods=["GET", "POST"])
    def manage_meet_demo():
        if not _local_history_request():
            return _error_response("meet_local_only", "Google Meet controls are available on the local dashboard.", 403)
        if request.method == "GET":
            return jsonify(meet_demo.status()), 200, {"Cache-Control": "no-store"}
        body = _request_json()
        return jsonify(meet_demo.start(body.get("meeting_url"))), 202, {"Cache-Control": "no-store"}

    @app.post("/api/v1/demo/meet/stop")
    def stop_meet_demo():
        if not _local_history_request():
            return _error_response("meet_local_only", "Google Meet controls are available on the local dashboard.", 403)
        return jsonify(meet_demo.stop(_request_json().get("id"))), 200, {"Cache-Control": "no-store"}

    @app.route("/api/v1/demo/audio", methods=["HEAD", "POST"])
    def analyze_demo_audio():
        if not _direct_loopback_request():
            return _error_response("demo_local_only", "Demo audio requires a direct localhost connection.", 403)
        token = app.config["DEMO_TOKEN"]
        if not token:
            return _error_response("demo_disabled", "Start the server with PROFANITY_DEMO_TOKEN to enable demo capture.", 503)
        provided = request.headers.get("X-Profanity-Demo-Token", "")
        if not compare_digest(provided.encode(), token.encode()):
            return _error_response("invalid_demo_token", "Check the demo token against the local server configuration.", 401)
        if request.method == "HEAD":
            return "", 204, {"Cache-Control": "no-store"}

        if request.mimetype == "audio/mpeg":
            source = request.args.get("capture_source", "")
            if source not in {"meet_bot", "meet_replay"}:
                return _error_response("invalid_capture_source", "Choose a supported meeting capture source.", 422)
            if not request.content_length:
                return _error_response("missing_audio", "Send a nonempty MP3 recording with a content length.", 400)
            # This token-protected loopback path streams larger meeting recordings to a temporary file.
            with TemporaryFile() as recording:
                copyfileobj(get_input_stream(request.environ), recording)
                recording.seek(0)
                result = record_meeting_audio(recording, source)
            return jsonify(result), 200, {"Cache-Control": "no-store"}

        raw_audio = _request_audio(MAX_DEMO_AUDIO_BYTES)
        source = request.form.get("capture_source", "")
        if source not in DEMO_AUDIO_SOURCES:
            return _error_response("invalid_capture_source", "Choose a supported demo capture source.", 422)
        container, label = DEMO_AUDIO_SOURCES[source]
        result = service.analyze_audio(demo_audio_to_wav(raw_audio, container))
        recorded = record_flags(result, {"source": label, "input_source": source}, authorized_demo=True)
        return jsonify(recorded), 200, {"Cache-Control": "no-store"}

    @app.get("/api/v1/flags")
    def list_flags():
        if not _local_history_request():
            return _error_response("flag_history_local_only", "Flag history is available on the local analyzer.", 403)
        try:
            response = jsonify({"flags": history.list_flags()})
        except (OSError, sqlite3.Error, ValueError):
            app.logger.exception("Could not read analysis flags")
            return _error_response("flag_history_unavailable", "Flag history could not be loaded.", 503)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.put("/api/v1/flags/<flag_id>/review")
    def save_flag_review(flag_id: str):
        if not _local_history_request():
            return _error_response("flag_history_local_only", "Flag reviews are available on the local analyzer.", 403)
        label = _request_json().get("label")
        if label not in REVIEW_LABELS:
            return _error_response("invalid_review_label", "Choose a valid review label.", 400)
        try:
            saved = history.save_review(flag_id, label)
        except (OSError, sqlite3.Error, ValueError):
            app.logger.exception("Could not save flag review")
            return _error_response("feedback_unavailable", "The example could not be saved.", 503)
        if not saved:
            return _error_response("reviewable_flag_not_found", "No reviewable model-only flag was found.", 404)
        return jsonify({"label": label}), 200, {"Cache-Control": "no-store"}

    @app.get("/api/v1/feedback.jsonl")
    def export_feedback():
        if not _local_history_request():
            return _error_response("flag_history_local_only", "The feedback dataset is available on the local analyzer.", 403)
        try:
            examples = history.list_feedback()
        except (OSError, sqlite3.Error, ValueError):
            app.logger.exception("Could not read the feedback dataset")
            return _error_response("feedback_unavailable", "The dataset could not be loaded.", 503)
        return Response(
            "".join(json.dumps(example, ensure_ascii=False) + "\n" for example in examples),
            content_type="application/x-ndjson; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="profanity-feedback.jsonl"',
                "Cache-Control": "no-store",
            },
        )

    @app.post("/api/detect")
    def legacy_detect():
        body = _request_json()
        text = body.get("text")
        if text is None or (isinstance(text, str) and not text.strip()):
            clean_text = text if isinstance(text, str) else ""
            return jsonify(legacy_text_payload(service.analyze_legacy_text(clean_text)))
        canonical = service.analyze_text(text)
        return jsonify(legacy_text_payload(record_flags(canonical, body)))

    @app.post("/api/analyze-audio")
    def legacy_audio():
        canonical = record_flags(service.analyze_audio(_request_audio()), request.form)
        return jsonify({"analysis": {"abusive": canonical["summary"]["abusive"], "score": canonical["summary"]["score"], "result": canonical}})

    @app.get("/<path:filename>")
    def static_files(filename: str):
        return send_from_directory(FRONTEND_DIR, filename)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5002)
