"""Flask application factory for the local harm-analysis demo."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Mapping, Optional

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

if __package__:
    from .asr import ASRProvider, create_asr_provider
    from .audio import MAX_AUDIO_BYTES
    from .service import AnalysisError, HarmAnalysisService, legacy_text_payload
    from .semantic import DEFAULT_MODEL_PATH, SemanticClassifier
else:  # Support ``python backend/app.py`` without changing package imports.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from backend.asr import ASRProvider, create_asr_provider
    from backend.audio import MAX_AUDIO_BYTES
    from backend.service import AnalysisError, HarmAnalysisService, legacy_text_payload
    from backend.semantic import DEFAULT_MODEL_PATH, SemanticClassifier


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def _error_response(code: str, message: str, status_code: int):
    return jsonify({"error": {"code": code, "message": message}}), status_code


def _request_text() -> tuple[object, bool]:
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        raise AnalysisError("invalid_json", "Request body must be a JSON object.", 400)
    return body.get("text"), "text" not in body


def _request_audio() -> bytes:
    upload = request.files.get("audio")
    if upload is None or not upload.filename:
        raise AnalysisError("missing_audio", "Multipart form field 'audio' is required.", 400)
    return upload.read(MAX_AUDIO_BYTES + 1)


def create_app(
    config: Optional[Mapping[str, Any]] = None,
    asr: Optional[ASRProvider] = None,
    semantic: Optional[SemanticClassifier] = None,
) -> Flask:
    """Create an app without importing or initializing an ASR model."""
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    app.config.from_mapping(
        MAX_CONTENT_LENGTH=MAX_AUDIO_BYTES + 1024 * 1024,
        ASR_PROVIDER=os.environ.get("PROFANITY_ASR_PROVIDER", "auto"),
        ASR_MODEL_PATH=os.environ.get(
            "PROFANITY_ASR_MODEL_PATH",
            str(BASE_DIR / ".models" / "faster-whisper-small"),
        ),
        SEMANTIC_MODEL_PATH=os.environ.get(
            "PROFANITY_SEMANTIC_MODEL_PATH",
            str(DEFAULT_MODEL_PATH),
        ),
    )
    if config:
        app.config.update(config)

    def configured_asr_provider() -> ASRProvider:
        configured_path = app.config.get("ASR_MODEL_PATH")
        model_path = Path(configured_path).expanduser() if configured_path else None
        return create_asr_provider(str(app.config["ASR_PROVIDER"]), model_path)

    def configured_semantic_classifier() -> SemanticClassifier:
        return SemanticClassifier(Path(str(app.config["SEMANTIC_MODEL_PATH"])).expanduser())

    service = HarmAnalysisService(
        asr=asr,
        asr_factory=configured_asr_provider,
        semantic=semantic,
        semantic_factory=configured_semantic_classifier,
    )
    app.extensions["harm_analysis_service"] = service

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
        text, missing = _request_text()
        return jsonify(service.analyze_text(text, missing=missing))

    @app.post("/api/v1/analyze-audio")
    def analyze_audio():
        return jsonify(service.analyze_audio(_request_audio()))

    @app.post("/api/detect")
    def legacy_detect():
        text, missing = _request_text()
        if missing or text is None or (isinstance(text, str) and not text.strip()):
            clean_text = text if isinstance(text, str) else ""
            return jsonify(legacy_text_payload(service.analyze_legacy_text(clean_text)))
        canonical = service.analyze_text(text, missing=missing)
        return jsonify(legacy_text_payload(canonical))

    @app.post("/api/analyze-audio")
    def legacy_audio():
        canonical = service.analyze_audio(_request_audio())
        return jsonify({"analysis": {"abusive": canonical["summary"]["abusive"], "score": canonical["summary"]["score"], "result": canonical}})

    @app.get("/<path:filename>")
    def static_files(filename: str):
        return send_from_directory(FRONTEND_DIR, filename)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
