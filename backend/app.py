"""Flask application factory for the local harm-analysis demo."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from flask import Flask, jsonify, request, send_from_directory
from werkzeug.exceptions import RequestEntityTooLarge

from .asr import ASRProvider
from .audio import MAX_AUDIO_BYTES
from .service import AnalysisError, HarmAnalysisService, legacy_text_payload


BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


def _error_response(code: str, message: str, status_code: int):
    return jsonify({"error": {"code": code, "message": message}}), status_code


def create_app(config: Optional[Mapping[str, Any]] = None, asr: Optional[ASRProvider] = None) -> Flask:
    """Create an app without importing or initializing an ASR model."""
    app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
    app.config.from_mapping(MAX_CONTENT_LENGTH=MAX_AUDIO_BYTES + 1024 * 1024)
    if config:
        app.config.update(config)
    service = HarmAnalysisService(asr=asr)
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
        return jsonify({"status": "ok", "asr": service.provider_readiness()})

    @app.post("/api/v1/analyze-text")
    def analyze_text():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise AnalysisError("invalid_json", "Request body must be a JSON object.", 400)
        return jsonify(service.analyze_text(body.get("text"), missing="text" not in body))

    @app.post("/api/v1/analyze-audio")
    def analyze_audio():
        upload = request.files.get("audio")
        if upload is None or not upload.filename:
            raise AnalysisError("missing_audio", "Multipart form field 'audio' is required.", 400)
        return jsonify(service.analyze_audio(upload.read()))

    @app.post("/api/detect")
    def legacy_detect():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise AnalysisError("invalid_json", "Request body must be a JSON object.", 400)
        canonical = service.analyze_text(body.get("text"), missing="text" not in body)
        return jsonify(legacy_text_payload(canonical))

    @app.post("/api/analyze-audio")
    def legacy_audio():
        upload = request.files.get("audio")
        if upload is None or not upload.filename:
            raise AnalysisError("missing_audio", "Multipart form field 'audio' is required.", 400)
        canonical = service.analyze_audio(upload.read())
        return jsonify({"analysis": {"abusive": canonical["summary"]["abusive"], "score": canonical["summary"]["score"], "result": canonical}})

    @app.get("/<path:filename>")
    def static_files(filename: str):
        return send_from_directory(FRONTEND_DIR, filename)

    return app


app = create_app()


if __name__ == "__main__":
    app.run(debug=True)
