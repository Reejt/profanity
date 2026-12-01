"""Provision the local Faster-Whisper model used by the demo."""

from __future__ import annotations

import argparse
from pathlib import Path

from backend.asr import ASR_MODELS_DIR, DEFAULT_ASR_MODEL


def provision_model(model: str, output: Path) -> Path:
    try:
        from faster_whisper.utils import download_model
    except ImportError as error:
        raise SystemExit(
            "Faster-Whisper is not installed. Run: pip install -r requirements.txt"
        ) from error

    output = output.expanduser().resolve()
    downloaded_path = Path(download_model(model, output_dir=str(output)))
    print(f"Faster-Whisper model ready at {downloaded_path}")
    return downloaded_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_ASR_MODEL)
    parser.add_argument("--output", type=Path)
    arguments = parser.parse_args()
    output = arguments.output or ASR_MODELS_DIR / f"faster-whisper-{arguments.model.rsplit('/', 1)[-1]}"
    provision_model(arguments.model, output)


if __name__ == "__main__":
    main()
