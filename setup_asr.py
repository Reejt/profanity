"""Provision the local Faster-Whisper model used by the demo."""

from __future__ import annotations

import argparse
from pathlib import Path


DEFAULT_MODEL = "small"
DEFAULT_OUTPUT = Path(__file__).resolve().parent / ".models" / "faster-whisper-small"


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
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    arguments = parser.parse_args()
    provision_model(arguments.model, arguments.output)


if __name__ == "__main__":
    main()
