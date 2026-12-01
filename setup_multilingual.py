"""Provision the pinned multilingual model for local inference."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.request import urlopen

from backend.multilingual import DEFAULT_PATH, FILES, MODEL_ID, REVISION, verify_files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_PATH)
    output = parser.parse_args().output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        try:
            verify_files(output)
        except (OSError, ValueError) as error:
            parser.error(f"{error}. Choose a new --output path or move the existing directory.")
    else:
        try:
            with TemporaryDirectory(dir=output.parent) as temporary:
                staging = Path(temporary) / "model"
                for filename in FILES:
                    target = staging / filename
                    target.parent.mkdir(parents=True, exist_ok=True)
                    url = f"https://huggingface.co/{MODEL_ID}/resolve/{REVISION}/{filename}"
                    with urlopen(url, timeout=60) as source, target.open("wb") as handle:
                        copyfileobj(source, handle)
                verify_files(staging)
                staging.rename(output)
        except (OSError, ValueError) as error:
            parser.error(f"Could not provision the multilingual model: {error}")
    print(f"Verified multilingual model at {output}")


if __name__ == "__main__":
    main()
