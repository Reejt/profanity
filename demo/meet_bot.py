"""Join a scripted Google Meet with Nylas and send its audio to local analysis."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import getpass
import json
import os
from pathlib import Path
from shutil import copyfileobj
import sys
import threading
from typing import BinaryIO
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import ProxyHandler, Request, build_opener

from backend.nylas_meet import (
    DemoError, NoRedirect, NylasBot, capture, validate_meet_link,
)


DEMO_ENDPOINT = "http://127.0.0.1:5002/api/v1/demo/audio"
DASHBOARD_URL = "http://127.0.0.1:5002/flags.html"
TOKEN_HEADER = "X-Profanity-Demo-Token"
LOCAL_HTTP = build_opener(ProxyHandler({}), NoRedirect())


def local_request(token: str, *, payload: BinaryIO | None = None, source: str = ""):
    headers = {TOKEN_HEADER: token}
    endpoint = DEMO_ENDPOINT
    if payload is not None:
        size = payload.seek(0, os.SEEK_END)
        payload.seek(0)
        if not size:
            raise DemoError("The recording must contain audio.")
        headers.update({"Content-Type": "audio/mpeg", "Content-Length": str(size)})
        endpoint += "?" + urlencode({"capture_source": source})

    request = Request(endpoint, headers=headers, data=payload, method="POST" if payload is not None else "HEAD")
    try:
        with LOCAL_HTTP.open(request, timeout=1800 if payload is not None else 3) as response:
            return json.load(response) if payload is not None else None
    except HTTPError as error:
        if error.code == 401:
            message = "The demo token does not match the running server."
        elif payload is None:
            message = "Start the local server with PROFANITY_DEMO_TOKEN to enable demo audio."
        else:
            try:
                message = json.load(error)["error"]["message"]
            except (KeyError, TypeError, ValueError):
                message = f"The local analyzer returned HTTP {error.code}."
        raise DemoError(message) from error
    except (URLError, TimeoutError, ValueError) as error:
        raise DemoError("The local analyzer did not respond. Check port 5002 and the running models.") from error


def capture_from_terminal(bot: NylasBot, meeting_url: str) -> BinaryIO | None:
    stop = threading.Event()

    def read_enter():
        if sys.stdin.readline():
            stop.set()

    def announce(state: str):
        messages = {
            "joining": "Joining Google Meet as Profanity Demo Bot.",
            "waiting": "Waiting room. Admit Profanity Demo Bot in Google Meet.",
            "recording": "Recording until the meeting ends. Press Enter to finish early.",
            "processing": "Waiting for Nylas to process the audio recording…",
        }
        print(messages[state], flush=True)
        if state == "recording" and sys.stdin.isatty():
            threading.Thread(target=read_enter, daemon=True).start()

    return capture(bot, meeting_url, stop, announce)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--meet", metavar="URL", help="Record a Google Meet and analyze it after the call")
    mode.add_argument("--replay", metavar="MP3", type=Path, help="Analyze a saved rehearsal audio clip")
    parser.add_argument("--save-audio", metavar="MP3", type=Path, help="Save a private copy of the Meet recording for rehearsal")
    args = parser.parse_args()
    if args.save_audio and not args.meet:
        parser.error("--save-audio requires --meet")

    try:
        token = os.environ.get("PROFANITY_DEMO_TOKEN", "")
        if not token:
            raise DemoError("Set PROFANITY_DEMO_TOKEN to the token used to start the local server.")
        local_request(token)
        with ExitStack() as files:
            if args.replay:
                audio = files.enter_context(args.replay.open("rb"))
                source = "meet_replay"
                print("Analyzing a saved rehearsal recording (replay).", flush=True)
            else:
                key = os.environ.get("NYLAS_API_KEY", "").strip()
                if not key and sys.stdin.isatty():
                    key = getpass.getpass("Nylas API key (hidden): ").strip()
                if not key:
                    raise DemoError("Set NYLAS_API_KEY in your terminal to join a real Meet.")
                meeting_url = validate_meet_link(args.meet)
                if args.save_audio and args.save_audio.exists():
                    raise DemoError("Choose a new --save-audio path to preserve the existing recording.")
                audio = capture_from_terminal(NylasBot(key, os.environ.get("NYLAS_API_REGION", "us")), meeting_url)
                if audio is None:
                    return 0
                files.enter_context(audio)
                source = "meet_bot"
                if args.save_audio:
                    descriptor = os.open(args.save_audio, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                    with os.fdopen(descriptor, "wb") as file:
                        copyfileobj(audio, file)
                    print(f"Saved rehearsal audio to {args.save_audio}.", flush=True)
                print("Analyzing the Meet recording with the local models…", flush=True)

            result = local_request(token, payload=audio, source=source)
        count = len(result["incidents"])
        print(f"{count} flag{'s' if count != 1 else ''}. Open {DASHBOARD_URL}")
        return 0
    except (DemoError, OSError, ValueError) as error:
        print(f"Demo error — {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Demo cancelled.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
