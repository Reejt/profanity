"""Control one Google Meet demo from the local dashboard."""
from __future__ import annotations

import logging
import re
from threading import Event, Lock, Thread
from typing import BinaryIO, Callable
from urllib.error import HTTPError
from uuid import uuid4

from .nylas_meet import DemoError, NylasBot, capture, validate_meet_link
from .service import AnalysisError


STOPPABLE = {"starting", "joining", "waiting", "recording"}
ACTIVE = STOPPABLE | {"stopping", "processing", "analyzing"}
logger = logging.getLogger(__name__)


class MeetDemo:
    def __init__(self, api_key: str, region: str, analyze: Callable[[BinaryIO], int]):
        api_key = api_key.strip()
        self._key = api_key if re.fullmatch(r"[!-~]{1,256}", api_key) else ""
        self._region = region
        self._analyze = analyze
        self._lock = Lock()
        self._state = {"id": None, "state": "ready"}
        self._stop = Event()

    def _snapshot(self) -> dict:
        return {**self._state, "configured": bool(self._key)}

    def status(self) -> dict:
        with self._lock:
            return self._snapshot()

    def start(self, meeting_url: object) -> dict:
        if not isinstance(meeting_url, str) or len(meeting_url) > 2048:
            raise AnalysisError("invalid_meet_link", "Enter a valid Google Meet link.")
        try:
            meeting_url = validate_meet_link(meeting_url)
        except (DemoError, ValueError) as error:
            raise AnalysisError("invalid_meet_link", "Enter a Google Meet link such as https://meet.google.com/abc-defg-hij.") from error
        with self._lock:
            if self._state["state"] in ACTIVE:
                raise AnalysisError("meet_busy", "A Google Meet demo is already running.", 409)
            if not self._key:
                raise AnalysisError("meet_not_configured", "The Meet bot needs setup on the local server.", 503)
            try:
                bot = NylasBot(self._key, self._region)
            except DemoError as error:
                raise AnalysisError("invalid_nylas_region", str(error)) from error

            run_id = uuid4().hex
            self._state = {"id": run_id, "state": "starting"}
            self._stop = Event()
            Thread(target=self._run, args=(bot, meeting_url, self._stop), daemon=True).start()
            return self._snapshot()

    def stop(self, run_id: object) -> dict:
        with self._lock:
            if not isinstance(run_id, str) or run_id != self._state["id"]:
                raise AnalysisError("meet_changed", "The selected Meet run has changed. Check its current status.", 409)
            if self._state["state"] in STOPPABLE:
                self._state["state"] = "stopping"
                self._stop.set()
            return self._snapshot()

    def _run(self, bot: NylasBot, meeting_url: str, stop: Event) -> None:
        def publish(state: str, **details):
            with self._lock:
                if not (stop.is_set() and state in STOPPABLE):
                    self._state.update(state=state, **details)

        try:
            audio = capture(bot, meeting_url, stop, publish)
            if audio is None:
                publish("cancelled")
                return
            publish("analyzing")
            with audio:
                flags = self._analyze(audio)
            publish("complete", flags=flags)
        except (DemoError, AnalysisError) as error:
            if isinstance(error.__cause__, HTTPError) and error.__cause__.code == 401:
                with self._lock:
                    self._key = ""
                publish("error", detail="Nylas could not authorize the bot. Check the local server setup.")
            else:
                publish("error", detail=str(error))
        except Exception:
            logger.exception("Google Meet demo failed")
            publish("error", detail="The demo could not finish. Check the local analyzer and Google Meet.")
