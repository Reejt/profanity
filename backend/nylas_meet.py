"""Nylas meeting capture shared by the dashboard and command-line demo."""
from __future__ import annotations

import json
import re
from shutil import copyfileobj
from tempfile import TemporaryFile
from threading import Event
import time
from typing import BinaryIO, Callable
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

POLL_SECONDS = 2
JOIN_SECONDS = 210
PROCESSING_SECONDS = 900
BEFORE_JOIN = {"scheduled", "connecting", "waiting_for_entry"}
MEDIA_FAILED = {"failed_entry", "media_error", "media_deleted"}
MEDIA_READY = {"available", "media_available"}
ENDED = {"disconnected", "worker_finished", "processing", "media_processing"} | MEDIA_READY | MEDIA_FAILED


class DemoError(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, url):
        # API keys and signed download URLs must stay on their intended requests.
        return None


NYLAS_HTTP = build_opener(NoRedirect())


class NylasBot:
    def __init__(self, key: str, region: str):
        if region not in {"us", "eu"}:
            raise DemoError("Set NYLAS_API_REGION to us or eu, matching your Nylas application.")
        self.base_url = f"https://api.{region}.nylas.com/v3/notetakers"
        self.key = key

    def request(self, path: str = "", *, method: str = "GET", body=None, timeout: float = 10):
        request = Request(
            self.base_url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={"Authorization": f"Bearer {self.key}", "Accept": "application/json", "Content-Type": "application/json"},
            method=method,
        )
        try:
            with NYLAS_HTTP.open(request, timeout=timeout) as response:
                payload = response.read(1024 * 1024)
                return json.loads(payload) if payload else {}
        except HTTPError as error:
            raise DemoError(f"Nylas returned HTTP {error.code}. Check the application region, key, and meeting access.") from error
        except (URLError, TimeoutError, ValueError) as error:
            raise DemoError("Could not read a response from Nylas. Check your connection and application region.") from error

    def create(self, meeting_url: str) -> str:
        bot = self.request(method="POST", body={
            "meeting_link": meeting_url,
            "notetaker_settings": {
                "name": "Profanity Demo Bot",
                "recording_type": "audio",
                "transcription": False,
                "summary": False,
                "action_items": False,
                "leave_after_silence_seconds": 3600,
                "retention_time": 3600,
            },
        })
        bot_id = (bot.get("data") or {}).get("id")
        if not isinstance(bot_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", bot_id):
            raise DemoError("Nylas did not return a usable bot ID. Check the Nylas dashboard for its status.")
        return bot_id

    def retrieve(self, bot_id: str, timeout: float = 10):
        return self.request(f"/{bot_id}", timeout=timeout).get("data") or {}

    def stop(self, bot_id: str) -> None:
        state = self.retrieve(bot_id).get("state")
        if state in ENDED:
            return
        cancelled_before_join = state in BEFORE_JOIN
        try:
            if cancelled_before_join:
                self.request(f"/{bot_id}/cancel", method="DELETE")
            else:
                self.request(f"/{bot_id}/leave", method="POST")
        except DemoError:
            # The host may have admitted the bot or ended the call during the request.
            current = self.retrieve(bot_id).get("state")
            if current in ENDED:
                return
            if not cancelled_before_join or current != "attending":
                raise
            self.request(f"/{bot_id}/leave", method="POST")


def wait_for_recording(bot: NylasBot, bot_id: str, stop: Event, publish: Callable[[str], None]) -> bool:
    deadline = time.monotonic() + JOIN_SECONDS
    waiting_shown = False
    next_history_check = 0.0
    while not stop.is_set() and (remaining := deadline - time.monotonic()) > 0:
        status = bot.retrieve(bot_id, timeout=min(10, remaining)).get("state")
        if status == "attending":
            return not stop.is_set()
        if status in ENDED:
            raise DemoError(f"The bot could not start recording ({status}). Use a test meeting that admits guests.")
        waiting = status == "waiting_for_entry"
        if status == "connecting" and not waiting_shown and time.monotonic() >= next_history_check:
            next_history_check = time.monotonic() + 5
            # Nylas can report the lobby in event history while the bot remains connecting.
            try:
                history = bot.request(f"/{bot_id}/history", timeout=min(5, remaining)).get("data") or {}
                waiting = any(
                    (event.get("data") or {}).get("meeting_state") == "waiting_for_entry"
                    for event in history.get("events", [])
                )
            except DemoError:
                pass
        if waiting and not waiting_shown:
            publish("waiting")
            waiting_shown = True
        stop.wait(min(POLL_SECONDS, max(0, deadline - time.monotonic())))
    if stop.is_set():
        return False
    raise DemoError("Timed out waiting for the bot to record. Check the Meet waiting room and guest access.")


def wait_for_meeting_end(bot: NylasBot, bot_id: str, stop: Event) -> bool:
    while not stop.wait(POLL_SECONDS):
        try:
            if bot.retrieve(bot_id).get("state") in ENDED:
                return True
        except DemoError as error:
            cause = error.__cause__
            if isinstance(cause, HTTPError):
                if cause.code == 429 or cause.code >= 500:
                    stop.wait(5)
                    continue
            elif isinstance(cause, (URLError, TimeoutError)):
                continue
            raise
    return False


def wait_for_audio(bot: NylasBot, bot_id: str) -> BinaryIO:
    deadline = time.monotonic() + PROCESSING_SECONDS
    while (remaining := deadline - time.monotonic()) > 0:
        state = bot.retrieve(bot_id, timeout=min(10, remaining)).get("state")
        if state in MEDIA_FAILED:
            raise DemoError(f"Nylas audio is unavailable ({state}). Use a saved rehearsal recording.")
        if state in MEDIA_READY:
            media = bot.request(f"/{bot_id}/media").get("data") or {}
            url = (media.get("recording") or {}).get("url")
            if not isinstance(url, str) or not url:
                raise DemoError("Nylas did not return a recording URL. Use a saved rehearsal recording.")
            return download_audio(url)
        time.sleep(min(POLL_SECONDS, max(0, deadline - time.monotonic())))
    raise DemoError("Nylas audio was not ready within 15 minutes. Use a saved rehearsal recording.")


def download_audio(url: str) -> BinaryIO:
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname or parts.username:
        raise DemoError("Nylas returned an invalid recording download URL.")
    recording = TemporaryFile()
    try:
        with NYLAS_HTTP.open(url, timeout=20) as response:
            copyfileobj(response, recording)
        if recording.tell() == 0:
            raise DemoError("Nylas returned an empty recording.")
        recording.seek(0)
        return recording
    except (URLError, OSError) as error:
        recording.close()
        raise DemoError("Could not download the recording from Nylas.") from error
    except BaseException:
        recording.close()
        raise


def validate_meet_link(url: str) -> str:
    parts = urlsplit(url.strip())
    if parts.scheme not in {"http", "https"} or parts.netloc != "meet.google.com" or not re.fullmatch(r"/[a-z]{3}-[a-z]{4}-[a-z]{3}/?", parts.path):
        raise DemoError("Enter a Google Meet link like https://meet.google.com/abc-defg-hij.")
    return "https://meet.google.com" + parts.path.rstrip("/")


def capture(
    bot: NylasBot, meeting_url: str, stop: Event, publish: Callable[[str], None],
) -> BinaryIO | None:
    if stop.is_set():
        return None
    bot_id = bot.create(meeting_url)
    ended = False
    try:
        publish("joining")
        recorded = wait_for_recording(bot, bot_id, stop, publish)
        if recorded:
            publish("recording")
            ended = wait_for_meeting_end(bot, bot_id, stop)
    finally:
        if not ended:
            try:
                bot.stop(bot_id)
            except DemoError as error:
                raise DemoError("Could not confirm the bot stopped. Remove it in Google Meet if it is still present.") from error
    if not recorded:
        return None
    publish("processing")
    return wait_for_audio(bot, bot_id)
