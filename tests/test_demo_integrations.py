from io import BytesIO
import json
from pathlib import Path
from threading import Event
import time
from types import SimpleNamespace

import av
import pytest

from backend.app import create_app
from backend.asr import FakeASR, TranscriptSegment
from backend import meet_demo, nylas_meet
from demo import meet_bot


DEMO_MP3 = Path(__file__).resolve().parents[1] / "frontend" / "demo-call.mp3"
TOKEN = "integration-test-token"


@pytest.fixture
def client():
    asr = FakeASR((TranscriptSegment(100, 900, "You are useless", 0.9),))
    return create_app({"DEMO_TOKEN": TOKEN, "NYLAS_API_KEY": "dashboard-test-key"}, asr=asr).test_client()


def webm_audio(samples, rate=48000):
    data = BytesIO()
    with av.open(data, mode="w", format="webm") as output:
        stream = output.add_stream("libopus", rate=rate, layout="mono")
        frame = av.AudioFrame(format="s16", layout="mono", samples=len(samples) // 2)
        frame.sample_rate = rate
        frame.planes[0].update(samples)
        for packet in stream.encode(frame):
            output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    return data.getvalue()


def upload(client, audio, source, **options):
    return client.post("/api/v1/demo/audio", data={
        "capture_source": source,
        "audio": (BytesIO(audio), "capture"),
    }, **options)


@pytest.mark.parametrize(("source", "platform"), [
    ("chrome_tab", "Chrome extension"),
    ("meet_bot", "Google Meet bot"),
    ("meet_replay", "Google Meet bot · Replay"),
])
def test_demo_captures_use_the_existing_analyzer_and_flag_log(client, source, platform):
    if source == "chrome_tab":
        audio = webm_audio(b"\x00\x40\x00\xc0" * 24000)
    else:
        audio = DEMO_MP3.read_bytes()
    response = upload(client, audio, source, headers={
        meet_bot.TOKEN_HEADER: TOKEN,
        "Origin": "chrome-extension://aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    })
    assert response.status_code == 200
    result = response.get_json()
    assert result["input"]["kind"] == "audio"
    incident = result["incidents"][0]
    assert incident["category"] == "demeaning_insult"
    flag, = client.get("/api/v1/flags").get_json()["flags"]
    assert (flag["platform"], flag["inputSource"], flag["person"]) == (platform, platform, None)
    assert (flag["startMs"], flag["endMs"]) == (100, 900)
    assert flag["id"] == f"{result['analysis_id']}-1"


def test_demo_route_rejects_untrusted_connections_without_saving_flags(client):
    assert client.head("/api/v1/demo/audio", headers={meet_bot.TOKEN_HEADER: TOKEN}).status_code == 204
    assert client.head("/api/v1/demo/audio", headers={meet_bot.TOKEN_HEADER: "wrong"}).status_code == 401
    assert create_app({"DEMO_TOKEN": ""}).test_client().head("/api/v1/demo/audio").status_code == 503

    for options in (
        {"base_url": "http://external.example"},
        {"environ_overrides": {"REMOTE_ADDR": "192.0.2.2"}},
        {"headers": {"X-Forwarded-For": "127.0.0.1", meet_bot.TOKEN_HEADER: TOKEN}},
    ):
        options.setdefault("headers", {meet_bot.TOKEN_HEADER: TOKEN})
        assert upload(client, DEMO_MP3.read_bytes(), "meet_bot", **options).status_code == 403
    assert client.get("/api/v1/flags").get_json() == {"flags": []}


def test_silent_corrupt_and_long_demo_audio_do_not_add_flags(client):
    headers = {meet_bot.TOKEN_HEADER: TOKEN}
    silent = webm_audio(bytes(48000 * 2))
    response = upload(client, silent, "chrome_tab", headers=headers)
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "silent_audio"
    corrupt = upload(client, b"bad data", "meet_bot", headers=headers)
    assert corrupt.get_json()["error"]["code"] == "invalid_demo_audio"
    too_long = webm_audio(bytes(31 * 48000 * 2))
    response = upload(client, too_long, "chrome_tab", headers=headers)
    assert response.get_json()["error"]["code"] == "demo_audio_too_long"
    assert client.get("/api/v1/flags").get_json() == {"flags": []}


def test_full_meet_recording_saves_flags_on_the_meeting_timeline(client):
    data = BytesIO()
    rate = 44100
    with av.open(data, mode="w", format="mp3") as output:
        stream = output.add_stream("libmp3lame", rate=rate, layout="mono")
        stream.bit_rate = 320000
        samples = (b"\x00\x40" * 21 + b"\x00\xc0" * 21) * (rate // 42)
        for second in range(65):
            frame = av.AudioFrame(format="s16", layout="mono", samples=rate)
            frame.sample_rate = rate
            frame.pts = second * rate
            frame.planes[0].update(samples)
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)

    recording = data.getvalue()
    assert len(recording) > 2 * 1024 * 1024
    response = client.post("/api/v1/demo/audio?capture_source=meet_bot", data=recording,
                           content_type="audio/mpeg", headers={meet_bot.TOKEN_HEADER: TOKEN})
    assert response.status_code == 200
    result = response.get_json()
    assert result["input"]["duration_ms"] == 65000
    assert [segment["start_ms"] for segment in result["transcript"]] == [100, 60100]
    assert [(item["start_ms"], item["end_ms"], item["segment_index"]) for item in result["incidents"]] == [
        (100, 900, 0), (60100, 60900, 1),
    ]
    flags = client.get("/api/v1/flags").get_json()["flags"]
    assert sorted((flag["startMs"], flag["platform"]) for flag in flags) == [
        (100, "Google Meet bot"), (60100, "Google Meet bot"),
    ]


def test_meet_bot_waits_for_meeting_end_and_retrieves_mp3(monkeypatch, capsys):
    calls = []
    url = "https://recording.example/audio.mp3"
    base = "https://api.us.nylas.com/v3/notetakers"
    states = iter(["connecting", *["attending"] * 16, "disconnected", "processing", "media_available"])
    bot = meet_bot.NylasBot("test-key", "us")

    def open_request(request, *, timeout):
        if isinstance(request, str):
            assert request == url
            calls.append(("GET", url))
            return BytesIO(b"mp3")
        method, target = request.get_method(), request.full_url
        calls.append((method, target))
        assert request.get_header("Authorization") == "Bearer test-key"
        if (method, target) == ("POST", base):
            settings = json.loads(request.data)
            assert settings["meeting_link"] == "https://meet.google.com/abc-defg-hij"
            assert settings["notetaker_settings"]["name"] == "Profanity Demo Bot"
            assert settings["notetaker_settings"]["recording_type"] == "audio"
            assert settings["notetaker_settings"]["transcription"] is False
            assert settings["notetaker_settings"]["leave_after_silence_seconds"] == 3600
            result = {"data": {"id": "demo-bot"}}
        elif (method, target) == ("GET", base + "/demo-bot/media"):
            result = {"data": {"recording": {"url": url, "type": "audio/mpeg"}}}
        elif (method, target) == ("GET", base + "/demo-bot/history"):
            result = {"data": {"events": [{"data": {"state": "connecting", "meeting_state": "waiting_for_entry"}}]}}
        else:
            assert (method, target) == ("GET", base + "/demo-bot")
            result = {"data": {"state": next(states)}}
        return BytesIO(json.dumps(result).encode())

    monkeypatch.setattr(nylas_meet.NYLAS_HTTP, "open", open_request)
    monkeypatch.setattr(nylas_meet, "POLL_SECONDS", 0)
    with meet_bot.capture_from_terminal(bot, "https://meet.google.com/abc-defg-hij") as recording:
        assert recording.read() == b"mp3"
    assert ("POST", base + "/demo-bot/leave") not in calls
    output = capsys.readouterr().out
    assert "Waiting room. Admit Profanity Demo Bot" in output
    assert "Recording until the meeting ends" in output
    assert calls[-2:] == [("GET", base + "/demo-bot/media"), ("GET", url)]


def test_meet_bot_can_still_stop_recording_early(monkeypatch):
    stop = Event()
    actions = []
    bot = SimpleNamespace(create=lambda _url: "demo-bot", retrieve=lambda _id, timeout: {"state": "attending"},
                          stop=actions.append)
    monkeypatch.setattr(nylas_meet, "wait_for_audio", lambda _bot, _id: BytesIO(b"mp3"))

    def publish(state):
        if state == "recording":
            stop.set()

    with nylas_meet.capture(bot, "https://meet.google.com/abc-defg-hij", stop, publish) as recording:
        assert recording.read() == b"mp3"
    assert actions == ["demo-bot"]


def test_meet_entry_denial_stops_bot_and_timeout_reports_replay(monkeypatch):
    actions = []
    bot = SimpleNamespace(
        create=lambda _url: "demo-bot",
        retrieve=lambda _id, timeout: {"state": "failed_entry"},
        stop=actions.append,
    )
    with pytest.raises(meet_bot.DemoError, match="failed_entry"):
        nylas_meet.capture(bot, "https://meet.google.com/abc-defg-hij", Event(), lambda _: None)
    assert actions == ["demo-bot"]

    monkeypatch.setattr(nylas_meet, "PROCESSING_SECONDS", 0)
    with pytest.raises(meet_bot.DemoError, match="saved rehearsal"):
        nylas_meet.wait_for_audio(bot, "demo-bot")


def test_meet_join_timeout_cancels_bot_before_entry(monkeypatch):
    calls = []
    bot = meet_bot.NylasBot("test-key", "us")

    def request(path="", *, method="GET", **kwargs):
        calls.append((method, path))
        return {"data": {"id": "demo-bot", "state": "waiting_for_entry"}}

    monkeypatch.setattr(bot, "request", request)
    monkeypatch.setattr(nylas_meet, "JOIN_SECONDS", 0)
    with pytest.raises(meet_bot.DemoError, match="Timed out waiting"):
        nylas_meet.capture(bot, "https://meet.google.com/abc-defg-hij", Event(), lambda _: None)
    assert calls[-1] == ("DELETE", "/demo-bot/cancel")


def test_offline_analyzer_blocks_bot_before_start(monkeypatch):
    def offline(_request, timeout):
        raise meet_bot.URLError("offline")

    monkeypatch.setattr(meet_bot.LOCAL_HTTP, "open", offline)
    with pytest.raises(meet_bot.DemoError, match="did not respond"):
        meet_bot.local_request(TOKEN)


def test_dashboard_controls_start_stop_and_save_meet_flags(monkeypatch, client):
    recording = Event()

    def capture(bot, meeting_url, stop, publish):
        assert bot.key == "dashboard-test-key"
        assert meeting_url == "https://meet.google.com/abc-defg-hij"
        publish("joining")
        publish("recording")
        recording.set()
        assert stop.wait(3)
        publish("processing")
        return DEMO_MP3.open("rb")

    monkeypatch.setattr(meet_demo, "capture", capture)
    endpoint = "/api/v1/demo/meet"
    assert client.get(endpoint).get_json()["configured"] is True
    response = client.post(endpoint, json={
        "meeting_url": "http://meet.google.com/abc-defg-hij?authuser=0",
    })
    assert response.status_code == 202
    assert recording.wait(3)
    current = client.get(endpoint).get_json()
    assert current["state"] == "recording"
    assert current["configured"] is True
    assert "dashboard-test-key" not in repr(current)
    assert client.post(endpoint, json={"meeting_url": "https://meet.google.com/abc-defg-hij"}).status_code == 409
    assert client.post(endpoint + "/stop", json={"id": "stale-id"}).status_code == 409
    assert client.post(endpoint + "/stop", json={"id": current["id"]}).status_code == 200

    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        finished = client.get(endpoint).get_json()
        if finished["state"] in {"complete", "error"}:
            break
        time.sleep(0.02)
    assert finished == {"id": current["id"], "state": "complete", "flags": 1, "configured": True}
    flag, = client.get("/api/v1/flags").get_json()["flags"]
    assert flag["platform"] == "Google Meet bot"
    assert flag["startMs"] == 100


def test_dashboard_meet_controls_reject_cross_origin_and_bad_links(client):
    endpoint = "/api/v1/demo/meet"
    assert client.get(endpoint, base_url="http://external.example").status_code == 403
    assert client.post(endpoint, json={}, headers={"Origin": "https://external.example"}).status_code == 403
    assert client.post(endpoint + "/stop", json={}, headers={"Origin": "https://external.example"}).status_code == 403
    assert client.post(endpoint, json={"meeting_url": "https://example.com"}).status_code == 422


def test_dashboard_meet_requires_server_credentials():
    client = create_app({"NYLAS_API_KEY": ""}).test_client()
    endpoint = "/api/v1/demo/meet"
    assert client.get(endpoint).get_json()["configured"] is False
    response = client.post(endpoint, json={
        "meeting_url": "https://meet.google.com/abc-defg-hij", "api_key": "ignored-browser-credential",
    })
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "meet_not_configured"


def test_dashboard_can_cancel_a_waiting_bot(monkeypatch, client):
    class WaitingBot:
        def __init__(self, key, region):
            self.was_stopped = False

        def create(self, meeting_url):
            return "waiting-id"

        def retrieve(self, bot_id, timeout):
            return {"state": "waiting_for_entry"}

        def stop(self, bot_id):
            assert not self.was_stopped
            self.was_stopped = True

    monkeypatch.setattr(meet_demo, "NylasBot", WaitingBot)
    endpoint = "/api/v1/demo/meet"
    response = client.post(endpoint, json={"meeting_url": "https://meet.google.com/abc-defg-hij"})
    assert response.status_code == 202
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        current = client.get(endpoint).get_json()
        if current["state"] == "waiting":
            break
        time.sleep(0.02)
    assert current["state"] == "waiting"
    assert client.post(endpoint + "/stop", json={"id": current["id"]}).status_code == 200
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        finished = client.get(endpoint).get_json()
        if finished["state"] == "cancelled":
            break
        time.sleep(0.02)
    assert finished["state"] == "cancelled"
    assert client.get("/api/v1/flags").get_json() == {"flags": []}
