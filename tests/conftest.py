import pytest


@pytest.fixture(autouse=True)
def isolate_flag_history(tmp_path, monkeypatch):
    monkeypatch.setenv("PROFANITY_FLAG_HISTORY_PATH", str(tmp_path / "flags.sqlite3"))
