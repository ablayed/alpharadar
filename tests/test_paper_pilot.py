from pathlib import Path

import pytest

from src.paper_pilot import MAX_SECONDS, Pilot, build


def test_pilot_isolated_handlers(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    token = "123456789:" + "x" * 36
    monkeypatch.setenv("PILOT_TELEGRAM_TOKEN", token)
    monkeypatch.setenv("PILOT_TELEGRAM_OWNER", "42")
    monkeypatch.setenv("PILOT_EXPIRES_UTC", "200")
    monkeypatch.setenv("PILOT_DB", str(tmp_path / "pilot.sqlite"))
    config = Pilot.from_env(100)
    assert token not in repr(config)
    handlers = build(config).handlers[0]
    assert [handler.callback.__name__ for handler in handlers] == [
        "paper_scan_command", "paper_status_command", "paper_callback"
    ]


@pytest.mark.parametrize("expiry", [100, 99, 101 + MAX_SECONDS])
def test_invalid_pilot_expiry(monkeypatch: pytest.MonkeyPatch, expiry: int) -> None:
    monkeypatch.setenv("PILOT_TELEGRAM_TOKEN", "present")
    monkeypatch.setenv("PILOT_TELEGRAM_OWNER", "42")
    monkeypatch.setenv("PILOT_EXPIRES_UTC", str(expiry))
    with pytest.raises(ValueError):
        Pilot.from_env(100)