from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from src.bot import paper as bot
from src.paper import Quote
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


@pytest.mark.asyncio
async def test_scheduled_alert_needs_owner_approval_before_simulated_fill(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # A real scheduled handler, real paper ledger and synthetic market/Telegram I/O.
    window = 4 * 3600
    now = 21 * window + 2
    monkeypatch.setattr("src.paper_pilot.time.time", lambda: now)
    monkeypatch.setattr(bot, "_now", lambda: now)
    config = Pilot("123456789:" + "x" * 36, 42, now + 1800, tmp_path / "pilot.db", ("TAO",))
    app = build(config)
    telegram = SimpleNamespace(
        username="Hustlertrade_bot",
        get_chat=AsyncMock(return_value=SimpleNamespace(id=42, type="private")),
        send_message=AsyncMock(),
    )
    queue = Mock()
    runtime = SimpleNamespace(bot=telegram, job_queue=queue, bot_data={})
    assert app.post_init is not None
    await app.post_init(runtime)
    cron = next(c for c in queue.run_repeating.call_args_list if c.kwargs["name"] == "paper_scan")
    assert cron.kwargs["interval"] == 300
    telegram.send_message.reset_mock()

    bars = [[0, 0, "100", 0, "99", 0, window * (i + 1) * 1000 - 1] for i in range(21)]
    market = AsyncMock()
    api = market.__aenter__.return_value
    api.get.return_value = Mock(json=Mock(return_value=bars))
    monkeypatch.setattr(bot.httpx, "AsyncClient", lambda **_: market)
    fresh_quote = AsyncMock(return_value=Quote("TAO", now, D("100.99"), D("101.01")))
    monkeypatch.setattr(bot, "_quote", fresh_quote)
    context = SimpleNamespace(bot_data=runtime.bot_data, bot=telegram)
    job = cron.args[0]
    book = runtime.bot_data["paper_book"]

    await job(context)
    telegram.send_message.assert_not_awaited()
    bars[-1][4] = "101"
    await job(context)
    await job(context)
    telegram.send_message.assert_awaited_once()
    alert = telegram.send_message.await_args.kwargs
    assert alert["chat_id"] == 42
    assert book.summary()["counts"] == {"pending": 1}
    fresh_quote.assert_not_awaited()
    approve, skip = alert["reply_markup"].inline_keyboard[0]
    assert (approve.text, skip.text) == ("Approve paper trade", "Pass")

    query = SimpleNamespace(
        data=approve.callback_data, answer=AsyncMock(), edit_message_text=AsyncMock()
    )
    update = SimpleNamespace(
        callback_query=query, effective_chat=SimpleNamespace(id=42, type="private"),
        effective_user=SimpleNamespace(id=42),
    )
    callback = app.handlers[0][-1].callback
    # Paper entry requires a quote obtained strictly after approval.
    times = iter([now, now + 1])
    monkeypatch.setattr(bot, "_now", lambda: next(times))
    fresh_quote.return_value = Quote("TAO", now + 1, D("100.99"), D("101.01"))
    await callback(update, context)
    fresh_quote.assert_awaited_once()
    assert book.summary()["counts"] == {"filled": 1}
    assert "No real order was placed" in query.edit_message_text.await_args.args[0]