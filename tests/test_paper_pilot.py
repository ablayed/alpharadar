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
        "paper_scan_command",
        "paper_status_command",
        "paper_callback",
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
        callback_query=query,
        effective_chat=SimpleNamespace(id=42, type="private"),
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


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("symbols", "expected"),
    [
        (
            ("TAO", "PENDLE", "SOL", "AAVE", "LINK"),
            (
                "TAO: fresh data, no setup",
                "PENDLE: stale data",
                "SOL: feed failure",
                "AAVE: data unavailable",
                "LINK: feed failure",
            ),
        ),
        (("TAO",), ("TAO: latest candle present; outside the 15-minute scan window",)),
    ],
)
async def test_pilot_commands_distinguish_feed_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    symbols: tuple[str, ...],
    expected: tuple[str, ...],
) -> None:
    interval = 4 * 3600
    now = 21 * interval + (1000 if len(symbols) == 1 else 5)
    monkeypatch.setattr("src.paper_pilot.time.time", lambda: now)
    monkeypatch.setattr(bot, "_now", lambda: now)
    config = Pilot("123456789:" + "x" * 36, 42, now + 1800, tmp_path / "pilot.db", symbols)
    app = build(config)
    telegram = SimpleNamespace(
        get_chat=AsyncMock(return_value=SimpleNamespace(id=42, type="private")),
        send_message=AsyncMock(),
        username="Hustlertrade_bot",
    )
    queue = Mock()
    runtime = SimpleNamespace(bot=telegram, job_queue=queue, bot_data={})
    assert app.post_init is not None
    await app.post_init(runtime)
    telegram.send_message.reset_mock()
    bars = [[0, 0, "100", 0, "99", 0, (i + 1) * interval * 1000 - 1] for i in range(21)]
    earlier = [[0, 0, "100", 0, "99", 0, i * interval * 1000 - 1] for i in range(1, 21)]
    by_pair = {
        "TAOUSDT": bars,
        "PENDLEUSDT": earlier,
        "AAVEUSDT": bars[:3] + bars[4:],
        "LINKUSDT": {"code": "unexpected"},
    }

    def get(_url: str, *, params: dict[str, object]) -> Mock:
        if params["symbol"] == "SOLUSDT":
            raise bot.httpx.ConnectError("simulated private probe string")
        return Mock(json=Mock(return_value=by_pair[params["symbol"]]))

    market = AsyncMock()
    market.__aenter__.return_value.get.side_effect = get
    monkeypatch.setattr(bot.httpx, "AsyncClient", lambda **_: market)
    message = SimpleNamespace(reply_text=AsyncMock())
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(type="private", id=42),
        effective_user=SimpleNamespace(id=42),
        effective_message=message,
    )
    ctx = SimpleNamespace(bot_data=runtime.bot_data, bot=telegram)
    scan, status, _ = (handler.callback for handler in app.handlers[0])
    await status(update, ctx)
    assert "No completed paper scan since startup" in message.reply_text.await_args.args[0]
    await scan(update, ctx)
    telegram.send_message.assert_awaited_once()
    manual = telegram.send_message.await_args.kwargs["text"]
    assert "New paper alerts: 0" in manual
    assert "simulated private probe string" not in manual
    assert all(row in manual for row in expected)
    await status(update, ctx)
    latest = message.reply_text.await_args.args[0]
    assert "Last completed paper scan (since startup)" in latest
    assert all(row in latest for row in expected)
    telegram.send_message.reset_mock()
    cron = next(c for c in queue.run_repeating.call_args_list if c.kwargs["name"] == "paper_scan")
    await cron.args[0](ctx)
    telegram.send_message.assert_not_awaited()
