from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from decimal import Decimal as D
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src import paper
from src.bot import paper as bot


def proposal(symbol="TAO", created=100, source="breakout-100"):
    return paper.Proposal(symbol, created, created + 60, D(99), D(102), D(95), D(105), source)


def quote(timestamp=102, bid="100", ask="100.1", symbol="TAO"):
    return paper.Quote(symbol, timestamp, D(bid), D(ask))


@pytest.fixture
def ledger(tmp_path):
    book = paper.PaperBook(tmp_path / "paper.db")
    book.initialize()
    return book


def test_freshness_expiry_and_entry_range():
    p = proposal()
    limits = paper.Limits()
    assert paper.entry_fill(p, 103, quote(), 103, limits).reason.startswith("quote")
    assert paper.entry_fill(p, 101, quote(), 160, limits).status == "expired"
    assert paper.entry_fill(p, 101, quote(bid="104", ask="104.1"), 102, limits).status == "skipped"
    assert (
        paper.entry_fill(p, 101, quote(102, "90", "100.1"), 102, limits).reason == "spread too wide"
    )


def test_only_one_fill_and_net_pnl(ledger):
    ident, _ = ledger.propose(proposal())
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: ledger.decide(ident, True, 101, 102, quote()), range(2)))
    assert sum(r.fill_price is not None for r in results) == 1
    assert ledger.open_symbols(102) == ["TAO"]
    assert not ledger.mark(quote(103, "110", "111", "PENDLE"), 103)
    [closed] = ledger.mark(quote(103, "107", "107.1"), 103)
    assert closed[1] == "target"
    assert D(0) < closed[3] < D(2)
    assert ledger.summary()["counts"] == {"closed": 1}


def test_duplicate_expiry_and_pass(ledger):
    ident, notify = ledger.propose(proposal())
    assert notify and ledger.propose(proposal()) == (ident, False)
    assert ledger.decide(ident, False, 101, 101).status == "passed"
    assert ledger.propose(proposal()) == (ident, False)
    next_id, _ = ledger.propose(proposal(created=200, source="another-bar"))
    assert ledger.decide(next_id, True, 201, 260).status == "expired"


def test_budget_and_loss_controls(tmp_path):
    book = paper.PaperBook(tmp_path / "loss.db", replace(paper.Limits(), budget=D(25)))
    book.initialize()
    first, _ = book.propose(proposal())
    second, _ = book.propose(proposal("PENDLE"))
    assert book.decide(first, True, 101, 102, quote()).status == "filled"
    assert (
        book.decide(second, True, 101, 102, quote(symbol="PENDLE")).reason
        == "paper exposure limit reached"
    )
    assert book.mark(quote(105, "49", "50"), 105)[0][3] < -10
    another, _ = book.propose(proposal(created=120, source="new"))
    assert book.decide(another, True, 121, 122, quote(122)).reason == "paper loss limit reached"


def test_replay_does_not_fill_from_quote_before_approval(ledger):
    events = [
        {
            "type": "propose",
            "id": "a",
            "ts": 100,
            "expires": 159,
            "symbol": "TAO",
            "entry_low": "99",
            "entry_high": "102",
            "stop": "95",
            "target": "105",
            "source": "example",
        },
        {"type": "quote", "ts": 101, "symbol": "TAO", "bid": "100", "ask": "100.1"},
        {"type": "approve", "id": "a", "ts": 102},
        {"type": "quote", "ts": 103, "symbol": "TAO", "bid": "103", "ask": "103.1"},
    ]
    assert paper.replay(events, ledger)["counts"] == {"skipped": 1}


def test_baseline_never_reads_open_bar_and_rejects_gaps():
    interval = 4 * 3600 * 1000
    bars = [[0, 0, "100", 0, "99", 0, interval * (i + 1) - 1] for i in range(22)]
    bars[-1][4] = "110"
    now = 21 * 4 * 3600 + 2
    assert bot.momentum_proposal("TAO", bars, now) is None
    bars[-2][4] = "101"
    assert bot.momentum_proposal("TAO", bars, now) is not None
    del bars[10]
    assert bot.momentum_proposal("TAO", bars, now) is None


@pytest.mark.asyncio
async def test_telegram_approval_owner_gate_and_fresh_fill(ledger, monkeypatch):
    ident, _ = ledger.propose(proposal())
    query = SimpleNamespace(
        data=f"paper:yes:{ident}", answer=AsyncMock(), edit_message_text=AsyncMock()
    )
    ctx = SimpleNamespace(bot_data={"paper_book": ledger, "paper_owner_id": 12})
    update = SimpleNamespace(
        callback_query=query,
        effective_chat=SimpleNamespace(type="private", id=12),
        effective_user=SimpleNamespace(id=13),
    )
    fetch = AsyncMock(return_value=quote())
    monkeypatch.setattr(bot, "_quote", fetch)
    client = AsyncMock()
    monkeypatch.setattr(bot.httpx, "AsyncClient", lambda **_: client)
    await bot.paper_callback(update, ctx)
    fetch.assert_not_awaited()
    assert ledger.summary()["counts"] == {"pending": 1}
    update.effective_user.id = 12
    times = iter([101, 102])
    monkeypatch.setattr(bot, "_now", lambda: next(times))
    await bot.paper_callback(update, ctx)
    fetch.assert_awaited_once()
    assert "No real order" in query.edit_message_text.await_args.args[0]
    assert ledger.summary()["counts"] == {"filled": 1}
