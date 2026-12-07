"""Offline boundary regressions for the P6.2 public spot adapter."""

import ast
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from email.message import Message
import json
from pathlib import Path
import unittest
from unittest.mock import MagicMock, patch

from src.research.p62 import market

D = Decimal
BASE = datetime(2026, 12, 6, 22, 0, tzinfo=UTC)
RX = BASE + timedelta(seconds=1)
AVAIL = RX + timedelta(microseconds=7)


def stamp(time):
    return str(int(time.timestamp() * 1000))


def bar(time, close="10"):
    return [stamp(time), "10", "13", "8", close, "1", "10", "10"]


def encode(data, server=BASE, code="00000"):
    return json.dumps({"requestTime": int(stamp(server)), "code": code, "data": data}).encode()


def fixture(body, *, start=BASE, receive=RX, available=AVAIL):
    clock = iter((start, receive, available))
    calls = []

    def get(url, timeout, max_bytes):
        calls.append((url, timeout, max_bytes))
        return body

    return market.BitgetSpot(get, lambda: next(clock)), calls


def book_data(time=BASE):
    return {"bids": [["100", "0.00000001"]], "asks": [["101", "2"]], "ts": stamp(time)}


class CandlesTest(unittest.TestCase):
    def test_closed_only_exact_boundary_and_observation_clock(self):
        payload = [bar(BASE - market.MINUTE), bar(BASE), bar(BASE - 2 * market.MINUTE)]
        adapter, calls = fixture(encode(payload))
        rows = adapter.candles("BTCUSDT")
        self.assertEqual([r.event_at for r in rows], [BASE - market.MINUTE, BASE])
        self.assertTrue(all(r.received_at == RX and r.available_at == AVAIL for r in rows))
        self.assertEqual(rows[-1].close, D("10"))
        self.assertEqual(rows[-1].base_volume, D("1"))
        self.assertEqual(calls, [(
            "https://api.bitget.com/api/v2/spot/market/candles"
            "?symbol=BTCUSDT&granularity=1min&limit=16", 5.0, 65536,
        )])

    def test_exact_provider_duplicate_coalesces_conflict_fails(self):
        start = BASE - market.MINUTE
        adapter, _ = fixture(encode([bar(start), bar(start)]))
        self.assertEqual(len(adapter.candles("ETHUSDT")), 1)
        adapter, _ = fixture(encode([bar(start), bar(start, "11")]))
        with self.assertRaisesRegex(market.MarketError, "market-conflicting-candle"):
            adapter.candles("ETHUSDT")

    def test_request_metadata_skew_does_not_shift_observation_clock(self):
        server = RX + timedelta(milliseconds=40)
        rows = fixture(encode([bar(BASE - market.MINUTE)], server))[0].candles("BTCUSDT")
        self.assertEqual(
            [(r.event_at, r.received_at, r.available_at) for r in rows],
            [(BASE, RX, AVAIL)],
        )
        event = RX - timedelta(milliseconds=34)
        book = fixture(encode(book_data(event), server))[0].top("BTCUSDT")
        self.assertEqual((book.event_at, book.received_at, book.available_at), (event, RX, AVAIL))

    def test_clock_skew_boundary_never_admits_candle_before_local_close(self):
        receive = BASE - timedelta(milliseconds=250)
        adapter, _ = fixture(
            encode([bar(BASE - 2 * market.MINUTE), bar(BASE - market.MINUTE)], BASE),
            start=receive - timedelta(seconds=1),
            receive=receive,
            available=BASE + timedelta(milliseconds=1),
        )
        self.assertEqual([r.event_at for r in adapter.candles("BTCUSDT")], [BASE - market.MINUTE])
        for fn, payload in (("candles", []), ("top", book_data())):
            adapter, _ = fixture(encode(payload, RX + timedelta(milliseconds=251)))
            with self.subTest(fn=fn), self.assertRaisesRegex(
                market.MarketError, "market-invalid-clock"
            ):
                getattr(adapter, fn)("BTCUSDT")

    def test_request_skew_never_admits_future_book(self):
        adapter, _ = fixture(encode(
            book_data(RX + timedelta(milliseconds=1)), RX + timedelta(milliseconds=40)
        ))
        with self.assertRaisesRegex(market.MarketError, "market-invalid-clock"):
            adapter.top("BTCUSDT")

    def test_vendor_clock_and_alignment(self):
        for row, reason in [
            (bar(BASE + market.MINUTE), "market-invalid-clock"),
            (bar(BASE - timedelta(seconds=61)), "market-misaligned-candle"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(market.MarketError, reason):
                fixture(encode([row]))[0].candles("BTCUSDT")
        for dt in (BASE - timedelta(seconds=15), RX + timedelta(seconds=1)):
            with self.subTest(server=dt), self.assertRaisesRegex(
                market.MarketError, "market-invalid-clock"
            ):
                fixture(encode([], dt))[0].candles("BTCUSDT")

    def test_delayed_response_rejected_even_with_fresh_provider_clock(self):
        received = BASE + market.MAX_AGE + timedelta(milliseconds=1)
        for method, payload in (("candles", []), ("top", book_data(received))):
            adapter, _ = fixture(
                encode(payload, received), receive=received, available=received,
            )
            with self.subTest(method=method), self.assertRaisesRegex(
                market.MarketError, "^market-invalid-clock$"
            ):
                getattr(adapter, method)("BTCUSDT")

    def test_strict_schema_and_invalid_amounts(self):
        start = BASE - market.MINUTE
        fixtures = (
            (encode([bar(start)[:-1]]), "market-schema"),
            (encode([bar(start, "999")]), "market-invalid-ohlc"),
            (encode([bar(start, "Infinity")]), "market-invalid-number"),
            (encode([bar(start, -10)]), "market-invalid-number"),
            (encode([bar(start, True)]), "market-invalid-number"),
            (encode([bar(start, "1000000000000")]), "market-invalid-number"),
            (encode([bar(start)], code="UNKNOWN"), "market-provider-error"),
            (b'{"code":"00000","code":"00000","requestTime":1796594400000,"data":[]}',
             "market-schema"),
            (b'{"code":"00000","requestTime":1796594400000,"data":[NaN]}',
             "market-invalid-number"),
            (b"\xff", "market-schema"),
            (b"x" * (market.MAX_BYTES + 1), "market-response-size"),
        )
        for payload, reason in fixtures:
            with self.subTest(reason=reason), self.assertRaisesRegex(market.MarketError, reason):
                fixture(payload)[0].candles("BTCUSDT")

    def test_invalid_symbol_limit_and_unsupported_endpoint_do_not_call_transport(self):
        adapter, calls = fixture(encode([]))
        for symbol in ("BTCUSDT&category=futures", "NOTLISTED", "BTC/USDT"):
            with self.subTest(symbol=symbol), self.assertRaisesRegex(
                market.MarketError, "market-unsupported-symbol"
            ):
                adapter.candles(symbol)
        for limit in (True, 0, 129):
            with self.subTest(limit=limit), self.assertRaisesRegex(
                market.MarketError, "market-row-limit"
            ):
                adapter.candles("BTCUSDT", limit)
        self.assertEqual(calls, [])
        for u in (
            "https://elsewhere.invalid/api/v2/spot/market/orderbook?symbol=BTCUSDT&type=step0&limit=1",
            "https://api.bitget.com/api/v2/spot/trade/place-order?symbol=BTCUSDT&type=step0&limit=1",
            "https://u@api.bitget.com/api/v2/spot/market/orderbook?symbol=BTCUSDT&type=step0&limit=1",
            "https://api.bitget.com/api/v2/spot/market/orderbook?symbol=BTCUSDT&type=step1&limit=1",
            "https://api.bitget.com/api/v2/spot/market/orderbook?symbol=BTCUSDT&type=step0&type=step0",
        ):
            with self.subTest(u=u), patch.object(market, "HTTPSConnection") as conn:
                with self.assertRaisesRegex(market.MarketError, "market-disallowed-endpoint"):
                    market._http_get(u, market.TIMEOUT, market.MAX_BYTES)
                conn.assert_not_called()


class QualityTest(unittest.TestCase):
    def test_history_availability_and_gap_stale_window(self):
        def c(i, late=0, symbol="BTCUSDT"):
            t = BASE + i * market.MINUTE
            return market.Candle(symbol, t, t, t + timedelta(seconds=late), D("10"))

        prefix = [c(-2), c(-1), c(0)]
        self.assertEqual(market.visible_history(reversed(prefix), BASE), tuple(prefix))
        self.assertIsNone(market.check_history(prefix, BASE, required=3))
        self.assertEqual(
            market.check_history([c(-3), c(-1), c(0), c(1)], BASE, required=3),
            "market-candle-gap",
        )
        self.assertEqual(
            market.check_history([c(0, late=6)], BASE, required=1), "market-missing-candles",
        )
        self.assertEqual(
            market.check_history([c(-2)], BASE, required=1), "market-stale-candles"
        )
        self.assertEqual(
            market.check_history([c(-1), c(0), c(0)], BASE, required=2),
            "market-duplicate-candle",
        )
        self.assertEqual(
            market.check_history([c(-1, symbol="ETHUSDT"), c(0)], BASE, required=2),
            "market-mixed-symbols",
        )

    def test_book_quality_uses_event_time_not_only_reception(self):
        adapter, calls = fixture(encode(book_data(BASE + timedelta(milliseconds=5))))
        data = adapter.top("BTCUSDT")
        self.assertEqual(data.bid_size, D("0.00000001"))
        self.assertEqual(data.ask, D("101"))
        self.assertIn("orderbook?symbol=BTCUSDT&type=step0&limit=1", calls[0][0])
        self.assertEqual(market.check_book(data, RX), "market-future-book")
        self.assertIsNone(market.check_book(data, AVAIL))
        self.assertEqual(
            market.check_book(data, BASE + timedelta(seconds=6)), "market-stale-book"
        )
        self.assertEqual(market.check_book(None, BASE), "market-missing-book")

    def test_empty_crossed_and_future_books(self):
        for update, reason in [
            ({"asks": []}, "market-missing-book"),
            ({"bids": [["102", "1"]]}, "market-crossed-book"),
            ({"bids": [["100", "0"]]}, "market-invalid-number"),
            ({"ts": stamp(BASE + timedelta(seconds=2))}, "market-invalid-clock"),
            ({"bids": [["100", "1"], ["99", "2"]]}, "market-schema"),
        ]:
            with self.subTest(reason=reason), self.assertRaisesRegex(market.MarketError, reason):
                fixture(encode(book_data() | update))[0].top("AAVEUSDT")

    def test_local_clock_backtrack_after_receipt_is_rejected(self):
        adapter, _ = fixture(encode(book_data()), receive=RX, available=BASE)
        with self.assertRaisesRegex(market.MarketError, "market-invalid-clock"):
            adapter.top("AAVEUSDT")


class TransportTest(unittest.TestCase):
    URL = "https://api.bitget.com/api/v2/spot/market/orderbook?symbol=BTCUSDT&type=step0&limit=1"

    def _response(self, status=200, **headers):
        response = MagicMock()
        response.__enter__.return_value = response
        response.status = status
        response.headers = Message()
        for key, value in headers.items():
            response.headers[key.replace("_", "-")] = value
        response.read.return_value = b"{}"
        return response

    def test_only_one_get_with_no_auth_cookie_or_proxy_and_bounded_body(self):
        response = self._response(Content_Type="application/json", Content_Length="2")
        with patch.object(market, "HTTPSConnection") as conn:
            c = conn.return_value
            c.getresponse.return_value = response
            self.assertEqual(market._http_get(self.URL, 5, 16), b"{}")
            conn.assert_called_once_with("api.bitget.com", timeout=5)
            c.request.assert_called_once_with(
                "GET", self.URL.split("api.bitget.com", 1)[1],
                headers={"Accept": "application/json", "Accept-Encoding": "identity"},
            )
            response.read.assert_called_once_with(17)
            c.close.assert_called_once()

    def test_redirect_mime_encoding_and_size_fail_closed(self):
        for fixture_data, reason in [
            ({"status": 302, "Location": "https://elsewhere.invalid/"}, "market-http-status"),
            ({"Content_Type": "text/html"}, "market-content-type"),
            ({"Content_Type": "application/json", "Content_Encoding": "gzip"},
             "market-content-encoding"),
            ({"Content_Type": "application/json", "Content_Length": "17"},
             "market-response-size"),
        ]:
            response = self._response(**fixture_data)
            with self.subTest(reason=reason), patch.object(market, "HTTPSConnection") as conn:
                c = conn.return_value
                c.getresponse.return_value = response
                with self.assertRaisesRegex(market.MarketError, reason):
                    market._http_get(self.URL, 5, 16)
                self.assertEqual(c.request.call_count, 1)
                response.read.assert_not_called()
                c.close.assert_called_once()

    def test_stream_limit_without_length_and_socket_failure(self):
        response = self._response(Content_Type="application/json")
        response.read.return_value = b"x" * 17
        with patch.object(market, "HTTPSConnection") as conn:
            c = conn.return_value
            c.getresponse.return_value = response
            with self.assertRaisesRegex(market.MarketError, "market-response-size"):
                market._http_get(self.URL, 5, 16)
            response.read.assert_called_once_with(17)
            c.request.side_effect = TimeoutError("private diagnostic")
            with self.assertRaisesRegex(market.MarketError, "^market-transport$"):
                market._http_get(self.URL, 5, 16)

    def test_imports_do_not_reach_execution_credentials_or_provider_modules(self):
        tree = ast.parse(Path(market.__file__).read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(n.name for n in node.names)
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                imported.add(node.module)
        self.assertEqual(imported, {
            "collections.abc", "dataclasses", "datetime", "decimal", "http.client",
            "json", "re", "urllib.parse",
        })


if __name__ == "__main__":
    unittest.main()
