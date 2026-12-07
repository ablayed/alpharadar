"""Fail-closed source contract for Bitget v2 public, unmerged spot market data."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from http.client import HTTPSConnection, HTTPException
import json
import re
from urllib.parse import parse_qsl, urlencode, urlsplit

HOST = "api.bitget.com"
CANDLES = "/api/v2/spot/market/candles"
ORDERBOOK = "/api/v2/spot/market/orderbook"
SYMBOLS = frozenset({"BTCUSDT", "ETHUSDT", "TAOUSDT", "PENDLEUSDT", "AAVEUSDT"})
MINUTE = timedelta(minutes=1)
MAX_AGE = timedelta(seconds=10)
MAX_REQUEST_LEAD = timedelta(milliseconds=250)
MAX_ROWS = 128
MAX_BYTES = 65536
TIMEOUT = 5.0
EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
DECIMAL = re.compile(r"[0-9]{1,12}(?:\.[0-9]{1,24})?\Z")
ZERO = Decimal("0")

Transport = Callable[[str, float, int], bytes]
Clock = Callable[[], datetime]


class MarketError(ValueError):
    """Safe market quality reason; never contains a raw provider response."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _symbol(symbol: str) -> None:
    if not isinstance(symbol, str) or symbol not in SYMBOLS:
        raise MarketError("market-unsupported-symbol")


def _utc(value: datetime) -> datetime:
    if not isinstance(value, datetime) or value.utcoffset() != timedelta(0):
        raise MarketError("market-invalid-clock")
    return value


def _order(event: datetime, received: datetime, available: datetime) -> None:
    if not _utc(event) <= _utc(received) <= _utc(available):
        raise MarketError("market-invalid-clock")


def _amount(value: object, *, positive: bool) -> Decimal:
    if not isinstance(value, (str, int, Decimal)) or isinstance(value, bool):
        raise MarketError("market-invalid-number")
    if isinstance(value, Decimal):
        amount = value
    else:
        plain = str(value)
        if not DECIMAL.fullmatch(plain):
            raise MarketError("market-invalid-number")
        amount = Decimal(plain)
    _decimal_field(amount, positive=positive)
    return amount


def _decimal_field(value: Decimal, *, positive: bool) -> None:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise MarketError("market-invalid-number")
    exponent = value.as_tuple().exponent
    if (
        not isinstance(exponent, int)
        or not -24 <= exponent <= 11
        or not ZERO <= value < Decimal("1e12")
        or (positive and value == ZERO)
    ):
        raise MarketError("market-invalid-number")


def _timestamp(value: object) -> datetime:
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise MarketError("market-invalid-clock")
    value = str(value)
    if not re.fullmatch(r"[1-9][0-9]{12}", value):
        raise MarketError("market-invalid-clock")
    return EPOCH + timedelta(milliseconds=int(value))


@dataclass(frozen=True, slots=True)
class Candle:
    symbol: str
    event_at: datetime
    received_at: datetime
    available_at: datetime
    close: Decimal
    open: Decimal | None = None
    high: Decimal | None = None
    low: Decimal | None = None
    base_volume: Decimal | None = None

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        _order(self.event_at, self.received_at, self.available_at)
        if self.event_at.second or self.event_at.microsecond:
            raise MarketError("market-misaligned-candle")
        _decimal_field(self.close, positive=True)
        if self.open is self.high is self.low is self.base_volume is None:
            return
        if self.open is None or self.high is None or self.low is None or self.base_volume is None:
            raise MarketError("market-schema")
        for price in (self.open, self.high, self.low):
            _decimal_field(price, positive=True)
        _decimal_field(self.base_volume, positive=False)
        if self.low > min(self.open, self.close) or self.high < max(self.open, self.close):
            raise MarketError("market-invalid-ohlc")


@dataclass(frozen=True, slots=True)
class Book:
    symbol: str
    event_at: datetime
    received_at: datetime
    available_at: datetime
    bid: Decimal
    ask: Decimal
    bid_size: Decimal
    ask_size: Decimal

    def __post_init__(self) -> None:
        _symbol(self.symbol)
        _order(self.event_at, self.received_at, self.available_at)
        for value in (self.bid, self.ask, self.bid_size, self.ask_size):
            _decimal_field(value, positive=True)
        if self.bid > self.ask:
            raise MarketError("market-crossed-book")


def visible_history(candles: Iterable[Candle], as_of: datetime) -> tuple[Candle, ...]:
    _utc(as_of)
    return tuple(sorted((c for c in candles if c.event_at <= as_of and c.available_at <= as_of),
                        key=lambda c: c.event_at))


def check_history(
    candles: Iterable[Candle],
    as_of: datetime,
    *,
    required: int = 4,
    max_age: timedelta = timedelta(seconds=90),
) -> str | None:
    if type(required) is not int or required < 1 or max_age < timedelta(0):
        raise ValueError("invalid history quality thresholds")
    visible = visible_history(candles, as_of)
    if not visible:
        return "market-missing-candles"
    if len({c.symbol for c in visible}) != 1:
        return "market-mixed-symbols"
    if len({c.event_at for c in visible}) != len(visible):
        return "market-duplicate-candle"
    recent = visible[-required:]
    if as_of - recent[-1].event_at > max_age:
        return "market-stale-candles"
    if len(recent) < required:
        return "market-insufficient-candles"
    if any(b.event_at - a.event_at != MINUTE for a, b in zip(recent, recent[1:])):
        return "market-candle-gap"
    return None


def check_book(
    book: Book | None, as_of: datetime, *, max_age: timedelta = timedelta(seconds=5)
) -> str | None:
    _utc(as_of)
    if max_age < timedelta(0):
        raise ValueError("invalid book quality threshold")
    if book is None:
        return "market-missing-book"
    if not book.event_at <= book.received_at <= book.available_at <= as_of:
        return "market-future-book"
    if as_of - book.event_at > max_age:
        return "market-stale-book"
    if not ZERO < book.bid <= book.ask or min(book.bid_size, book.ask_size) <= ZERO:
        return "market-invalid-book"
    return None


def _http_get(url: str, timeout: float, max_bytes: int) -> bytes:
    parsed = urlsplit(url)
    if (
        parsed.scheme != "https"
        or parsed.netloc != HOST
        or parsed.fragment
        or parsed.path not in (CANDLES, ORDERBOOK)
    ):
        raise MarketError("market-disallowed-endpoint")
    try:
        args = dict(parse_qsl(parsed.query, strict_parsing=True, max_num_fields=3))
    except ValueError:
        raise MarketError("market-disallowed-endpoint") from None
    pairs = parse_qsl(parsed.query, max_num_fields=3)
    expected_mode = {"granularity": "1min"} if parsed.path == CANDLES else {"type": "step0"}
    limit = args.get("limit", "")
    if (
        len(pairs) != 3
        or len(args) != 3
        or args.get("symbol") not in SYMBOLS
        or any(args.get(key) != value for key, value in expected_mode.items())
        or not re.fullmatch(r"[1-9][0-9]{0,2}", limit)
        or int(limit) > (MAX_ROWS if parsed.path == CANDLES else 1)
    ):
        raise MarketError("market-disallowed-endpoint")
    # http.client issues only this GET; no cookie jar, ambient proxy, or redirect handling.
    connection = HTTPSConnection(HOST, timeout=timeout)
    try:
        connection.request("GET", parsed.path + "?" + urlencode(args), headers={
            "Accept": "application/json",
            "Accept-Encoding": "identity",
        })
        with connection.getresponse() as response:
            if response.status != 200:
                raise MarketError("market-http-status")
            if response.headers.get_content_type() != "application/json":
                raise MarketError("market-content-type")
            if response.headers.get("Content-Encoding", "identity").lower() != "identity":
                raise MarketError("market-content-encoding")
            size = response.headers.get("Content-Length")
            if size is not None and (not re.fullmatch(r"[0-9]{1,8}", size)
                                     or int(size) > max_bytes):
                raise MarketError("market-response-size")
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes or (size is not None and len(body) != int(size)):
                raise MarketError("market-response-size")
            return body
    except (HTTPException, OSError):
        raise MarketError("market-transport") from None
    finally:
        connection.close()


def _object(values: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values:
        if key in result:
            raise MarketError("market-schema")
        result[key] = value
    return result


def _invalid_constant(_value: str) -> Decimal:
    raise MarketError("market-invalid-number")


class BitgetSpot:
    def __init__(self, transport: Transport = _http_get,
                 clock: Clock = lambda: datetime.now(UTC)) -> None:
        self._transport = transport
        self._clock = clock

    def _request(self, path: str, query: dict[str, str]) -> tuple[object, datetime, datetime]:
        start = _utc(self._clock())
        try:
            body = self._transport("https://" + HOST + path + "?" + urlencode(query),
                                   TIMEOUT, MAX_BYTES)
        except OSError:
            raise MarketError("market-transport") from None
        received = _utc(self._clock())
        if received < start or received - start > MAX_AGE:
            raise MarketError("market-invalid-clock")
        if not isinstance(body, bytes) or not 1 <= len(body) <= MAX_BYTES:
            raise MarketError("market-response-size")
        try:
            packet = json.loads(body.decode("utf-8"), parse_float=Decimal,
                                parse_constant=_invalid_constant, object_pairs_hook=_object)
        except MarketError:
            raise
        except (ValueError, RecursionError, OverflowError):
            raise MarketError("market-schema") from None
        if not isinstance(packet, dict) or type(packet.get("code")) is not str:
            raise MarketError("market-schema")
        if packet["code"] != "00000":
            raise MarketError("market-provider-error")
        if type(packet.get("requestTime")) is not int or "data" not in packet:
            raise MarketError("market-schema")
        server = _timestamp(packet["requestTime"])
        # Request metadata can lead the local clock slightly; market events cannot.
        if not -MAX_REQUEST_LEAD <= received - server <= MAX_AGE:
            raise MarketError("market-invalid-clock")
        return packet["data"], server, received

    def candles(self, symbol: str, limit: int = 16) -> tuple[Candle, ...]:
        _symbol(symbol)
        if type(limit) is not int or not 1 <= limit <= MAX_ROWS:
            raise MarketError("market-row-limit")
        data, server, received = self._request(
            CANDLES, {"symbol": symbol, "granularity": "1min", "limit": str(limit)}
        )
        if not isinstance(data, list) or len(data) > limit:
            raise MarketError("market-schema")
        cutoff = min(server, received)
        rows: dict[datetime, tuple[Decimal, ...]] = {}
        for row in data:
            if not isinstance(row, list) or len(row) != 8:
                raise MarketError("market-schema")
            start = _timestamp(row[0])
            if start > server:
                raise MarketError("market-invalid-clock")
            if start.second or start.microsecond:
                raise MarketError("market-misaligned-candle")
            end = start + MINUTE
            if end > cutoff:
                continue  # Never tag an incomplete vendor bar as known.
            values = tuple(_amount(value, positive=i < 4) for i, value in enumerate(row[1:]))
            if end in rows and rows[end] != values:
                raise MarketError("market-conflicting-candle")
            rows[end] = values
        available = _utc(self._clock())
        if available < received:
            raise MarketError("market-invalid-clock")
        return tuple(Candle(symbol, end, received, available, vals[3], vals[0],
                            vals[1], vals[2], vals[4]) for end, vals in sorted(rows.items()))

    def top(self, symbol: str) -> Book:
        _symbol(symbol)
        data, server, received = self._request(
            ORDERBOOK, {"symbol": symbol, "type": "step0", "limit": "1"}
        )
        if not isinstance(data, dict):
            raise MarketError("market-schema")
        event = _timestamp(data.get("ts"))
        if event > min(server + timedelta(seconds=1), received):
            raise MarketError("market-invalid-clock")

        def level(side: str) -> tuple[Decimal, Decimal]:
            levels = data.get(side)
            if levels == []:
                raise MarketError("market-missing-book")
            if (not isinstance(levels, list) or len(levels) != 1
                    or not isinstance(levels[0], list) or len(levels[0]) != 2):
                raise MarketError("market-schema")
            return _amount(levels[0][0], positive=True), _amount(levels[0][1], positive=True)

        bid, bid_size = level("bids")
        ask, ask_size = level("asks")
        return Book(symbol, event, received, _utc(self._clock()), bid, ask, bid_size, ask_size)
