"""Causal, descriptive TA on a contiguous as-of OHLCV prefix; no trade rules."""

from math import fsum, sqrt
from statistics import median


def _mean(values):
    return fsum(values) / len(values)


def _smooth(values, n, weight):
    # SMA initialization, no pre-warm-up values.
    if len(values) < n:
        return []
    state = _mean(values[:n])
    series = [state]
    for value in values[n:]:
        state += weight * (value - state)
        series.append(state)
    return series


def _last(values):
    return values[-1] if values else None


def _ratio_osc(positive, negative):
    if positive == negative == 0:
        return 50.0
    return 100.0 * positive / (positive + negative)


def calculate(bars):
    """Return newest values as floats, or None if not defined.

    Input is validated by the caller: contiguous, ascending, fully available
    bars with positive prices and nonnegative volume. Recursive seeds are
    from the beginning of the supplied history; truncation may change values.
    Periods are bars. RSI/ADX/ATR/Supertrend use Wilder smoothing (1/n),
    EMA uses 2/(n+1); flat RSI/MFI=50, flat stochastic RSI unavailable.
    Stochastic RSI scale is 0–100. Bollinger uses population variance, ±2σ.
    Width is scaled by center, compression compares to the *prior* 20 widths.
    Ichimoku spans are current calculations, not shifted chart coordinates.
    VWAP uses rolling typical-price times base volume, not exact trades.
    OBV starts at zero and is relative to the supplied prefix.
    """
    high = [float(b.high) for b in bars]
    low = [float(b.low) for b in bars]
    close = [float(b.close) for b in bars]
    volume = [float(b.volume) for b in bars]
    count = len(close)
    names = """
      sma_20 ema_20 rsi_14 stoch_rsi_14 stoch_rsi_k_3 stoch_rsi_d_3
      roc_10_pct macd_12_26 macd_signal_9 macd_histogram
      bb_middle_20 bb_upper_20 bb_lower_20 bb_width_20 bb_width_ratio_20
      atr_14 adx_14 plus_di_14 minus_di_14
      ichimoku_tenkan_9 ichimoku_kijun_26 ichimoku_span_a_unshifted
      ichimoku_span_b_unshifted_52 supertrend_10_3 vwap_typical_20 obv
      mfi_14 volume_ratio_20
    """.split()
    out = dict.fromkeys(names)
    if not count:
        return out

    if count >= 11:
        out["roc_10_pct"] = 100 * (close[-1] / close[-11] - 1)
    out["ema_20"] = _last(_smooth(close, 20, 2 / 21))
    fast = _smooth(close, 12, 2 / 13)
    slow = _smooth(close, 26, 2 / 27)
    macd = [a - b for a, b in zip(fast[14:], slow)]
    signal = _smooth(macd, 9, 2 / 10)
    out["macd_12_26"] = _last(macd)
    if signal:
        out["macd_signal_9"] = signal[-1]
        out["macd_histogram"] = macd[-1] - signal[-1]

    delta = [b - a for a, b in zip(close, close[1:])]
    gain = _smooth([max(d, 0) for d in delta], 14, 1 / 14)
    loss = _smooth([max(-d, 0) for d in delta], 14, 1 / 14)
    rsi = [_ratio_osc(g, loss_i) for g, loss_i in zip(gain, loss)]
    out["rsi_14"] = _last(rsi)
    stoch = []
    for i in range(14, len(rsi) + 1):
        window = rsi[i - 14:i]
        lo, hi = min(window), max(window)
        stoch.append(100 * (window[-1] - lo) / (hi - lo) if hi > lo else None)
    out["stoch_rsi_14"] = _last(stoch)
    k = []
    for i in range(3, len(stoch) + 1):
        window = stoch[i - 3:i]
        k.append(_mean(window) if None not in window else None)
    out["stoch_rsi_k_3"] = _last(k)
    if len(k) >= 3 and None not in k[-3:]:
        out["stoch_rsi_d_3"] = _mean(k[-3:])

    true_range = [
        max(high[i] - low[i], abs(high[i] - close[i - 1]), abs(low[i] - close[i - 1]))
        for i in range(1, count)
    ]
    atr = _smooth(true_range, 14, 1 / 14)
    out["atr_14"] = _last(atr)
    plus, minus = [], []
    for i in range(1, count):
        up, down = high[i] - high[i - 1], low[i - 1] - low[i]
        plus.append(up if up > max(0, down) else 0)
        minus.append(down if down > max(0, up) else 0)
    dm_pos = _smooth(plus, 14, 1 / 14)
    dm_neg = _smooth(minus, 14, 1 / 14)
    dx = []
    for p, m, r in zip(dm_pos, dm_neg, atr):
        pos, neg = (100 * p / r, 100 * m / r) if r else (0.0, 0.0)
        out["plus_di_14"], out["minus_di_14"] = pos, neg
        dx.append(100 * abs(pos - neg) / (pos + neg) if pos + neg else 0.0)
    out["adx_14"] = _last(_smooth(dx, 14, 1 / 14))

    # Start with the upper band (down state); change direction only after a
    # close crosses the current ratcheted band. ATR10 starts at bar 11.
    upper = lower = None
    down = True
    for i, value in enumerate(_smooth(true_range, 10, 1 / 10), start=10):
        mid = (high[i] + low[i]) / 2
        u, next_lower = mid + 3 * value, mid - 3 * value
        if upper is not None:
            u = u if u < upper or close[i - 1] > upper else upper
            next_lower = next_lower if next_lower > lower or close[i - 1] < lower else lower
            if down and close[i] > u:
                down = False
            elif not down and close[i] < next_lower:
                down = True
        upper, lower = u, next_lower
    if upper is not None:
        out["supertrend_10_3"] = upper if down else lower

    for period, key in [(9, "ichimoku_tenkan_9"), (26, "ichimoku_kijun_26"),
                        (52, "ichimoku_span_b_unshifted_52")]:
        if count >= period:
            out[key] = (max(high[-period:]) + min(low[-period:])) / 2
    if count >= 26:
        out["ichimoku_span_a_unshifted"] = _mean(
            [out["ichimoku_tenkan_9"], out["ichimoku_kijun_26"]]
        )

    def band(window):
        center = _mean(window)
        sigma = sqrt(_mean([(x - center) ** 2 for x in window]))
        return center, sigma

    typical = [(h + lo + c) / 3 for h, lo, c in zip(high, low, close)]
    if count >= 20:
        center, sigma = band(close[-20:])
        out["sma_20"] = out["bb_middle_20"] = center
        out["bb_upper_20"], out["bb_lower_20"] = center + 2 * sigma, center - 2 * sigma
        out["bb_width_20"] = 4 * sigma / center
        mass = fsum(volume[-20:])
        if mass:
            out["vwap_typical_20"] = fsum(
                v * t for v, t in zip(volume[-20:], typical[-20:])
            ) / mass
    if count >= 21:
        volume_prior = _mean(volume[-21:-1])
        if volume_prior:
            out["volume_ratio_20"] = volume[-1] / volume_prior
    if count >= 40:
        prior_widths = []
        for end in range(count - 20, count):
            prev_center, prev_sigma = band(close[end - 20:end])
            prior_widths.append(4 * prev_sigma / prev_center)
        baseline = median(prior_widths)
        if baseline:
            out["bb_width_ratio_20"] = out["bb_width_20"] / baseline

    out["obv"] = fsum((1 if d > 0 else -1 if d < 0 else 0) * v
                      for d, v in zip(delta, volume[1:]))
    if count >= 15 and any(volume[-14:]):
        pos, neg = [], []
        for i in range(count - 14, count):
            flow = typical[i] * volume[i]
            if typical[i] > typical[i - 1]:
                pos.append(flow)
            elif typical[i] < typical[i - 1]:
                neg.append(flow)
        out["mfi_14"] = _ratio_osc(fsum(pos), fsum(neg))
    return out
