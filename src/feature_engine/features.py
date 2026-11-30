"""Causal, gap-aware four-hour features for BTC market-regime research.

Public interface
----------------
``build_features(btc, ethbtc=None, bnb=None)`` returns exactly 25 float columns
on BTC's original UTC ``open_time`` index. A row's features become available at
that bar's *end*, four hours after its opening. There is no fitted scaler,
clipping, target, imputation, or future information in this module.

BTC requires canonical columns ``open, high, low, close, volume, quote_volume,
trades, taker_buy_base, taker_buy_quote``. External frames need ``close``;
additional canonical columns are accepted. Input indexes must be sorted,
unique, timezone-aware DatetimeIndexes. They are converted to UTC. Missing
timestamps are preserved as gaps rather than filled. Invalid OHLC rows split
BTC runs; invalid external closes split that instrument's runs.

Recursive conventions are deliberate: EMA uses its first close as the seed,
``adjust=False``, and exposes values after ``span`` observations. Wilder
averages seed with the arithmetic mean of the first 14 consecutive valid
inputs. ATR and RSI first appear after 14 transitions (15 closes); ADX after
27 transitions (28 closes). Every recursive calculation resets at a gap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd


BAR_INTERVAL = pd.Timedelta(hours=4)
BTC_COLUMNS = [
    "open", "high", "low", "close", "volume", "quote_volume", "trades",
    "taker_buy_base", "taker_buy_quote",
]
BTC_FEATURES = [
    "btc_r1", "btc_r6", "btc_r42", "btc_r84", "rv_6", "rv_42", "rv_180",
    "atrp_14", "ema_6_42", "rsi_14", "adx_14", "er_42", "bbwidth_42",
    "dd_180", "volume_z42", "trades_z42", "taker_imbalance", "vwap_dev",
    "body_pct", "wick_balance",
]
ETH_FEATURES = ["ethbtc_r6", "ethbtc_r42"]
BNB_FEATURES = ["bnb_r6", "bnb_r42", "btc_bnb_corr180"]
FEATURE_COLUMNS = BTC_FEATURES + ETH_FEATURES + BNB_FEATURES
PILOT_BTC_FEATURES = [
    "btc_r1", "btc_r42", "rv_6", "rv_42", "ema_6_42", "volume_z42",
    "taker_imbalance", "dd_180",
]


def _checked_index(index: pd.Index) -> pd.DatetimeIndex:
    if not isinstance(index, pd.DatetimeIndex):
        raise TypeError("Input index must be a timezone-aware DatetimeIndex.")
    if index.tz is None:
        raise ValueError("Localize the input index to its verified timezone before use.")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Input timestamps must be nonmissing, unique, and increasing.")
    result = index.tz_convert("UTC").rename("open_time")
    # UTC Binance 4h bars begin at 00, 04, 08, 12, 16 and 20 hours.
    if len(result) and not (result == result.floor("4h")).all():
        raise ValueError("Expected native four-hour UTC bar-opening boundaries.")
    return result


def _prepare(frame: pd.DataFrame, *, btc: bool = False) -> pd.DataFrame:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("Each input must be a pandas DataFrame.")
    required = BTC_COLUMNS if btc else ["close"]
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"Missing canonical input columns: {missing}")
    result = frame.copy()
    result.index = _checked_index(frame.index)
    for column in required:
        result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
    return result


def contiguous_run_ids(
    index: pd.DatetimeIndex, valid: pd.Series | np.ndarray | None = None,
) -> pd.Series:
    """Label uninterrupted four-hour runs without compressing missing rows.

    ``valid=False`` rows receive NA and split the run, as do missing timestamps.
    Returns nullable integer labels aligned with the checked UTC index.
    """
    index = _checked_index(index)
    if valid is None:
        valid_values = np.ones(len(index), dtype=bool)
    else:
        if len(valid) != len(index):
            raise ValueError("valid must have one value for every timestamp.")
        if isinstance(valid, pd.Series):
            if not valid.index.equals(index):
                raise ValueError("A Series valid mask must align exactly with the index.")
            valid_values = valid.fillna(False).to_numpy(dtype=bool)
        else:
            valid_values = pd.Series(valid).fillna(False).to_numpy(dtype=bool)
    is_valid = pd.Series(valid_values, index=index)
    time_break = index.to_series().diff().ne(BAR_INTERVAL)
    start = is_valid & (time_break | ~is_valid.shift(1, fill_value=False))
    runs = start.cumsum().astype("Int64").where(is_valid)
    return runs.rename("run_id")


def _positive_close(frame: pd.DataFrame) -> pd.Series:
    return pd.Series(np.isfinite(frame["close"]) & frame["close"].gt(0), index=frame.index)


def _valid_btc_prices(frame: pd.DataFrame) -> pd.Series:
    prices = frame[["open", "high", "low", "close"]]
    return (
        pd.Series(np.isfinite(prices).all(axis=1), index=frame.index)
        & prices.gt(0).all(axis=1)
        & frame["high"].ge(prices[["open", "low", "close"]].max(axis=1))
        & frame["low"].le(prices[["open", "high", "close"]].min(axis=1))
    )


def _wilder(series: pd.Series, period: int = 14) -> pd.Series:
    """Wilder average with an explicit SMA seed and reset after invalid input."""
    values = series.to_numpy(dtype=float)
    result = np.full(len(values), np.nan, dtype=float)
    count, seed_sum, previous = 0, 0.0, np.nan
    for i, value in enumerate(values):
        if not np.isfinite(value):
            count, seed_sum, previous = 0, 0.0, np.nan
        elif count < period:
            count += 1
            seed_sum += value
            if count == period:
                previous = seed_sum / period
                result[i] = previous
        else:
            previous = (previous * (period - 1) + value) / period
            result[i] = previous
    return pd.Series(result, index=series.index)


def _safe_ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator / denominator.where(denominator.gt(0))
    return result.where(np.isfinite(result))


def _prior_zscore(values: pd.Series, period: int = 42) -> pd.Series:
    logged = np.log1p(values.where(values.ge(0) & np.isfinite(values)))
    preceding = logged.shift(1).rolling(period, min_periods=period)
    return _safe_ratio(logged - preceding.mean(), preceding.std(ddof=1))


def _btc_segment(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate within one contiguous, valid-price run."""
    o, h, l, c = (frame[x] for x in ["open", "high", "low", "close"])
    log_c = np.log(c)
    r1 = log_c.diff()
    out = pd.DataFrame(index=frame.index, columns=BTC_FEATURES, dtype=float)
    for horizon in (1, 6, 42, 84):
        out[f"btc_r{horizon}"] = log_c - log_c.shift(horizon)
    for window in (6, 42, 180):
        out[f"rv_{window}"] = r1.rolling(window, min_periods=window).std(ddof=1)

    previous_close = c.shift(1)
    true_range = pd.concat(
        [h - l, (h - previous_close).abs(), (l - previous_close).abs()], axis=1
    ).max(axis=1)
    true_range = true_range.where(previous_close.notna())
    atr = _wilder(true_range, 14)
    out["atrp_14"] = atr / c
    ema6 = c.ewm(span=6, adjust=False, min_periods=6).mean()
    ema42 = c.ewm(span=42, adjust=False, min_periods=42).mean()
    out["ema_6_42"] = ema6 / ema42 - 1

    change = c.diff()
    avg_gain = _wilder(change.clip(lower=0), 14)
    avg_loss = _wilder((-change).clip(lower=0), 14)
    gain_and_loss = avg_gain + avg_loss
    out["rsi_14"] = _safe_ratio(avg_gain, gain_and_loss)
    out.loc[gain_and_loss.eq(0), "rsi_14"] = 0.5

    up_move, down_move = h.diff(), -l.diff()
    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    plus_dm = plus_dm.where(previous_close.notna())
    minus_dm = minus_dm.where(previous_close.notna())
    plus_di = _safe_ratio(_wilder(plus_dm, 14), atr)
    minus_di = _safe_ratio(_wilder(minus_dm, 14), atr)
    plus_di = plus_di.mask(atr.eq(0), 0.0)
    minus_di = minus_di.mask(atr.eq(0), 0.0)
    di_sum = plus_di + minus_di
    dx = _safe_ratio((plus_di - minus_di).abs(), di_sum).mask(di_sum.eq(0), 0.0)
    out["adx_14"] = _wilder(dx, 14)

    absolute_path = r1.abs().rolling(42, min_periods=42).sum()
    out["er_42"] = _safe_ratio(out["btc_r42"].abs(), absolute_path)
    out.loc[absolute_path.eq(0), "er_42"] = 0.0
    close42 = c.rolling(42, min_periods=42)
    out["bbwidth_42"] = 4 * close42.std(ddof=1) / close42.mean()
    out["dd_180"] = c / c.rolling(180, min_periods=180).max() - 1
    out["volume_z42"] = _prior_zscore(frame["volume"], 42)
    out["trades_z42"] = _prior_zscore(frame["trades"], 42)

    volume = frame["volume"].where(np.isfinite(frame["volume"]) & frame["volume"].ge(0))
    taker = frame["taker_buy_base"]
    taker = taker.where(np.isfinite(taker) & taker.ge(0) & taker.le(volume))
    out["taker_imbalance"] = 2 * _safe_ratio(taker, volume) - 1
    quote_volume = frame["quote_volume"].where(
        np.isfinite(frame["quote_volume"]) & frame["quote_volume"].ge(0)
    )
    bar_vwap = _safe_ratio(quote_volume, volume)
    out["vwap_dev"] = _safe_ratio(c, bar_vwap) - 1
    out["body_pct"] = (c - o) / o
    lower_wick = pd.concat([o, c], axis=1).min(axis=1) - l
    upper_wick = h - pd.concat([o, c], axis=1).max(axis=1)
    candle_range = h - l
    out["wick_balance"] = _safe_ratio(lower_wick - upper_wick, candle_range)
    out.loc[candle_range.eq(0), "wick_balance"] = 0.0
    return out.replace([np.inf, -np.inf], np.nan)


def _external_returns(frame: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=frame.index, columns=["r1", "r6", "r42"], dtype=float)
    runs = contiguous_run_ids(frame.index, _positive_close(frame))
    for _, segment in frame.groupby(runs, sort=False):
        log_close = np.log(segment["close"])
        for horizon in (1, 6, 42):
            out.loc[segment.index, f"r{horizon}"] = log_close - log_close.shift(horizon)
    return out


def build_features(
    btc: pd.DataFrame, ethbtc: pd.DataFrame | None = None,
    bnb: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return the 20 BTC and five external candidates on the BTC master timeline.

    No observation is dropped. Missing optional sources produce missing external
    candidates. Form cross-asset rolling windows on valid synchronized returns,
    before any complete-case filtering; genuine gaps restart their warm-up.
    """
    btc = _prepare(btc, btc=True)
    ethbtc = _prepare(ethbtc) if ethbtc is not None else None
    bnb = _prepare(bnb) if bnb is not None else None
    out = pd.DataFrame(index=btc.index, columns=FEATURE_COLUMNS, dtype=float)
    btc_runs = contiguous_run_ids(btc.index, _valid_btc_prices(btc))
    for _, segment in btc.groupby(btc_runs, sort=False):
        out.loc[segment.index, BTC_FEATURES] = _btc_segment(segment)

    if ethbtc is not None:
        eth_returns = _external_returns(ethbtc).reindex(out.index)
        out["ethbtc_r6"] = eth_returns["r6"]
        out["ethbtc_r42"] = eth_returns["r42"]
    if bnb is not None:
        bnb_returns = _external_returns(bnb).reindex(out.index)
        out["bnb_r6"] = bnb_returns["r6"]
        out["bnb_r42"] = bnb_returns["r42"]
        paired = pd.DataFrame({"btc": out["btc_r1"], "bnb": bnb_returns["r1"]})
        pair_runs = contiguous_run_ids(out.index, paired.notna().all(axis=1))
        for _, segment in paired.groupby(pair_runs, sort=False):
            corr = segment["btc"].rolling(180, min_periods=180).corr(segment["bnb"])
            # A constant series has undefined correlation, even if cancellation
            # in rolling floating-point arithmetic produces a finite number.
            xstd = segment["btc"].rolling(180, min_periods=180).std(ddof=1)
            ystd = segment["bnb"].rolling(180, min_periods=180).std(ddof=1)
            corr = corr.where(xstd.gt(0) & ystd.gt(0))
            out.loc[segment.index, "btc_bnb_corr180"] = corr.clip(-1.0, 1.0)

    out = out.replace([np.inf, -np.inf], np.nan)
    out.index.name = "open_time"
    out.attrs.update({
        "feature_spec_version": "1.0",
        "available_at": "open_time + 4 hours; add actual ingestion delay for deployment",
        "scaling": "none; fit preprocessing within chronological training folds",
        "btc_run_count": int(btc_runs.nunique()),
        "ethbtc_supplied": ethbtc is not None,
        "bnb_supplied": bnb is not None,
    })
    return out


def feature_dictionary() -> pd.DataFrame:
    """Return one metadata row per candidate; warm-up is bars before first value."""
    records: list[dict[str, Any]] = []

    def add(name, family, source, formula, lookback, warmup, unit, notes=""):
        records.append({
            "feature": name, "family": family, "source": source, "formula": formula,
            "lookback_bars": lookback, "warmup_bars": warmup, "unit": unit,
            "available_at": "bar end", "notes": notes,
        })

    for h in (1, 6, 42, 84):
        add(f"btc_r{h}", "direction", "BTCUSDT", f"ln(C_t / C_(t-{h}))", h, h, "log return")
    for h in (6, 42, 180):
        add(f"rv_{h}", "risk", "BTCUSDT", f"std(r1 over last {h} returns, ddof=1)", h, h,
            "four-hour log-return SD", "Not aggregated-horizon or annualized volatility.")
    add("atrp_14", "risk", "BTCUSDT", "Wilder14(max(H-L, abs(H-C_prev), abs(L-C_prev))) / C", 14, 14,
        "fraction", "SMA seed; first TR missing; Wilder alpha=1/14.")
    add("ema_6_42", "trend", "BTCUSDT", "EMA6(C) / EMA42(C) - 1", 42, 41,
        "fraction", "First-close seeds; adjust=False; spans 6 and 42; recursive history exceeds span.")
    add("rsi_14", "trend", "BTCUSDT", "Wilder14(gains) / (Wilder14(gains)+Wilder14(losses))", 14, 14,
        "0 to 1", "SMA seeds; flat=0.5; gains only=1; losses only=0.")
    add("adx_14", "trend", "BTCUSDT", "Wilder14(abs(DIplus-DIminus)/(DIplus+DIminus))", 14, 27,
        "0 to 1", "Wilder14 TR and directional movement; SMA seeds; zero directional sum=0.")
    add("er_42", "persistence", "BTCUSDT", "abs(btc_r42) / sum(abs(r1), last 42)", 42, 42,
        "0 to 1", "Flat path=0.")
    add("bbwidth_42", "risk", "BTCUSDT", "4 * std(C, last 42, ddof=1) / mean(C, last 42)", 42, 41, "fraction")
    add("dd_180", "downside path", "BTCUSDT", "C / max(C, last 180 closes) - 1", 180, 179, "fraction <= 0")
    for name, variable in [("volume_z42", "volume"), ("trades_z42", "trades")]:
        add(name, "activity", "BTCUSDT", f"[ln(1+{variable}_t)-mean(ln(1+{variable}), preceding 42)] / sample SD",
            42, 42, "z score", "Current observation excluded from reference window; ddof=1; zero SD=missing.")
    add("taker_imbalance", "activity", "BTCUSDT", "2 * taker_buy_base / volume - 1", 1, 0,
        "-1 to 1", "Aggregate aggressor-volume balance, not order-book imbalance; zero volume=missing.")
    add("vwap_dev", "activity", "BTCUSDT", "C / (quote_volume / volume) - 1", 1, 0,
        "fraction", "Same-bar aggregate VWAP; nonpositive denominator=missing.")
    add("body_pct", "candle shape", "BTCUSDT", "(C-O) / O", 1, 0, "fraction")
    add("wick_balance", "candle shape", "BTCUSDT", "[(min(O,C)-L) - (H-max(O,C))] / (H-L)", 1, 0,
        "-1 to 1", "Flat candle=0.")
    for prefix, source in [("ethbtc", "ETHBTC"), ("bnb", "BNBUSDT")]:
        for h in (6, 42):
            add(f"{prefix}_r{h}", "cross crypto", source, f"ln(C_t / C_(t-{h}))", h, h, "log return")
    add("btc_bnb_corr180", "cross crypto", "BTCUSDT + BNBUSDT", "Pearson correlation of 180 synchronized r1 pairs", 180, 180,
        "-1 to 1", "Full contiguous pair window; constant returns=missing; same-bar descriptor.")
    return pd.DataFrame(records).set_index("feature").loc[FEATURE_COLUMNS].reset_index()


def feature_quality_report(features: pd.DataFrame) -> pd.DataFrame:
    """Summarize numerical availability without attributing unknown causes."""
    rows = []
    for name in features.columns:
        column = features[name]
        finite = pd.Series(np.isfinite(column), index=column.index)
        valid = column[finite]
        rows.append({
            "feature": name, "rows": len(column), "available": int(finite.sum()),
            "missing": int(column.isna().sum()), "infinite": int(np.isinf(column).sum()),
            "unavailable_pct": float(100 * (~finite).mean()) if len(column) else np.nan,
            "first_available": valid.index.min() if len(valid) else pd.NaT,
            "last_available": valid.index.max() if len(valid) else pd.NaT,
        })
    return pd.DataFrame(rows)


def row_loss_report(
    features: pd.DataFrame, groups: Mapping[str, Sequence[str]] | None = None,
) -> pd.DataFrame:
    """Complete-case counts by declared feature set, without dropping any rows.

    Per-feature-set counts are separate comparisons, not an additive waterfall.
    Pass a sliced training/validation feature frame for period-specific reports.
    """
    if groups is None:
        groups = {
            "BTC 20 candidates": BTC_FEATURES,
            "BTC plus ETH candidates": BTC_FEATURES + ETH_FEATURES,
            "BTC plus BNB candidates": BTC_FEATURES + BNB_FEATURES,
            "All 25 candidates": FEATURE_COLUMNS,
            "Pilot A BTC": PILOT_BTC_FEATURES,
            "Pilot B BTC plus ETH": PILOT_BTC_FEATURES + ["ethbtc_r42"],
            "Pilot C BTC plus BNB": PILOT_BTC_FEATURES + ["bnb_r6"],
            "Pilot D BTC plus ETH and BNB": PILOT_BTC_FEATURES + ["ethbtc_r42", "bnb_r6"],
        }
    rows = []
    for name, columns in groups.items():
        if not columns:
            raise ValueError(f"Feature group {name!r} is empty.")
        missing = sorted(set(columns).difference(features.columns))
        if missing:
            raise ValueError(f"Group {name!r} references absent columns: {missing}")
        eligible = np.isfinite(features[list(columns)]).all(axis=1)
        rows.append({
            "feature_set": name, "feature_count": len(columns), "input_rows": len(features),
            "eligible_rows": int(eligible.sum()), "excluded_rows": int((~eligible).sum()),
            "eligible_pct": float(100 * eligible.mean()) if len(features) else np.nan,
        })
    return pd.DataFrame(rows)


def missingness_causes(
    features: pd.DataFrame, btc: pd.DataFrame, ethbtc: pd.DataFrame | None = None,
    bnb: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Partition each feature's missing rows into source, warm-up, and other.

    ``other_unavailable`` includes zero denominators, invalid activity inputs,
    and windows containing those invalid inputs. It does not pretend these
    causes can be uniquely resolved without a separate source-data audit.
    Call on the full engineering history, before slicing a validation period,
    so a split boundary does not accidentally become a new warm-up boundary.
    """
    btc = _prepare(btc, btc=True)
    if not features.index.equals(btc.index):
        raise ValueError("Use the full BTC master timeline for missingness attribution.")
    sources = {"BTCUSDT": btc}
    if ethbtc is not None:
        sources["ETHBTC"] = _prepare(ethbtc)
    if bnb is not None:
        sources["BNBUSDT"] = _prepare(bnb)
    readiness: dict[str, tuple[pd.Series, pd.Series]] = {}
    for source, frame in sources.items():
        valid = _valid_btc_prices(frame) if source == "BTCUSDT" else _positive_close(frame)
        runs = contiguous_run_ids(frame.index, valid)
        age = frame.groupby(runs, sort=False).cumcount().astype(float)
        readiness[source] = (
            valid.reindex(features.index, fill_value=False), age.reindex(features.index),
        )
    pair_age = pd.Series(np.nan, index=features.index)
    if "BNBUSDT" in sources:
        bnbr1 = _external_returns(sources["BNBUSDT"])["r1"].reindex(features.index)
        pair_valid = features["btc_r1"].notna() & bnbr1.notna()
        pair_runs = contiguous_run_ids(features.index, pair_valid)
        pair_age = features.groupby(pair_runs, sort=False).cumcount().astype(float)
    records = []
    for meta in feature_dictionary().to_dict("records"):
        name, source = meta["feature"], meta["source"]
        missing = ~pd.Series(np.isfinite(features[name]), index=features.index)
        if name == "btc_bnb_corr180":
            btc_valid = readiness["BTCUSDT"][0]
            bnb_valid = readiness.get("BNBUSDT", (pd.Series(False, index=features.index), None))[0]
            source_valid = btc_valid & bnb_valid
            ready = pair_age.ge(179)
        elif source in readiness:
            source_valid, age = readiness[source]
            ready = age.ge(meta["warmup_bars"])
        else:
            source_valid = pd.Series(False, index=features.index)
            ready = source_valid
        unavailable_source = missing & ~source_valid
        warmup = missing & source_valid & ~ready
        other = missing & source_valid & ready
        records.append({
            "feature": name, "rows": len(features), "available": int((~missing).sum()),
            "missing_or_invalid_source": int(unavailable_source.sum()),
            "expected_run_warmup": int(warmup.sum()), "other_unavailable": int(other.sum()),
        })
    return pd.DataFrame(records)
