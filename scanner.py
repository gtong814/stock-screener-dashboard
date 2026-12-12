import json
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone, timedelta

import akshare as ak
import numpy as np
import pandas as pd
import yfinance as yf

BENCHMARK = "^HSI"
UNIVERSE_CACHE = "universe_cache.json"
META_CACHE = "meta_cache.json"
BATCH_SIZE = 80


def load_json(path: str, default):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return default


def save_json(path: str, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def fetch_ggt_universe() -> dict[str, str]:
    """Load Southbound Stock Connect (港股通) list from universe_cache.json (supports list or dict)."""
    cached = load_json(UNIVERSE_CACHE, None)
    if cached:
        universe = {}
        # 兼容 [{"symbol": "00700.HK", "name": "騰訊控股"}, ...] 格式並自動轉 4 位數
        if isinstance(cached, list):
            for item in cached:
                raw = str(item.get("symbol", "")).split(".")[0].strip()
                name = str(item.get("name", "")).strip()
                if raw.isdigit():
                    universe[f"{int(raw):04d}.HK"] = name
        # 兼容 {"0700.HK": "騰訊控股", ...} 格式
        elif isinstance(cached, dict):
            for k, v in cached.items():
                raw = str(k).split(".")[0].strip()
                if raw.isdigit():
                    universe[f"{int(raw):04d}.HK"] = str(v).strip()
        if len(universe) >= 100:
            print(f"Loaded {len(universe)} tickers from {UNIVERSE_CACHE}.")
            return universe

    # 若無快取才嘗試用 AkShare 抓取
    try:
        df = ak.stock_hk_ggt_components_em()
        code_col = next(c for c in df.columns if "代码" in c or "code" in c.lower())
        name_col = next(c for c in df.columns if "名称" in c or "name" in c.lower())
        universe = {}
        for _, row in df.iterrows():
            raw_code = str(row[code_col]).strip()
            if not raw_code.isdigit():
                continue
            universe[f"{int(raw_code):04d}.HK"] = str(row[name_col]).strip()
        if len(universe) >= 100:
            save_json(UNIVERSE_CACHE, universe)
            print(f"Fetched {len(universe)} GGT constituents from AkShare.")
            return universe
    except Exception as e:
        print(f"AkShare GGT fetch failed ({e}).")

    raise RuntimeError("Failed to fetch GGT list and no valid universe_cache.json found.")



def fetch_single_meta(ticker: str) -> tuple[str, dict]:
    try:
        info = yf.Ticker(ticker).info or {}
        return ticker, {
            "sector": info.get("sector") or "Unclassified",
            "industry": info.get("industry") or info.get("sector") or "Unclassified",
            "en_name": info.get("shortName") or "",
        }
    except Exception:
        return ticker, {"sector": "Unclassified", "industry": "Unclassified", "en_name": ""}


def update_metadata_cache(tickers: list[str]) -> dict[str, dict]:
    """Fetch sector/industry only for tickers missing from meta_cache.json."""
    cache = load_json(META_CACHE, {})
    missing = [t for t in tickers if t not in cache or cache[t].get("industry") == "Unclassified"]
    if not missing:
        return cache

    print(f"Fetching sector/industry metadata for {len(missing)} new/unclassified tickers...")
    with ThreadPoolExecutor(max_workers=8) as ex:
        futures = {ex.submit(fetch_single_meta, t): t for t in missing}
        for fut in as_completed(futures):
            t, meta = fut.result()
            cache[t] = meta

    save_json(META_CACHE, cache)
    return cache


def calc_weighted_rs(close: pd.Series) -> float:
    if len(close) < 252:
        return np.nan
    c = close.iloc[-1]
    r3 = (c / close.iloc[-63]) - 1
    r6 = (c / close.iloc[-126]) - 1
    r9 = (c / close.iloc[-189]) - 1
    r12 = (c / close.iloc[-252]) - 1
    return 0.4 * r3 + 0.2 * r6 + 0.2 * r9 + 0.2 * r12


def analyze_stock(ticker: str, name: str, meta: dict, df: pd.DataFrame) -> dict | None:
    if df is None or df.empty:
        return None

    df = df.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
    if len(df) < 210:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    if price <= 0:
        return None

    chg_1d = ((price / float(close.iloc[-2])) - 1) * 100
    chg_1w = ((price / float(close.iloc[-6])) - 1) * 100 if len(close) >= 6 else 0.0
    chg_1m = ((price / float(close.iloc[-22])) - 1) * 100 if len(close) >= 22 else 0.0

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())
    dist_high_pct = ((price / high_52w) - 1) * 100
    above_low_pct = ((price / low_52w) - 1) * 100

    adr_pct = float((((high / low) - 1) * 100).tail(20).mean())

    range_10 = (high.tail(10).max() - low.tail(10).min()) / price
    range_20 = (high.tail(20).max() - low.tail(20).min()) / price
    is_tight = bool(range_10 < 0.08 and range_10 < range_20 * 0.75)

    avg_vol_20 = float(vol.tail(20).mean())
    vol_ratio = float(vol.iloc[-1] / avg_vol_20) if avg_vol_20 > 0 else 0.0
    avg_turnover_m = float((close * vol).tail(20).mean() / 1e6)  # HK$ Millions

    checks = {
        "above_150_200": price > sma150 and price > sma200,
        "ma150_above_200": sma150 > sma200,
        "ma200_rising": sma200 > sma200_20d_ago,
        "ma50_above_150_200": sma50 > sma150 and sma50 > sma200,
        "price_above_50": price > sma50,
        "above_52w_low_30": above_low_pct >= 30.0,
        "within_52w_high_25": dist_high_pct >= -25.0,
    }

    return {
        "ticker": ticker,
        "name": name,
        "sector": meta.get("sector", "Unclassified"),
        "industry": meta.get("industry", "Unclassified"),
        "price": round(price, 2),
        "chg_pct": round(chg_1d, 2),
        "chg_1w": round(chg_1w, 2),
        "chg_1m": round(chg_1m, 2),
        "above_50": price > sma50,
        "above_200": price > sma200,
        "dist_high_pct": round(dist_high_pct, 2),
        "adr_pct": round(adr_pct, 2),
        "vol_ratio": round(vol_ratio, 2),
        "avg_turnover_m": round(avg_turnover_m, 1),
        "is_tight": is_tight,
        "raw_rs": calc_weighted_rs(close),
        "base_checks": sum(checks.values()),
    }


def download_in_batches(tickers: list[str]) -> dict[str, pd.DataFrame]:
    data_map = {}
    for i in range(0, len(tickers), BATCH_SIZE):
        batch = tickers[i : i + BATCH_SIZE]
        print(f"Downloading batch {i // BATCH_SIZE + 1}/{(len(tickers) - 1) // BATCH_SIZE + 1} ({len(batch)} tickers)...")
        try:
            raw = yf.download(
                batch,
                period="15mo",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            if len(batch) == 1:
                data_map[batch[0]] = raw
            else:
                for t in batch:
                    if t in raw.columns.get_level_values(0):
                        data_map[t] = raw[t]
        except Exception as e:
            print(f"Batch download error: {e}")
        time.sleep(0.5)
    return data_map


def build_group_rankings(stocks: list[dict]) -> list[dict]:
    """Aggregate stocks by industry to compute group rankings (like xang1234/stock-screener)."""
    grouped: dict[str, list[dict]] = {}
    for s in stocks:
        ind = s["industry"]
        if not ind or ind == "Unclassified":
            continue
        grouped.setdefault(ind, []).append(s)

    groups = []
    for ind, members in grouped.items():
        members_sorted = sorted(members, key=lambda x: (x["rs_rating"], x["minervini_score"]), reverse=True)
        top = members_sorted[0]
        groups.append({
            "industry": ind,
            "sector": top["sector"],
            "count": len(members),
            "avg_rs": round(float(np.mean([m["rs_rating"] for m in members])), 1),
            "chg_1w": round(float(np.mean([m["chg_1w"] for m in members])), 2),
            "chg_1m": round(float(np.mean([m["chg_1m"] for m in members])), 2),
            "pass_count": sum(m["minervini_pass"] for m in members),
            "top_ticker": top["ticker"],
            "top_name": top["name"],
            "top_rs": top["rs_rating"],
        })

    # Prioritize groups with >= 3 stocks, then sort by avg_rs descending
    groups.sort(key=lambda g: (g["count"] >= 3, g["avg_rs"], g["chg_1m"]), reverse=True)

    rank_lookup = {}
    for idx, g in enumerate(groups, start=1):
        g["rank"] = idx
        rank_lookup[g["industry"]] = idx

    for s in stocks:
        s["group_rank"] = rank_lookup.get(s["industry"], 999)

    return groups


def main():
    universe = fetch_ggt_universe()
    tickers = list(universe.keys())
    meta_cache = update_metadata_cache(tickers)
    price_map = download_in_batches(tickers)

    results = []
    for t in tickers:
        item = analyze_stock(t, universe[t], meta_cache.get(t, {}), price_map.get(t))
        if item:
            results.append(item)

    # Compute RS Rating (1-99 percentile across full GGT universe)
    valid_rs = [r["raw_rs"] for r in results if not np.isnan(r["raw_rs"])]
    for r in results:
        if np.isnan(r["raw_rs"]) or not valid_rs:
            r["rs_rating"] = 50
        else:
            pct = sum(x <= r["raw_rs"] for x in valid_rs) / len(valid_rs)
            r["rs_rating"] = max(1, min(99, int(round(pct * 99))))
        r["minervini_score"] = r["base_checks"] + (1 if r["rs_rating"] >= 70 else 0)
        r["minervini_pass"] = r["minervini_score"] == 8
        del r["raw_rs"]
        del r["base_checks"]

    groups = build_group_rankings(results)

    # Flag Leaders in Leading Groups (Top 20 groups, RS >= 80, 20D Avg Turnover >= HK$30M)
    for r in results:
        r["is_group_leader"] = bool(
            r["group_rank"] <= 20 and r["rs_rating"] >= 80 and r["avg_turnover_m"] >= 30.0
        )

    results.sort(key=lambda x: (x["minervini_score"], x["rs_rating"]), reverse=True)

    total = len(results) or 1
    pct_above_50 = round(sum(r["above_50"] for r in results) / total * 100, 1)
    pct_above_200 = round(sum(r["above_200"] for r in results) / total * 100, 1)
    health_score = int(round(0.6 * pct_above_50 + 0.4 * pct_above_200))

    if health_score >= 65:
        regime = "Confirmed Uptrend"
    elif health_score >= 40:
        regime = "Neutral / Choppy"
    else:
        regime = "Correction / Cash"

    hkt = timezone(timedelta(hours=8))
    output = {
        "updated_at": datetime.now(hkt).strftime("%Y-%m-%d %H:%M HKT"),
        "benchmark": BENCHMARK,
        "breadth": {
            "total_scanned": len(results),
            "pct_above_50": pct_above_50,
            "pct_above_200": pct_above_200,
            "minervini_count": sum(r["minervini_pass"] for r in results),
            "group_leaders_count": sum(r["is_group_leader"] for r in results),
            "health_score": health_score,
            "regime": regime,
        },
        "groups": groups,
        "stocks": results,
    }

    save_json("data.json", output)
    print(f"Done: {len(results)} stocks, {len(groups)} groups | Health: {health_score}")


if __name__ == "__main__":
    main()
