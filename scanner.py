import json
from datetime import datetime, timezone, timedelta
import numpy as np
import pandas as pd
import yfinance as yf

# Configure your universe (default: HKEX leaders; swap to US tickers if needed)
BENCHMARK = "^HSI"
TICKERS = [
    "0700.HK", "9988.HK", "3690.HK", "1810.HK", "0005.HK",
    "1299.HK", "0941.HK", "0388.HK", "1211.HK", "9618.HK",
    "9999.HK", "0883.HK", "2899.HK", "1818.HK", "1787.HK",
    "0981.HK", "2020.HK", "2318.HK", "0939.HK", "1398.HK",
    "0027.HK", "0669.HK", "2269.HK", "9888.HK", "9868.HK",
    "2015.HK", "9880.HK", "2276.HK", "2800.HK", "3033.HK"
]


def calc_weighted_rs(close: pd.Series) -> float:
    """IBD-style weighted 12-month performance (40% 3M, 20% 6M, 20% 9M, 20% 12M)."""
    if len(close) < 252:
        return np.nan
    c = close.iloc[-1]
    r3 = (c / close.iloc[-63]) - 1
    r6 = (c / close.iloc[-126]) - 1
    r9 = (c / close.iloc[-189]) - 1
    r12 = (c / close.iloc[-252]) - 1
    return 0.4 * r3 + 0.2 * r6 + 0.2 * r9 + 0.2 * r12


def analyze_stock(ticker: str, df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 210:
        return None

    df = df.dropna(subset=["Close", "High", "Low", "Volume"]).copy()
    if len(df) < 210:
        return None

    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    vol = df["Volume"]

    price = float(close.iloc[-1])
    prev_close = float(close.iloc[-2])
    chg_pct = ((price / prev_close) - 1) * 100

    sma50 = float(close.rolling(50).mean().iloc[-1])
    sma150 = float(close.rolling(150).mean().iloc[-1])
    sma200 = float(close.rolling(200).mean().iloc[-1])
    sma200_20d_ago = float(close.rolling(200).mean().iloc[-21])

    high_52w = float(high.tail(252).max())
    low_52w = float(low.tail(252).min())
    dist_high_pct = ((price / high_52w) - 1) * 100
    above_low_pct = ((price / low_52w) - 1) * 100

    # 20-day Average Daily Range %
    adr_pct = float((((high / low) - 1) * 100).tail(20).mean())

    # Tightness / VCP proxy: 10-day range vs 20-day range
    range_10 = (high.tail(10).max() - low.tail(10).min()) / price
    range_20 = (high.tail(20).max() - low.tail(20).min()) / price
    is_tight = bool(range_10 < 0.08 and range_10 < range_20 * 0.75)

    # Volume ratio vs 20-day average
    avg_vol_20 = float(vol.tail(20).mean())
    vol_ratio = float(vol.iloc[-1] / avg_vol_20) if avg_vol_20 > 0 else 0.0

    # Minervini Trend Template (7 price/MA checks; RS check added after universe ranking)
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
        "price": round(price, 2),
        "chg_pct": round(chg_pct, 2),
        "sma50": round(sma50, 2),
        "sma200": round(sma200, 2),
        "above_50": price > sma50,
        "above_200": price > sma200,
        "dist_high_pct": round(dist_high_pct, 2),
        "adr_pct": round(adr_pct, 2),
        "vol_ratio": round(vol_ratio, 2),
        "is_tight": is_tight,
        "raw_rs": calc_weighted_rs(close),
        "base_checks": sum(checks.values()),
    }


def main():
    all_symbols = list(dict.fromkeys([BENCHMARK] + TICKERS))
    raw = yf.download(all_symbols, period="15mo", group_by="ticker", auto_adjust=True, progress=False)

    results = []
    for t in TICKERS:
        try:
            df = raw[t] if len(all_symbols) > 1 else raw
            item = analyze_stock(t, df)
            if item:
                results.append(item)
        except Exception as e:
            print(f"Skipping {t}: {e}")

    # Compute RS Rating (1-99 percentile across scanned universe)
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

    results.sort(key=lambda x: (x["minervini_score"], x["rs_rating"]), reverse=True)

    # Market Breadth & Health Score (0-100)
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
            "health_score": health_score,
            "regime": regime,
        },
        "stocks": results,
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"Saved {len(results)} stocks to data.json | Health Score: {health_score}")


if __name__ == "__main__":
    main()
