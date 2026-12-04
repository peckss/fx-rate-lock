"""
Download USD/KRW history from Yahoo Finance and save it to CSV.

    pip install yfinance pandas
    python3 download_usdkrw.py

Outputs
  usdkrw_hourly.csv : hourly bars, last ~730 days (Yahoo's limit for 1h data)
  usdkrw_daily.csv  : daily bars, back to 2003

Timestamps are converted to US Eastern time (EST/EDT, handled automatically). A `rate` column (= Close) is added
so fx_rate_lock.load_path_csv() can read the files directly.
"""

import yfinance as yf

TICKER = "KRW=X"          # Yahoo quotes this as KRW per 1 USD


def save(df, path):
    if df.empty:
        raise SystemExit(f"No data returned for {path}; Yahoo may be rate-limiting, try again later.")
    df = df[["Open", "High", "Low", "Close"]].copy()
    df.index = df.index.tz_convert("America/New_York")
    df.index.name = "time_et"
    df["rate"] = df["Close"]
    df.to_csv(path)
    print(f"{path}: {len(df):,} rows, {df.index[0]} -> {df.index[-1]}")


if __name__ == "__main__":
    t = yf.Ticker(TICKER)
    # 1h data is only served for roughly the last 730 days; 729d stays safely inside that.
    save(t.history(period="729d", interval="1h"), "usdkrw_hourly.csv")
    save(t.history(start="2003-01-01", interval="1d"), "usdkrw_daily.csv")
