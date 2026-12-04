"""
Estimate USD/KRW volatility from the daily CSV made by download_usdkrw.py.

    python3 estimate_vol.py                      # reads usdkrw_daily.csv
    python3 estimate_vol.py some_other_file.csv

Prints annualized volatility over several windows and by calendar year,
lists the biggest daily moves (check these by eye for bad data), and saves
a chart of rolling 3-month volatility to usdkrw_vol.png. Everything printed
is also saved to usdkrw_vol_results.txt (overwritten on each run).

Method: daily log returns ln(C_t / C_{t-1}), standard deviation, times sqrt(252).
Also reports the Parkinson estimator, which uses each day's High/Low range.
"""

import sys
import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    df = df[~df.index.duplicated()].sort_index()
    df = df[(df["Close"] > 0) & df["Close"].notna()]
    return df


def close_vol(returns):
    """Annualized close-to-close volatility."""
    return returns.std() * np.sqrt(TRADING_DAYS)


def parkinson_vol(df):
    """Annualized Parkinson volatility from daily High/Low."""
    hl = np.log(df["High"] / df["Low"])
    hl = hl[(hl > 0) & np.isfinite(hl)]
    return np.sqrt((hl**2).mean() / (4 * np.log(2))) * np.sqrt(TRADING_DAYS)


def main(path="usdkrw_daily.csv"):
    df = load(path)
    r = np.log(df["Close"]).diff().dropna()
    end = r.index[-1]
    print(f"{path}: {len(df):,} days, {df.index[0].date()} -> {df.index[-1].date()}\n")

    print("Annualized volatility")
    print(f"  {'window':14s} {'close-to-close':>15s} {'Parkinson (H/L)':>16s}")
    for label, years in [("last 1 year", 1), ("last 2 years", 2), ("last 5 years", 5), ("all data", None)]:
        if years is None:
            rr, dd = r, df
        else:
            start = end - pd.DateOffset(years=years)
            rr, dd = r[r.index > start], df[df.index > start]
        print(f"  {label:14s} {close_vol(rr):15.1%} {parkinson_vol(dd):16.1%}")

    print("\nBy calendar year (close-to-close)")
    for year, rr in r.groupby(r.index.year):
        if len(rr) > 20:
            print(f"  {year}  {close_vol(rr):6.1%}   ({len(rr)} days)")

    print("\nBiggest daily moves (check these are real, not bad data)")
    for t, x in r.abs().sort_values(ascending=False).head(8).items():
        print(f"  {t.date()}  {r[t]:+.2%}")

    rolling = r.rolling(63).std() * np.sqrt(TRADING_DAYS)       # ~3 months
    import plot_style
    plt = plot_style.apply()
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rolling.index, 100 * rolling, lw=1.4, color=plot_style.COLORS["market"])
    ax.set_ylabel("annualized volatility (%)")
    ax.set_title("USD/KRW rolling 3-month volatility")
    ax.grid()
    fig.tight_layout()
    fig.savefig("usdkrw_vol.png")
    print("\nsaved usdkrw_vol.png")
    print(f"\nTo use in the model:  Params(sigma={close_vol(r[r.index > end - pd.DateOffset(years=1)]):.3f})")


class _Tee:
    """Send printed output to the terminal and a file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()


if __name__ == "__main__":
    from contextlib import redirect_stdout
    from datetime import datetime

    RESULTS_TXT = "usdkrw_vol_results.txt"
    with open(RESULTS_TXT, "w") as f, redirect_stdout(_Tee(sys.stdout, f)):
        print(f"estimate_vol.py results, run {datetime.now():%Y-%m-%d %H:%M}")
        main(*sys.argv[1:])
        print(f"saved {RESULTS_TXT}")