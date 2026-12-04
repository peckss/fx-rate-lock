"""
Event study: how political and policy shocks moved USD/KRW (Step 7).

    python3 event_study.py                    # reads usdkrw_hourly.csv

Method
------
1. A consistent daily series is built from the hourly data: the rate at the
   New York 5pm close each weekday (Close of the hourly bar ending at 17:00 ET).
2. For each event, day 0 is the first 5pm close at or after the event time.
3. Normal volatility sigma_pre is the standard deviation of daily log returns over
   60 trading days ending 6 trading days before day 0 (so the event and any
   run-up are excluded).
4. Reported for each event:
     day-0 move and its z-score            r_0 / sigma_pre
     cumulative move over days 0..K        sum of r_0..r_K, K = 1, 5, 20
     its z-score                           CAR / (sigma_pre * sqrt(K + 1))
     volatility after vs before            std(r_1..r_20) / sigma_pre
     value of the free lock before/after   DP saving (fx_rate_lock.py) at each volatility
   Positive moves mean USD/KRW rose: the won weakened.
5. Events are grouped by type, and group averages are tested the same way.
6. The largest standardized days in the whole sample are listed for comparison.

Event times are US Eastern. Times marked "approx" are to the nearest hour or so;
with day-0 defined at the 5pm close, small timing errors do not change results.

Outputs: printed results, event_study_results.txt, event_study_events.csv,
event_study.png, event_study_martial_law.png
"""

import sys
import numpy as np
import pandas as pd

HOURLY_CSV = "usdkrw_hourly.csv"
TZ = "America/New_York"
PRE_DAYS, GAP_DAYS = 60, 6          # volatility window and gap before day 0
HORIZONS = (1, 5, 20)
PLOT_WINDOW = (-5, 20)
TRADING_DAYS = 252

# (time ET, short label, category, note)
EVENTS = [
    ("2024-11-06 02:30", "Trump wins US election", "US trade policy: escalation",
     "Victory declared early Nov 6 ET (approx); tariff-heavy platform"),
    ("2024-12-03 08:27", "Martial law declared", "Korean politics",
     "10:27pm KST Dec 3; lifted about six hours later"),
    ("2024-12-14 03:00", "Yoon impeached by parliament", "Korean politics",
     "Vote passed 5pm KST Saturday Dec 14; first trading reaction Monday"),
    ("2025-04-02 16:00", "Liberation Day tariffs", "US trade policy: escalation",
     "Reciprocal tariffs announced, 25% on Korea (Rose Garden, approx 4pm ET)"),
    ("2025-04-03 22:22", "Court removes Yoon", "Korean politics",
     "Constitutional Court ruling, 11:22am KST Apr 4"),
    ("2025-04-09 13:18", "90-day tariff pause", "US trade policy: de-escalation",
     "Announced on Truth Social, 1:18pm ET"),
    ("2025-05-01 21:00", "Taiwan dollar surge", "Currency and FX policy",
     "Record Taiwan dollar rally after US-Taiwan trade talks spills over to the won (approx)"),
    ("2025-05-14 03:00", "US-Korea currency talks reported", "Currency and FX policy",
     "News of a May 5 FX meeting in Milan (approx)"),
    ("2025-06-03 07:00", "Lee Jae-myung elected", "Korean politics",
     "Snap presidential election; polls closed 8pm KST (approx)"),
    ("2025-07-07 12:00", "25% tariff letter to Korea", "US trade policy: escalation",
     "Letter posted on Truth Social, effective Aug 1 (approx)"),
    ("2025-07-30 19:00", "US-Korea trade deal (15%)", "US trade policy: de-escalation",
     "Announced late Wednesday on Truth Social (approx)"),
    ("2025-12-23 19:05", "FX authorities' verbal intervention", "Currency and FX policy",
     "9:05am KST Dec 24, with dollar-supply measures"),
    ("2026-02-28 01:15", "US-Israel strikes on Iran", "Geopolitics",
     "War begins Saturday Feb 28; first trading reaction Monday Mar 2"),
]

CATEGORY_COLORS = {
    "Korean politics": "#B2182B",
    "US trade policy: escalation": "#D9822B",
    "US trade policy: de-escalation": "#1B9E8F",
    "Currency and FX policy": "#6B7F2A",
    "Geopolitics": "#555555",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_hourly(path):
    h = pd.read_csv(path, index_col=0)
    h.index = pd.to_datetime(h.index, utc=True).tz_convert(TZ)
    return h[~h.index.duplicated()].sort_index()


def ny_close_series(hourly, max_stale_hours=3):
    """Rate at 5pm ET each weekday: Close of the latest hourly bar ending by 17:00."""
    closes = pd.Series(hourly["Close"].values, index=hourly.index + pd.Timedelta(hours=1))
    days = pd.bdate_range(closes.index[0].normalize(), closes.index[-1].normalize(), tz=TZ)
    out = {}
    for d in days:
        t = d + pd.Timedelta(hours=17)
        i = closes.index.searchsorted(t, side="right") - 1
        if i >= 0 and t - closes.index[i] <= pd.Timedelta(hours=max_stale_hours):
            out[t] = closes.iloc[i]
    return pd.Series(out)


# ---------------------------------------------------------------------------
# Event statistics
# ---------------------------------------------------------------------------

def lock_value_bps(sigma_ann):
    """Value of the free lock (expected saving vs the opening rate, bps per month)
    from the simulation model at a given volatility."""
    import fx_rate_lock as fx
    return 1e4 * (1 - fx.solve(fx.Params(sigma=float(sigma_ann))).expected_cost)


def event_stats(rates, events, with_lock_value=True):
    r = np.log(rates).diff().dropna()
    rows, paths = [], {}
    for when, label, cat, note in events:
        t = pd.Timestamp(when, tz=TZ)
        i0 = r.index.searchsorted(t, side="left")             # first close at/after the event
        if i0 - GAP_DAYS - PRE_DAYS < 0 or i0 + max(HORIZONS) >= len(r):
            print(f"  skipped (not enough data around it): {label}")
            continue
        pre = r.iloc[i0 - GAP_DAYS - PRE_DAYS: i0 - GAP_DAYS]
        sd = pre.std()
        post = r.iloc[i0 + 1: i0 + 21]
        row = {"date": r.index[i0].date(), "event": label, "category": cat,
               "event_time_et": when, "note": note, "sigma_pre_ann": sd * np.sqrt(TRADING_DAYS),
               "sigma_post_ann": post.std() * np.sqrt(TRADING_DAYS), "vol_ratio": post.std() / sd,
               "rate_before": rates.loc[r.index[i0 - 1]], "r0": r.iloc[i0], "z0": r.iloc[i0] / sd}
        for K in HORIZONS:
            car = r.iloc[i0: i0 + K + 1].sum()
            row[f"car{K}"] = car
            row[f"z{K}"] = car / (sd * np.sqrt(K + 1))
        if with_lock_value:
            row["lock_pre_bps"] = lock_value_bps(row["sigma_pre_ann"])
            row["lock_post_bps"] = lock_value_bps(row["sigma_post_ann"])
        lo, hi = PLOT_WINDOW
        cum = np.log(rates.iloc[i0 + lo: i0 + hi + 2].values / rates.loc[r.index[i0 - 1]])
        paths[label] = pd.Series(cum, index=np.arange(lo - 1, hi + 1)[: len(cum)])
        rows.append(row)
    return pd.DataFrame(rows), paths


def group_stats(df):
    out = []
    for cat, g in df.groupby("category", sort=False):
        row = {"category": cat, "n": len(g)}
        for K in (0,) + HORIZONS:
            col = "r0" if K == 0 else f"car{K}"
            sd_daily = g.sigma_pre_ann / np.sqrt(TRADING_DAYS)
            row[f"mean{K}"] = g[col].mean()
            row[f"z{K}"] = g[col].sum() / np.sqrt(((sd_daily**2) * (K + 1)).sum())
        out.append(row)
    return pd.DataFrame(out)


def largest_days(rates, events, n=12):
    r = np.log(rates).diff().dropna()
    sd = r.rolling(PRE_DAYS).std().shift(GAP_DAYS)
    z = (r / sd).dropna()
    ev_days = {}
    for when, label, *_ in events:
        i0 = r.index.searchsorted(pd.Timestamp(when, tz=TZ), side="left")
        for k in (0, 1):
            if i0 + k < len(r):
                ev_days.setdefault(r.index[i0 + k], label + (" (next day)" if k else ""))
    top = z.abs().sort_values(ascending=False).head(n).index
    return pd.DataFrame([{"date": d.date(), "r": r[d], "z": z[d], "rate": rates[d],
                          "event": ev_days.get(d, "")} for d in sorted(top)])


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def pct(x):
    return f"{100 * x:+.2f}%"


def report(df, groups, top, rates):
    print(f"Daily series: 5pm ET closes, {rates.index[0].date()} to {rates.index[-1].date()} "
          f"({len(rates)} days)")
    print(f"Normal volatility: {PRE_DAYS} trading days ending {GAP_DAYS} days before each event")
    print("Positive = USD/KRW up = won weaker. z = move / normal volatility over the same horizon.\n")

    print("Events")
    print(f"  {'day 0':10s} {'event':35s} {'day 0':>8s} {'z':>6s} {'days 0-5':>9s} {'z':>6s} "
          f"{'days 0-20':>10s} {'z':>6s} {'vol after/before':>17s}")
    for _, e in df.iterrows():
        print(f"  {str(e.date):10s} {e.event:35s} {pct(e.r0):>8s} {e.z0:+6.1f} {pct(e.car5):>9s} {e.z5:+6.1f} "
              f"{pct(e.car20):>10s} {e.z20:+6.1f} {e.vol_ratio:16.2f}x")

    print("\nBy type of event (average move; z combines all events in the group)")
    print(f"  {'category':32s} {'n':>2s} {'day 0':>8s} {'z':>6s} {'days 0-5':>9s} {'z':>6s} "
          f"{'days 0-20':>10s} {'z':>6s}")
    for _, g in groups.iterrows():
        print(f"  {g.category:32s} {g.n:2d} {pct(g.mean0):>8s} {g.z0:+6.1f} {pct(g.mean5):>9s} {g.z5:+6.1f} "
              f"{pct(g.mean20):>10s} {g.z20:+6.1f}")

    if "lock_pre_bps" in df:
        print("\nVolatility and the value of the free lock (simulation model, 6-day lock, 3 checks/day)")
        print(f"  {'event':35s} {'vol before':>10s} {'vol after':>10s} {'lock value before':>18s} {'after':>8s}")
        for _, e in df.iterrows():
            print(f"  {e.event:35s} {e.sigma_pre_ann:10.1%} {e.sigma_post_ann:10.1%} "
                  f"{e.lock_pre_bps:13.0f} bps {e.lock_post_bps:7.0f} bps")

    print("\nLargest standardized daily moves in the sample")
    print(f"  {'date':10s} {'move':>8s} {'z':>6s} {'rate':>8s}  event in the list")
    for _, d in top.iterrows():
        print(f"  {str(d.date):10s} {pct(d.r):>8s} {d.z:+6.1f} {d.rate:8.1f}  {d.event or '—'}")


def plot(df, paths, hourly, path_main="event_study.png", path_ml="event_study_martial_law.png"):
    import plot_style
    import matplotlib.dates as mdates
    plt = plot_style.apply()

    cats = list(dict.fromkeys(df.category))
    n = len(cats)
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(13, 3.9 * nrow), sharex=True)
    axes = np.atleast_1d(axes).ravel()
    styles = ["-", "--", "-.", ":"]
    for ax, cat in zip(axes, cats):
        g = df[df.category == cat]
        for j, (_, e) in enumerate(g.iterrows()):
            p = paths[e.event]
            ax.plot(p.index, 100 * p.values, ls=styles[j % 4], lw=1.9, color=CATEGORY_COLORS.get(cat, "#333333"),
                    alpha=1 - 0.15 * j, label=f"{e.event} ({e.date:%b %Y})")
        ax.axhline(0, color="#777777", lw=0.8)
        ax.axvline(0, color="#999999", lw=0.8, ls=":")
        ax.set_title(cat)
        ax.set_ylabel("USD/KRW change (%)\nfrom day before")
        ax.legend(fontsize=8, loc="best")
        ax.grid()
    for ax in axes[n:]:
        ax.axis("off")
    for ax in axes[max(0, n - ncol):n]:
        ax.set_xlabel("trading days from event (0 = first NY close after it)")
    fig.suptitle("USD/KRW around political and policy events (up = won weaker)", y=1.0, fontsize=13)
    fig.tight_layout()
    fig.savefig(path_main)
    print(f"\nsaved {path_main}")

    # Martial law, hour by hour
    lo, hi = pd.Timestamp("2024-12-02 20:00", tz=TZ), pd.Timestamp("2024-12-06 17:00", tz=TZ)
    h = hourly[(hourly.index >= lo) & (hourly.index <= hi)].copy()
    C = plot_style.COLORS
    # break lines across missing hours instead of drawing straight segments through them
    full = pd.date_range(h.index[0], h.index[-1], freq="h", tz=TZ)
    h = h.reindex(full)
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.fill_between(h.index + pd.Timedelta(minutes=30), h.Low, h.High, color="#B2182B", alpha=0.15,
                    lw=0, label="hourly high–low range")
    ax.plot(h.index + pd.Timedelta(hours=1), h.Close, color=C["market"], lw=1.4, label="hourly close")
    # shade weekday gaps in Yahoo's data (weekend closure is not shaded)
    miss = h.Close.isna()
    runs = (miss != miss.shift()).cumsum()
    labeled = False
    for _, g in h[miss].groupby(runs[miss]):
        a, b = g.index[0], g.index[-1] + pd.Timedelta(hours=1)
        if b - a <= pd.Timedelta(hours=12):
            ax.axvspan(a, b, color="#CCCCCC", alpha=0.5, lw=0, label=None if labeled else "no Yahoo data")
            labeled = True
    marks = [("2024-12-03 08:27", "Martial law declared (10:27pm KST)"),
             ("2024-12-03 11:00", "Parliament votes to lift (about 1am KST)"),
             ("2024-12-03 14:30", "Martial law lifted (about 4:30am KST)")]
    ymax = h.High.max()
    for k, (t, text) in enumerate(marks):
        x = pd.Timestamp(t, tz=TZ)
        ax.axvline(x, color="#B2182B", ls=":", lw=1)
        ax.annotate(f"{k + 1}", (x, ymax + 1.2), ha="center", fontsize=8.5, color="#7A1020",
                    bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="#B2182B", lw=0.8))
    key = "\n".join(f"{k + 1}  {text}" for k, (_, text) in enumerate(marks))
    ax.text(0.99, 0.97, key, transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color="#7A1020",
            bbox=dict(fc="white", ec="#DDDDDD", lw=0.8))
    ax.set_ylim(top=ymax + 3)
    ax.xaxis.set_major_locator(mdates.DayLocator(tz=TZ))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=TZ))
    ax.set_ylabel("KRW per USD")
    ax.set_title("Martial law, hour by hour (US Eastern time)")
    ax.legend(loc="lower right")
    ax.grid()
    fig.tight_layout()
    fig.savefig(path_ml)
    print(f"saved {path_ml}")


class _Tee:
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

    path = sys.argv[1] if len(sys.argv) > 1 else HOURLY_CSV
    with open("event_study_results.txt", "w") as f, redirect_stdout(_Tee(sys.stdout, f)):
        print(f"event_study.py results, run {datetime.now():%Y-%m-%d %H:%M}\n")
        hourly = load_hourly(path)
        rates = ny_close_series(hourly)
        df, paths = event_stats(rates, EVENTS)
        groups = group_stats(df)
        top = largest_days(rates, EVENTS)
        report(df, groups, top, rates)
        df.to_csv("event_study_events.csv", index=False)
        plot(df, paths, hourly)
        print("saved event_study_events.csv")
        print("saved event_study_results.txt")
