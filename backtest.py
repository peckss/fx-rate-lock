"""
Backtest the optimal pay-or-wait strategy on real USD/KRW data.

    python3 backtest.py                       # reads usdkrw_hourly.csv and usdkrw_daily.csv

For every payment month fully covered by the hourly data:

1. Payment window: the 6th of the previous month through the 5th (due date),
   except payments due Nov 5 and Jul 5, whose windows open on Nov 1 / Jul 1
   (term statements are posted on the 1st).
2. Checks: at CHECK_HOURS (US Eastern) on days with fresh market data. The rate
   at a check is the Close of the hourly bar ending at that time. A check is
   skipped if the newest bar is more than MAX_STALE_HOURS old (weekends,
   holidays, data gaps).
3. Locks last LOCK_DAYS calendar days from initiation, measured on the real
   clock, so a lock started on Thursday covers a weekend and one started on
   Monday does not.
4. Volatility is estimated from daily closes over the year BEFORE the window
   opens (no look-ahead). Rate moves between checks are scaled by the market
   open time between them, so the frozen weekend counts as no time.
5. The optimal strategy is solved by dynamic programming on that month's actual
   check schedule, then played on the real rates alongside benchmark strategies.
6. Savings are measured against the due-date price: Yahoo's daily Close for the
   5th (or the last trading day before it, if the 5th is a weekend or holiday).
   "Pay on due date" pays that price.
7. For comparison, the same schedule is simulated N_SIM times to give the
   model's expected saving and its spread for that month.

Outputs: printed results, backtest_results.txt, backtest_monthly.csv, backtest.png
"""

import sys
import numpy as np
import pandas as pd

HOURLY_CSV = "usdkrw_hourly.csv"
DAILY_CSV = "usdkrw_daily.csv"

CHECK_HOURS = (9, 15, 21)        # US Eastern check times; change freely
LOCK_DAYS = 6                    # lock validity, calendar days
EARLY_OPEN = {11: 1, 7: 1}       # due month -> day the window opens in that same month
MAX_STALE_HOURS = 2              # skip a check if the newest bar is older than this
VOL_LOOKBACK_DAYS = 365          # calendar days of daily data used for volatility
N_SIM = 20_000                   # simulated months per real month
Y_MAX, N_Y, N_QUAD = 0.12, 1201, 41
TZ = "America/New_York"


# ---------------------------------------------------------------------------
# Data and calendar
# ---------------------------------------------------------------------------

def load_csv(path):
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(TZ)
    return df[~df.index.duplicated()].sort_index()


def payment_windows(first, last):
    """(window_open, due_deadline, due_date) for each due date whose window lies in [first, last]."""
    out = []
    for due in pd.date_range(first.normalize().replace(day=1), last, freq="MS"):
        due = due.replace(day=5)
        if due.month in EARLY_OPEN:
            start = due.replace(day=EARLY_OPEN[due.month])
        else:
            start = (due - pd.DateOffset(months=1)).replace(day=6)
        deadline = due + pd.Timedelta(hours=23, minutes=59)
        if start >= first and deadline <= last:
            out.append((start, deadline, due))
    return out


def market_open_hours(t1, t2):
    """Hours between t1 and t2 when FX trades (closed Fri 17:00 to Sun 17:00 Eastern)."""
    grid = pd.date_range(t1, t2, freq="15min", inclusive="left")
    dow, hr = grid.dayofweek, grid.hour
    closed = ((dow == 4) & (hr >= 17)) | (dow == 5) | ((dow == 6) & (hr < 17))
    return 0.25 * np.count_nonzero(~closed)


def check_schedule(hourly, start, deadline):
    """Check times in the window and the market rate at each."""
    bar_end = hourly.index + pd.Timedelta(hours=1)
    closes = pd.Series(hourly["Close"].values, index=bar_end)
    times, rates = [], []
    for day in pd.date_range(start.normalize(), deadline.normalize(), freq="D"):
        for h in CHECK_HOURS:
            t = day + pd.Timedelta(hours=h)
            if t < start or t > deadline:
                continue
            i = closes.index.searchsorted(t, side="right") - 1
            if i < 0 or t - closes.index[i] > pd.Timedelta(hours=MAX_STALE_HOURS):
                continue
            times.append(t)
            rates.append(closes.iloc[i])
    return pd.DatetimeIndex(times), np.array(rates)


def due_date_price(daily, due):
    """Yahoo daily Close for the due date, or for the last trading day before it if the 5th
    has no bar (weekend or holiday). Yahoo stamps daily FX bars at 00:00 or 23:00 UTC depending
    on daylight saving time, so the trading date is the UTC timestamp shifted forward 2 hours.
    Returns (price, trading date used)."""
    td = (daily.index.tz_convert("UTC") + pd.Timedelta(hours=2)).normalize().tz_localize(None)
    ok = np.flatnonzero(td <= pd.Timestamp(due.date()))
    if len(ok) == 0:
        return np.nan, None
    return float(daily["Close"].iloc[ok[-1]]), td[ok[-1]].date()


def daily_vol(daily, before):
    """Std of daily log returns over VOL_LOOKBACK_DAYS before `before` (per trading day)."""
    c = daily["Close"]
    c = c[(c.index < before) & (c.index >= before - pd.Timedelta(days=VOL_LOOKBACK_DAYS))]
    return np.log(c).diff().dropna().std()


# ---------------------------------------------------------------------------
# Dynamic programming on a real check schedule
# ---------------------------------------------------------------------------

class ScheduleSolution:
    def __init__(self, times, var):
        self.times = times
        self.N = len(times) - 1
        lock = pd.Timedelta(days=LOCK_DAYS)
        tv = times.values
        # valid[j, m]: a lock started at check j is still valid at check m
        self.valid = (tv[None, :] < (tv + np.timedelta64(lock))[:, None]) & (np.arange(len(tv))[None, :] >= np.arange(len(tv))[:, None])
        self.y = np.linspace(0.0, Y_MAX, N_Y)
        self._solve(np.asarray(var))

    def _solve(self, var):
        y, N, valid = self.y, self.N, self.valid
        z, w = np.polynomial.hermite_e.hermegauss(N_QUAD)
        w = w / w.sum()
        pay = np.exp(-y)
        ages = [[a for a in range(k + 1) if valid[k - a, k]] for k in range(N + 1)]
        V = [None] * (N + 1)
        C = [None] * (N + 1)
        V[N] = {a: pay for a in ages[N]}
        C[N] = {a: np.full_like(y, np.inf) for a in ages[N]}
        for k in range(N - 1, -1, -1):
            r = -0.5 * var[k] + np.sqrt(var[k]) * z
            g = np.exp(r)
            Y = y[:, None] + r[None, :]
            relock = Y < 0
            Vn, v00 = V[k + 1], V[k + 1][0][0]
            Vk, Ck = {}, {}
            for a in ages[k]:                        # ascending: a = 0 first
                if valid[k - a, k + 1]:
                    nxt = np.where(relock, v00, np.interp(Y, y, Vn[a + 1]))
                    Ck[a] = (nxt * g[None, :]) @ w
                else:                                # expires before next check: re-lock now
                    Ck[a] = np.full_like(y, Vk[0][0])
                Vk[a] = np.minimum(pay, Ck[a])
            V[k], C[k] = Vk, Ck
        self.V, self.C = V, C

    @property
    def expected_cost(self):
        return float(self.V[0][0][0])


def run(S, sol, rule):
    """Play a strategy on paths S (n_paths, N+1) over sol's schedule. Returns KRW paid per USD."""
    S = np.atleast_2d(S)
    n, N = S.shape[0], sol.N
    if rule == "start":
        return S[:, 0].copy()
    if rule == "due":
        return S[:, -1].copy()
    if rule == "lookback":
        return S.min(axis=1)
    L = S[:, 0].copy()
    j = np.zeros(n, dtype=int)
    paid = np.full(n, np.nan)
    live = np.ones(n, dtype=bool)
    for k in range(N + 1):
        s = S[:, k]
        down = live & (s < L)
        L[down], j[down] = s[down], k
        if k == N:
            paid[live] = L[live]
            break
        expiring = ~sol.valid[j, k + 1]
        if rule == "optimal":
            yv = np.log(s / L)
            stop = np.zeros(n, dtype=bool)
            a = k - j
            for aa in np.unique(a[live]):
                m = live & (a == aa)
                stop[m] = np.exp(-yv[m]) <= np.interp(yv[m], sol.y, sol.C[k][aa])
        elif rule == "expiry":
            stop = expiring.copy()
        elif rule == "roll":
            stop = np.zeros(n, dtype=bool)
        else:
            raise ValueError(rule)
        stop &= live
        paid[stop] = L[stop]
        live &= ~stop
        exp = live & expiring
        L[exp], j[exp] = s[exp], k
        if rule == "optimal" and exp.any():
            again = exp & (1.0 <= np.interp(0.0, sol.y, sol.C[k][0]))
            paid[again] = L[again]
            live &= ~again
    return paid


def trace_optimal(S, sol):
    """Lock history and payment for one real path (for the example chart)."""
    L, j, locks = S[0], 0, []
    for k in range(sol.N + 1):
        if S[k] < L:
            L, j = S[k], k
        locks.append(L)
        if k == sol.N:
            return np.array(locks), k, L
        if np.exp(-np.log(S[k] / L)) <= np.interp(np.log(S[k] / L), sol.y, sol.C[k][k - j]):
            return np.array(locks), k, L
        if not sol.valid[j, k + 1]:
            L, j = S[k], k
            locks[-1] = L
            if 1.0 <= np.interp(0.0, sol.y, sol.C[k][0]):
                return np.array(locks), k, L


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

RULES = ["start", "due", "expiry", "roll", "optimal", "lookback"]
LABELS = {
    "start": "Pay immediately",
    "due": "Pay on due date (benchmark)",
    "expiry": "Pay when first lock expires",
    "roll": "Keep rolling, pay on due date",
    "optimal": "Optimal pay-or-wait (DP)",
    "lookback": "Best rate at check times (no-expiry bound)",
}


def bps_vs_due(P, due):
    return 1e4 * (due - P) / due


def backtest(hourly, daily, seed=0):
    rng = np.random.default_rng(seed)
    rows, examples = [], {}
    for start, deadline, due in payment_windows(hourly.index[0], hourly.index[-1]):
        times, S = check_schedule(hourly, start, deadline)
        if len(times) < 2:
            continue
        sd = daily_vol(daily, start)
        hours = np.array([market_open_hours(times[k], times[k + 1]) for k in range(len(times) - 1)])
        var = sd**2 * hours / 24.0
        sol = ScheduleSolution(times, var)

        due_price, due_day = due_date_price(daily, due)
        row = {"due": due.date(), "window_open": start.date(), "checks": len(times),
               "sigma_ann": sd * np.sqrt(252), "rate_open": S[0], "rate_due": due_price,
               "due_price_date": due_day, "rate_last_check": S[-1], "rate_min": S.min()}
        for rule in RULES:
            P = due_price if rule == "due" else run(S, sol, rule)[0]
            row[f"paid_{rule}"] = P
            row[f"bps_{rule}"] = bps_vs_due(P, due_price)

        # model expectation for this exact schedule
        r = -0.5 * var + np.sqrt(var) * rng.standard_normal((N_SIM, len(var)))
        Ssim = np.exp(np.concatenate([np.zeros((N_SIM, 1)), np.cumsum(r, axis=1)], axis=1))
        # simulated months have no separate daily close; the last check stands in for it
        sim = bps_vs_due(run(Ssim, sol, "optimal"), Ssim[:, -1])
        row["sim_mean_optimal"] = sim.mean()
        row["sim_std_optimal"] = sim.std()
        row["dp_bps_vs_open"] = 1e4 * (1 - sol.expected_cost)
        row["sim_bps_vs_open"] = 1e4 * (1 - run(Ssim, sol, "optimal").mean())
        rows.append(row)
        examples[due.date()] = (times, S, sol, due_price)
    return pd.DataFrame(rows), examples


def report(df):
    n = len(df)
    print(f"Months tested: {n}  ({df.due.iloc[0]} to {df.due.iloc[-1]} due dates)")
    print(f"Check times (ET): {CHECK_HOURS}   lock: {LOCK_DAYS} calendar days   "
          f"early-open months: {sorted(EARLY_OPEN)}")
    print(f"Volatility (prior-year daily, annualized): {df.sigma_ann.min():.1%} to {df.sigma_ann.max():.1%}\n")

    print("Average saving vs paying on the due date, real data")
    print(f"  {'strategy':44s} {'mean bps':>9s} {'std':>7s} {'P(≥ due)':>9s}")
    for rule in RULES:
        x = df[f"bps_{rule}"]
        print(f"  {LABELS[rule]:44s} {x.mean():9.1f} {x.std():7.1f} {np.mean(x >= -1e-9):9.1%}")

    real = df.bps_optimal
    exp_mean = df.sim_mean_optimal.mean()
    exp_se = np.sqrt((df.sim_std_optimal**2).sum()) / n
    z = (real.mean() - exp_mean) / exp_se
    print(f"\nOptimal strategy: real average {real.mean():.1f} bps vs model expectation for the same "
          f"months {exp_mean:.1f} ± {exp_se:.1f} bps (1 s.e.)  ->  z = {z:+.2f}")
    print(f"Optimal beat 'pay when first lock expires' in {np.mean(df.bps_optimal > df.bps_expiry + 1e-9):.0%} "
          f"of months, tied in {np.mean(np.isclose(df.bps_optimal, df.bps_expiry)):.0%}")
    print(f"Optimal captured {real.sum() / df.bps_lookback.sum():.0%} of the best-rate-at-check-times bound in total")
    gap = (df.dp_bps_vs_open - df.sim_bps_vs_open).abs().max()
    print(f"Solver check: DP prediction vs simulation (vs opening rate), max gap across months = {gap:.1f} bps\n")

    print("Month by month (bps saved vs due date)")
    print(f"  {'due':10s} {'chk':>4s} {'σ':>6s} {'open':>8s} {'due rate':>8s} {'min':>8s} "
          f"{'optimal':>8s} {'expiry':>7s} {'roll':>6s} {'lookbk':>7s} {'model':>7s}")
    for _, r in df.iterrows():
        print(f"  {str(r.due):10s} {r.checks:4d} {r.sigma_ann:6.1%} {r.rate_open:8.1f} {r.rate_due:8.1f} "
              f"{r.rate_min:8.1f} {r.bps_optimal:8.1f} {r.bps_expiry:7.1f} {r.bps_roll:6.1f} "
              f"{r.bps_lookback:7.1f} {r.sim_mean_optimal:7.1f}")


def plot(df, examples, path="backtest.png"):
    import plot_style
    import matplotlib.dates as mdates
    plt = plot_style.apply()
    C = plot_style.COLORS

    fig, ax = plt.subplots(3, 1, figsize=(12, 12.5))
    x = np.arange(len(df))
    labels = [d.strftime("%b %y") for d in pd.to_datetime(df.due)]

    ax[0].bar(x - 0.2, df.bps_optimal, 0.4, color=C["optimal"], label="Optimal pay-or-wait (real)")
    ax[0].bar(x + 0.2, df.bps_lookback, 0.4, color=C["lookback"], alpha=0.75, label="Best rate at check times (no-expiry bound)")
    ax[0].errorbar(x, df.sim_mean_optimal, yerr=df.sim_std_optimal, **plot_style.errorbar_style())
    ax[0].plot(x, df.sim_mean_optimal, "_", color=C["model"], ms=7, mew=1.2,
               label="Model expectation ± 1 s.d.")
    ax[0].axhline(0, color="#777777", lw=0.8)
    ax[0].set_xticks(x, labels, rotation=60)
    ax[0].set_ylabel("bps saved vs due-date price")
    ax[0].set_title("Monthly backtest on real USD/KRW")
    ax[0].legend()
    ax[0].grid(axis="y")

    for rule in ["optimal", "expiry", "roll", "start"]:
        ax[1].plot(x, df[f"bps_{rule}"].cumsum(), color=C[rule], lw=2, label=LABELS[rule])
    ax[1].plot(x, df.sim_mean_optimal.cumsum(), ls=":", color=C["optimal"], lw=1.4,
               label="Optimal pay-or-wait, model expectation")
    ax[1].axhline(0, color="#777777", lw=0.8)
    ax[1].set_xticks(x, labels, rotation=60)
    ax[1].set_ylabel("cumulative bps saved vs due-date price")
    ax[1].set_title("Cumulative savings by strategy")
    ax[1].legend()
    ax[1].grid()

    key = max(examples, key=lambda d: (df.set_index("due").loc[d, "bps_optimal"]))
    if pd.Timestamp("2024-12-05").date() in examples:
        key = pd.Timestamp("2024-12-05").date()
    times, S, sol, due_price = examples[key]
    locks, kpay, Lpay = trace_optimal(S, sol)
    ax[2].plot(times, S, color=C["market"], lw=1.2, label="Market rate at checks")
    ax[2].step(times[:len(locks)], locks, where="post", ls="--", color=C["optimal"], lw=1.6, label="Locked rate")
    ax[2].plot(times[kpay], Lpay, "o", color=C["optimal"], ms=9, label=f"Paid {Lpay:,.1f}")
    ax[2].axhline(due_price, color=C["due"], ls=":", lw=1.4, label=f"Due-date daily close {due_price:,.1f}")
    ax[2].xaxis.set_major_formatter(mdates.DateFormatter("%b %d", tz=times.tz))
    ax[2].set_title(f"Example month: payment due {key:%B} {key.day}, {key.year} (optimal strategy)")
    ax[2].set_ylabel("KRW per USD")
    ax[2].legend()
    ax[2].grid()

    fig.tight_layout(h_pad=2.5)
    fig.savefig(path)
    print(f"\nsaved {path}")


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

    hourly_csv = sys.argv[1] if len(sys.argv) > 1 else HOURLY_CSV
    daily_csv = sys.argv[2] if len(sys.argv) > 2 else DAILY_CSV
    with open("backtest_results.txt", "w") as f, redirect_stdout(_Tee(sys.stdout, f)):
        print(f"backtest.py results, run {datetime.now():%Y-%m-%d %H:%M}\n")
        df, examples = backtest(load_csv(hourly_csv), load_csv(daily_csv))
        report(df)
        df.to_csv("backtest_monthly.csv", index=False)
        plot(df, examples)
        print("saved backtest_monthly.csv")
        print("saved backtest_results.txt")