"""
Optimal pay-or-wait policy for a cancellable FX rate lock.

Setting
-------
Tuition is a fixed USD amount paid in KRW, due on the 5th of every month.
The payment platform quotes a USD/KRW rate; initiating a payment locks that
rate until 6 calendar days after initiation or the 5th of the month,
whichever is sooner. Before the lock expires you must either pay at the
locked rate or cancel. Cancelling and re-initiating is free and unlimited,
but the new lock uses the rate at that moment.

The "or the 5th, whichever is sooner" cap needs no special handling: the
model ends at the due date, where you pay at your current lock, so any lock
validity beyond the 5th is never used.

Two facts make the problem low-dimensional:

1. Re-locking whenever the market rate falls below your lock is always right:
   you get a lower rate AND a fresh expiry clock. So it is applied
   automatically at every check.
2. When a lock is about to expire, "cancel and re-lock now" dominates both
   letting it lapse and paying later at a worse rate, so what the platform
   does on expiry (lapse vs. auto-pay) only matters if you miss a check.
   An attentive payer never lets that happen, so it does not enter the model.

What remains is one decision at each check: PAY at the locked rate L, or WAIT.

State at check t:  y = log(S_t / L) >= 0   (how far your lock is below market)
                   a = checks since lock    (lock age)
Values are normalized by the current rate S_t (expected KRW paid per USD / S_t).
Under GBM the problem is scale-invariant, so V(t, y, a) is all we need.

Solved by backward dynamic programming on a y-grid with Gauss-Hermite
quadrature over the log-return, then evaluated by Monte Carlo against
simple benchmark policies.
"""

from dataclasses import dataclass, field
import numpy as np


TRADING_DAYS = 252


@dataclass
class Params:
    sigma: float = 0.104         # annualized USD/KRW vol: Yahoo daily close-to-close, last 1-2 yrs (Dec 2026)
    mu: float = 0.0              # annualized drift of the rate (0 = no view)
    days: int = 21               # trading days from one 5th to the next (~1 calendar month)
    checks_per_day: int = 3      # how often you look at the rate (change freely)
    lock_days: float = 6.0       # lock validity in CALENDAR days from initiation
    y_max: float = 0.12          # grid upper bound for log(S/L)
    n_y: int = 1201
    n_quad: int = 41

    @property
    def dt(self):
        return 1.0 / (TRADING_DAYS * self.checks_per_day)

    @property
    def n_steps(self):
        return self.days * self.checks_per_day          # last check = due date

    @property
    def lock_trading_days(self):
        """Calendar lock length converted to trading time: the rate does not move
        on weekends, so 6 calendar days is on average 6 * 5/7 = 4.29 trading days."""
        return self.lock_days * 5.0 / 7.0

    @property
    def max_age(self):
        """Largest lock age (in checks) at which the lock is still valid."""
        lock_checks = self.lock_trading_days * self.checks_per_day
        return max(1, int(np.floor(lock_checks + 1e-9)))


@dataclass
class Solution:
    params: Params
    y: np.ndarray
    V: list = field(repr=False)      # V[t][a] -> array over y
    C: list = field(repr=False)      # continuation value C[t][a] -> array over y

    @property
    def expected_cost(self):
        """Expected payment / S_0 under the optimal policy."""
        return float(self.V[0][0][0])

    def boundary_bps(self):
        """Pay threshold: pay once your lock is at least this many bps below market.
        Returns array [t, a] (np.nan where you never pay early at that state)."""
        p = self.params
        out = np.full((p.n_steps + 1, p.max_age + 1), np.nan)
        pay = np.exp(-self.y)
        for t in range(p.n_steps):
            for a in range(p.max_age + 1):
                stop = pay <= self.C[t][a]
                if stop.any():
                    out[t, a] = 1e4 * self.y[np.argmax(stop)]
        out[p.n_steps, :] = 0.0
        return out


def solve(p: Params) -> Solution:
    y = np.linspace(0.0, p.y_max, p.n_y)
    z, w = np.polynomial.hermite_e.hermegauss(p.n_quad)
    w = w / w.sum()
    r = (p.mu - 0.5 * p.sigma**2) * p.dt + p.sigma * np.sqrt(p.dt) * z   # log-returns
    growth = np.exp(r)
    A = p.max_age
    N = p.n_steps
    pay = np.exp(-y)

    V = [None] * (N + 1)
    C = [None] * (N + 1)
    V[N] = [pay.copy() for _ in range(A + 1)]
    C[N] = [np.full_like(y, np.inf) for _ in range(A + 1)]

    Y = y[:, None] + r[None, :]
    relock = Y < 0
    for t in range(N - 1, -1, -1):
        Vn = V[t + 1]
        Vt = [None] * (A + 1)
        Ct = [None] * (A + 1)
        for a in range(A):                       # lock still valid at next check
            nxt = np.where(relock, Vn[0][0], np.interp(Y, y, Vn[a + 1]))
            Ct[a] = (nxt * growth[None, :]) @ w
            Vt[a] = np.minimum(pay, Ct[a])
        # a == A: lock expires before next check -> pay now, or cancel & re-lock
        # at the current rate (state y=0, a=0 at this same check).
        Ct[A] = np.full_like(y, Vt[0][0])
        Vt[A] = np.minimum(pay, Ct[A])
        V[t], C[t] = Vt, Ct
    return Solution(p, y, V, C)


# ---------------------------------------------------------------------------
# Policy evaluation on price paths (simulated or historical)
# ---------------------------------------------------------------------------

def simulate_paths(p: Params, n_paths: int, seed: int = 0) -> np.ndarray:
    """USD/KRW paths at check times, normalized to S_0 = 1. Shape (n_paths, N+1)."""
    rng = np.random.default_rng(seed)
    r = (p.mu - 0.5 * p.sigma**2) * p.dt + p.sigma * np.sqrt(p.dt) * rng.standard_normal((n_paths, p.n_steps))
    return np.exp(np.concatenate([np.zeros((n_paths, 1)), np.cumsum(r, axis=1)], axis=1))


def run_policy(S: np.ndarray, p: Params, rule, sol: Solution = None) -> np.ndarray:
    """Apply a pay rule along each path. S: (n_paths, N+1). Returns KRW paid per USD.

    rule: 'optimal'      -> DP policy
          'expiry'       -> lock at start, re-lock when lower, pay when the lock is about to expire
          'roll'         -> never pay early; keep re-locking, pay on the due date
          'start'        -> pay immediately
          'due'          -> pay at the due-date rate with no lock
          'lookback'     -> no expiry at all: pay the lowest rate seen at any check (no-expiry bound)
    """
    S = np.atleast_2d(S)
    n, N1 = S.shape
    N = N1 - 1
    A = p.max_age
    if rule == "start":
        return S[:, 0].copy()
    if rule == "due":
        return S[:, -1].copy()
    if rule == "lookback":
        return S.min(axis=1)

    L = S[:, 0].copy()
    age = np.zeros(n, dtype=int)
    paid = np.full(n, np.nan)
    live = np.ones(n, dtype=bool)
    for t in range(N + 1):
        s = S[:, t]
        down = live & (s < L)                    # always re-lock when lower
        L[down], age[down] = s[down], 0
        if t == N:
            paid[live] = L[live]
            break
        if rule == "optimal":
            yv = np.log(s / L)
            stop = np.zeros(n, dtype=bool)
            for a in np.unique(age[live]):
                m = live & (age == a)
                cont = np.interp(yv[m], sol.y, sol.C[t][a])
                stop[m] = np.exp(-yv[m]) <= cont
        elif rule == "expiry":
            stop = age == A
        elif rule == "roll":
            stop = np.zeros(n, dtype=bool)
        else:
            raise ValueError(rule)
        stop &= live
        paid[stop] = L[stop]
        live &= ~stop
        # expiring locks that were not paid: cancel & re-lock at current rate,
        # then (optimal rule) reconsider paying at that fresh lock
        exp = live & (age == A)
        L[exp], age[exp] = s[exp], 0
        if rule == "optimal" and exp.any():
            again = exp & (1.0 <= np.interp(0.0, sol.y, sol.C[t][0]))
            paid[again] = L[again]
            live &= ~again
        age[live] += 1
    return paid


def summarize(S, p, sol):
    rules = ["start", "due", "expiry", "roll", "optimal", "lookback"]
    due = S[:, -1]
    rows = {}
    for rule in rules:
        P = run_policy(S, p, rule, sol)
        sav = 1e4 * (due - P) / due                     # bps saved vs paying on due date
        rows[rule] = (sav.mean(), sav.std(), np.mean(P <= due))
    return rows


# ---------------------------------------------------------------------------
# Drivers
# ---------------------------------------------------------------------------

LABELS = {
    "start":    "Pay immediately",
    "due":      "Pay on due date (benchmark)",
    "expiry":   "Pay when first lock expires",
    "roll":     "Keep rolling, pay on due date",
    "optimal":  "Optimal pay-or-wait (DP)",
    "lookback": "Best rate at check times (no-expiry bound)",
}


def report(p: Params, n_paths=100_000, seed=1):
    sol = solve(p)
    S = simulate_paths(p, n_paths, seed)
    rows = summarize(S, p, sol)
    print(f"\nσ={p.sigma:.1%}  μ={p.mu:+.0%}  window={p.days} trading days  checks/day={p.checks_per_day}  "
          f"lock={p.lock_days:g} calendar days (= {p.lock_trading_days:.2f} trading days = {p.max_age} checks)")
    print(f"DP expected cost / S0 = {sol.expected_cost:.6f}  -> {1e4*(1-sol.expected_cost):.1f} bps below S0")
    print(f"  {'policy':44s} {'mean bps':>9s} {'std':>7s} {'P(≤ due)':>9s}")
    for k, (m, s, f) in rows.items():
        print(f"  {LABELS[k]:44s} {m:9.1f} {s:7.1f} {f:9.1%}")
    B = sol.boundary_bps()
    print("\nPay cutoff for an EXPIRING lock (pay if lock is at least this far below market)")
    for d in (20, 15, 10, 5, 3, 2, 1):
        if d <= p.days:
            t = p.n_steps - d * p.checks_per_day
            print(f"  {d:2d} trading days left: {B[t, p.max_age]:6.0f} bps")
    return sol, rows


def checks_sensitivity(base: Params, checks=(1, 2, 3, 6, 12), n_paths=40_000):
    print("\nMean savings vs paying on due date (bps) by checks per day: optimal | best rate at check times")
    out = {}
    for c in checks:
        p = Params(**{**base.__dict__, "checks_per_day": c})
        sol = solve(p)
        S = simulate_paths(p, n_paths, seed=11)
        due = S[:, -1]
        opt = (1e4 * (due - run_policy(S, p, "optimal", sol)) / due).mean()
        lb = (1e4 * (due - S.min(axis=1)) / due).mean()
        out[c] = (opt, lb)
        print(f"  {c:2d} checks/day: {opt:7.1f} | {lb:6.1f}")
    return out


def sensitivity(base: Params, locks=(2, 4, 6, 8), sigmas=(0.08, 0.104, 0.14), n_paths=40_000):
    print("\nMean savings vs paying on due date (bps), optimal policy | best rate at check times")
    print("  lock\\σ    " + "".join(f"{s:>16.1%}" for s in sigmas))
    table = {}
    for h in locks:
        line = f"  {h:>3g} days "
        for sg in sigmas:
            p = Params(**{**base.__dict__, "lock_days": h, "sigma": sg})
            sol = solve(p)
            S = simulate_paths(p, n_paths, seed=7)
            due = S[:, -1]
            opt = (1e4 * (due - run_policy(S, p, "optimal", sol)) / due).mean()
            lb = (1e4 * (due - S.min(axis=1)) / due).mean()
            table[(h, sg)] = (opt, lb)
            line += f"{opt:8.1f} |{lb:6.1f}"
        print(line)
    return table


def plot(sol: Solution, table, base: Params, path="fx_rate_lock.png"):
    import plot_style
    plt = plot_style.apply()
    C = plot_style.COLORS
    blues = ["#9DBEE6", "#5B8FD1", C["optimal"], "#1B3F73"]       # shades of the optimal-strategy blue

    p = sol.params
    B = sol.boundary_bps()
    days_left = (p.n_steps - np.arange(p.n_steps + 1)) / p.checks_per_day
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.9))

    ages = sorted(set([1, p.max_age // 2, p.max_age]))   # age 0 always has y = 0
    for i, a in enumerate(ages):
        d = a / p.checks_per_day
        ax[0].plot(days_left, B[:, a], color=blues[i + (len(blues) - len(ages))], lw=2,
                   label=f"Lock age {d:.1f} trading days" + (" (expiring)" if a == p.max_age else ""))
    ax[0].invert_xaxis()
    ax[0].set_xlabel("trading days until due date")
    ax[0].set_ylabel("pay if lock is at least this far\nbelow market (bps)")
    ax[0].set_title(f"Optimal pay boundary ($\\sigma$ = {p.sigma:.1%}, {p.lock_days:g}-day lock)")
    ax[0].grid()
    ax[0].legend()

    locks = sorted({h for h, _ in table})
    sigmas = sorted({s for _, s in table})
    markers = ["o", "s", "^", "D"]
    for i, sg in enumerate(sigmas):
        ax[1].plot(locks, [table[(h, sg)][0] for h in locks], marker=markers[i % 4], ms=6, lw=2,
                   color=blues[i + (len(blues) - len(sigmas))], label=f"Optimal, $\\sigma$ = {sg:.1%}")
        ub = table[(locks[0], sg)][1]
        ax[1].axhline(ub, ls=":", lw=1.2, color=C["lookback"])
        ax[1].annotate(f"best at check times, $\\sigma$ = {sg:.1%}", (locks[-1], ub), xytext=(0, 3),
                       textcoords="offset points", fontsize=8, color="#6E6E6E", ha="right")
    ax[1].set_xlabel("lock window (calendar days)")
    ax[1].set_ylabel("mean saving vs paying on due date (bps)")
    ax[1].set_title("Value of the free lock")
    ax[1].set_xticks(locks)
    ax[1].grid()
    ax[1].legend(loc="lower right")
    fig.tight_layout(w_pad=3)
    fig.savefig(path)
    print(f"\nsaved {path}")


def load_path_csv(path, col="rate"):
    """Historical hook for the backtest: a CSV of rates sampled at your check times,
    one month per call. Returns a (1, N+1) array normalized to the first rate."""
    import csv
    with open(path) as f:
        x = np.array([float(row[col]) for row in csv.DictReader(f)])
    return (x / x[0])[None, :]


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
    import sys
    from contextlib import redirect_stdout
    from datetime import datetime

    RESULTS_TXT = "fx_rate_lock_results.txt"
    with open(RESULTS_TXT, "w") as f, redirect_stdout(_Tee(sys.stdout, f)):
        print(f"fx_rate_lock.py results, run {datetime.now():%Y-%m-%d %H:%M}")
        base = Params()
        sol, _ = report(base)
        table = sensitivity(base)
        checks_sensitivity(base)
        plot(sol, table, base)
        print(f"saved {RESULTS_TXT}")