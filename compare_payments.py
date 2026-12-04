"""
Compare my actual tuition payments with the optimal strategy (Step 6).

    python3 compare_payments.py my_payments.csv

Runs entirely on your own computer. Needs, in the same folder:
    backtest.py, usdkrw_hourly.csv, usdkrw_daily.csv

Input CSV: one row per payment initiation, columns in this order (a header
row is optional):

    1. Initiation date        MM/DD/YY
    2. Initiation time        HH:MM, 24-hour, US Eastern (EST/EDT)
    3. Exchange rate          e.g. 1420.63: Yahoo rate at the nearest hour, or a more
                              precise rate for a closer time (used exactly as entered)
    4. Dollar amount          USD
    5. Won actually paid      leave blank for canceled rows
    6. Status                 "Canceled" or "Paid"
    7. Theoretical won        column 3 x column 4

Assumptions:
  - Due date = the next 5th on or after the initiation date
    (initiated 08/19/25 -> due 09/05/25; initiated 09/05/25 -> due 09/05/25).
  - A paid payment was completed 6 days after its initiation, or at the
    deadline (11:59pm Eastern on the due date) if that is sooner. The price
    is the locked rate either way, so this only affects timing statistics.
  - The rate you paid is the locked Yahoo rate (column 3). Comparing it with
    the won actually charged (column 5 vs column 7) measures the platform's
    spread and fees.

For each due month covered by the hourly data, the script replays the same
window with backtest.py (same check times, lock rules and volatility) and
compares your result with the optimal strategy and the benchmarks.

Lump-sum what if: a payment covering a whole semester (set LUMP_SUM_DUE, or it is
detected as a payment much larger than usual) is left out of the monthly averages
and compared with paying the same dollars in WHAT_IF_INSTALLMENTS equal monthly
installments starting WHAT_IF_FIRST_DUE, each paid with the optimal strategy and
the benchmarks.

Outputs:
  private (contain payment amounts; keep out of GitHub):
    my_payments_results.txt   full results, including data warnings
    my_payments_monthly.csv   one row per month, every number
  shareable (rates, bps and counts only):
    my_payments_public.txt    summary for the README / GitHub
    my_payments.png           monthly and cumulative savings in bps
    lump_sum_what_if.png      rates and bps (only if there is a lump-sum payment)
"""

import csv
import re
import sys
import numpy as np
import pandas as pd

import backtest as bt

HOURLY_CSV = "usdkrw_hourly.csv"
DAILY_CSV = "usdkrw_daily.csv"
PUBLIC_TXT = "my_payments_public.txt"   # shareable summary: no amounts, times or warnings
COLS = ["init_date", "init_time", "rate_yahoo", "usd", "krw_paid", "status", "krw_theoretical"]
# Typo check on column 3. Column 3 is always used exactly as entered; this only adds a
# warning when a value lies outside the High-Low range traded within RATE_CHECK_WINDOW_HOURS
# of the initiation time (so more precise values from closer times are never flagged).
RATE_CHECK = True               # set to False to switch the check off entirely
RATE_CHECK_WINDOW_HOURS = 1
RATE_CHECK_TOL = 1.0            # KRW of slack beyond that range
RELOCK_TOL = 0.005        # KRW: ignore rate differences smaller than rounding

# Lump-sum "what if": a payment covering a whole semester, compared with splitting it into
# monthly installments paid with each strategy. The lump-sum month is reported separately
# and left out of the monthly averages.
LUMP_SUM_DUE = None             # due date of the lump-sum payment, e.g. "2024-12-05"; None = detect
LUMP_SUM_FACTOR = 2.0           # detection: a payment at least this many times the median dollar amount
WHAT_IF_FIRST_DUE = "2024-11-05"    # first installment's due date in the hypothetical plan
WHAT_IF_INSTALLMENTS = (4, 5)       # numbers of equal monthly installments to compare


# ---------------------------------------------------------------------------
# Reading and cleaning the payment records
# ---------------------------------------------------------------------------

def to_number(s):
    return pd.to_numeric(s.astype(str).str.replace(",", "").str.replace("₩", "").str.replace("$", "").str.strip(),
                         errors="coerce")


def due_date_for(t):
    """Next 5th on or after the initiation date (as a midnight Eastern timestamp)."""
    d = t.tz_convert(bt.TZ).normalize()
    if d.day <= 5:
        return d.replace(day=5)
    return (d + pd.DateOffset(months=1)).replace(day=5)


def window_for(due):
    """(window_open, deadline) for a due date, using the platform rules in backtest.py."""
    if due.month in bt.EARLY_OPEN:
        start = due.replace(day=bt.EARLY_OPEN[due.month])
    else:
        start = (due - pd.DateOffset(months=1)).replace(day=6)
    return start, due + pd.Timedelta(hours=23, minutes=59)


_THOUSANDS_GROUP = re.compile(r"^\d{3}(\.\d*)?$")


def _merge_number_tokens(tokens):
    """Rejoin numbers that an unquoted thousands comma split apart: ['1', '420.63'] -> ['1420.63'].
    A token joins the previous one only if it is exactly 3 digits (optionally with decimals)
    and the previous token is all digits, as in 1,420.63 or 5,680,000."""
    out = []
    for tok in tokens:
        tok = tok.strip()
        if out and out[-1].isdigit() and _THOUSANDS_GROUP.match(tok):
            out[-1] += tok
        else:
            out.append(tok)
    return out


def _repair_row(tokens):
    """Rebuild the 7 columns of a row with unquoted thousands commas, or return None."""
    status_idx = [i for i, t in enumerate(tokens) if t.strip().lower().startswith(("cancel", "paid"))]
    if len(status_idx) != 1:
        return None
    s = status_idx[0]
    middle = _merge_number_tokens(tokens[2:s])        # columns 3, 4, 5
    last = _merge_number_tokens(tokens[s + 1:])       # column 7
    last = [t for t in last if t != ""] or [""]
    if len(middle) != 3 or len(last) != 1:
        return None
    return tokens[:2] + middle + [tokens[s]] + last


def read_rows(path, warnings):
    """Read the CSV, tolerating unquoted commas inside numbers (e.g. 1,420.63)."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.reader(f) if any(c.strip() for c in r)]
    fixed, repaired = [], 0
    for n, r in enumerate(rows, start=1):
        while len(r) > 7 and r[-1].strip() == "":
            r = r[:-1]                                # trailing empty cells from spreadsheets
        if len(r) == 7:
            fixed.append(r)
            continue
        rr = _repair_row(r) if len(r) > 7 else None
        if rr is None:
            raise SystemExit(f"Line {n} of the file has {len(r)} fields and could not be repaired:\n  {','.join(r)}\n"
                             "Check for stray commas, or save the file from Excel/Google Sheets as CSV, "
                             "which puts quotes around numbers that contain commas.")
        fixed.append(rr)
        repaired += 1
    if repaired:
        warnings.append(f"{repaired} line(s) had unquoted commas inside numbers (e.g. 1,420.63) and were "
                        "repaired automatically; no action needed")
    return pd.DataFrame(fixed, dtype=str)


def read_payments(path, warnings):
    raw = read_rows(path, warnings)
    if pd.isna(pd.to_datetime(raw.iloc[0, 0].strip(), format="%m/%d/%y", errors="coerce")):
        raw = raw.iloc[1:]                                   # header row
    if raw.shape[1] < 7:
        raise SystemExit(f"Expected 7 columns, found {raw.shape[1]}. See the column list at the top of this script.")
    df = raw.iloc[:, :7].copy()
    df.columns = COLS
    df = df[df.init_date.str.strip() != ""].reset_index(drop=True)
    df["row"] = df.index + 1

    t = pd.to_datetime(df.init_date.str.strip() + " " + df.init_time.str.strip(),
                       format="%m/%d/%y %H:%M", errors="coerce")
    for r in df.row[t.isna()]:
        warnings.append(f"row {r}: could not read date/time, row skipped")
    df["init"] = t.dt.tz_localize(bt.TZ, ambiguous=True, nonexistent="shift_forward")
    for c in ["rate_yahoo", "usd", "krw_paid", "krw_theoretical"]:
        df[c] = to_number(df[c])

    s = df.status.str.strip().str.lower()
    df["status"] = np.where(s.str.startswith("cancel"), "canceled", np.where(s.str.startswith("paid"), "paid", "unknown"))
    for r in df.row[df.status == "unknown"]:
        warnings.append(f"row {r}: status is neither 'Canceled' nor 'Paid', row skipped")
    df.loc[df.status == "canceled", "krw_paid"] = np.nan          # blank or 0 both mean "not paid"

    df = df[df.init.notna() & (df.status != "unknown") & df.rate_yahoo.notna()].copy()
    calc = df.rate_yahoo * df.usd
    df["krw_theoretical"] = df.krw_theoretical.fillna(calc)
    bad = (df.krw_theoretical - calc).abs() > 0.01 * calc.abs().clip(lower=1)
    for r in df.row[bad]:
        warnings.append(f"row {r}: column 7 is not column 3 x column 4 (using the file's value)")
    for r in df.row[(df.status == "paid") & df.krw_paid.isna()]:
        warnings.append(f"row {r}: paid row has no won amount; spread not measured for this payment")

    df["due"] = df.init.apply(due_date_for)
    win = df.due.apply(window_for)
    df["window_open"] = [w[0] for w in win]
    df["deadline"] = [w[1] for w in win]
    outside = df.init < df.window_open
    for _, r in df[outside].iterrows():
        warnings.append(f"row {r.row}: initiated {r.init:%m/%d/%y %H:%M}, before the window for the "
                        f"{r.due:%m/%d/%y} payment opens ({r.window_open:%m/%d}). Kept, but check this row.")
    return df.sort_values("init").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Month-by-month comparison
# ---------------------------------------------------------------------------

def hourly_rate_at(hourly, t):
    """Close of the hourly bar ending at the hour nearest t."""
    target = t.round("h")
    ends = hourly.index + pd.Timedelta(hours=1)
    i = ends.searchsorted(target, side="right") - 1
    if i < 0 or target - ends[i] > pd.Timedelta(hours=bt.MAX_STALE_HOURS):
        return np.nan
    return hourly["Close"].iloc[i]


def hourly_range(hourly, t):
    """Lowest Low and highest High of the hourly bars overlapping t ± RATE_CHECK_WINDOW.
    Any rate genuinely quoted near time t should fall inside this range."""
    w = pd.Timedelta(hours=RATE_CHECK_WINDOW_HOURS)
    bars = hourly[(hourly.index > t - w - pd.Timedelta(hours=1)) & (hourly.index < t + w)]
    if bars.empty:
        return None
    return bars["Low"].min(), bars["High"].max()


def lock_behavior(rows):
    """Count re-locks at a worse rate while the previous lock was still valid."""
    lock_rate, lock_time, worse = None, None, 0
    for _, r in rows.iterrows():
        if lock_rate is not None and r.init < lock_time + pd.Timedelta(days=bt.LOCK_DAYS) \
                and r.rate_yahoo > lock_rate + RELOCK_TOL:
            worse += 1
        lock_rate, lock_time = r.rate_yahoo, r.init
    return worse


def strategy_rates(hourly, daily, due):
    """Replay one payment window with backtest.py. Returns the due-date rate, schedule facts
    and the rate each strategy would have paid, or None if the hourly data does not cover it."""
    start, deadline = window_for(due)
    if not (hourly.index[0] <= start and hourly.index[-1] >= deadline):
        return None
    times, S = bt.check_schedule(hourly, start, deadline)
    if len(times) < 2:
        return None
    sd = bt.daily_vol(daily, start)
    hours = np.array([bt.market_open_hours(times[k], times[k + 1]) for k in range(len(times) - 1)])
    sol = bt.ScheduleSolution(times, sd**2 * hours / 24.0)
    due_price, due_day = bt.due_date_price(daily, due)      # Yahoo daily Close for the 5th
    out = {"checks": len(times), "sigma_ann": sd * np.sqrt(252), "due_rate": due_price,
           "due_price_date": due_day}
    for rule in bt.RULES:
        out[f"rate_{rule}"] = due_price if rule == "due" else bt.run(S, sol, rule)[0]
    # true ceiling for my own payments: the lowest price traded at any time in the window
    in_window = hourly[(hourly.index >= start) & (hourly.index < deadline)]
    out["rate_window_low"] = float(in_window["Low"].min())
    return out


def compare(payments, hourly, daily, warnings):
    out = []
    for due, rows in payments.groupby("due", sort=True):
        start, deadline = window_for(due)
        paid = rows[rows.status == "paid"]
        if paid.empty:
            warnings.append(f"due {due:%m/%d/%y}: no 'Paid' row, month skipped")
            continue
        if len(paid) > 1:
            warnings.append(f"due {due:%m/%d/%y}: {len(paid)} 'Paid' rows, using the last one")
        p = paid.iloc[-1]
        later = rows[rows.init > p.init]
        if len(later):
            warnings.append(f"due {due:%m/%d/%y}: {len(later)} initiation(s) after the paid one, ignored for the lock history")
        hist = rows[(rows.init <= p.init) & (rows.init >= start)]     # out-of-window rows were warned about
        pay_time = min(p.init + pd.Timedelta(days=bt.LOCK_DAYS), deadline)

        row = {
            "due": due.date(), "initiations": len(hist), "cancels": int((hist.status == "canceled").sum()),
            "relocked_worse_while_valid": lock_behavior(hist),
            "paid_initiated": p.init.strftime("%Y-%m-%d %H:%M"), "est_paid_time": pay_time.strftime("%Y-%m-%d %H:%M"),
            "days_before_due_paid": (deadline - pay_time).total_seconds() / 86400,
            "usd": p.usd, "my_rate": p.rate_yahoo, "krw_paid": p.krw_paid, "krw_theoretical": p.krw_theoretical,
            "effective_rate": p.krw_paid / p.usd if p.usd else np.nan,
            "spread_bps": 1e4 * (p.krw_paid / p.krw_theoretical - 1) if pd.notna(p.krw_paid) else np.nan,
            "covered": False,
        }

        rng_ = hourly_range(hourly, p.init) if RATE_CHECK else None
        if rng_ and not (rng_[0] - RATE_CHECK_TOL <= p.rate_yahoo <= rng_[1] + RATE_CHECK_TOL):
            warnings.append(f"row {p.row}: column 3 ({p.rate_yahoo:.2f}) is outside the range the rate traded in "
                            f"within {RATE_CHECK_WINDOW_HOURS}h of {p.init:%m/%d/%y %H:%M} "
                            f"({rng_[0]:.2f} to {rng_[1]:.2f}); possible typo. Column 3 is still used as entered.")

        sr = strategy_rates(hourly, daily, due)
        if sr:
            row.update(sr, covered=True, bps_me=bt.bps_vs_due(p.rate_yahoo, sr["due_rate"]))
            for rule in bt.RULES:
                row[f"bps_{rule}"] = bt.bps_vs_due(sr[f"rate_{rule}"], sr["due_rate"])
            row["bps_window_low"] = bt.bps_vs_due(sr["rate_window_low"], sr["due_rate"])
            if p.rate_yahoo < sr["rate_window_low"] - RATE_CHECK_TOL:
                warnings.append(f"due {due:%m/%d/%y}: my rate {p.rate_yahoo:.2f} is below the lowest price traded "
                                f"in the window ({sr['rate_window_low']:.2f}); check row {p.row}")
        out.append(row)
    df = pd.DataFrame(out)
    df["lump"] = find_lump(df, warnings)
    return df


def find_lump(df, warnings):
    """Boolean mask of lump-sum months: the configured due date, or detected by dollar amount."""
    if df.empty:
        return pd.Series(dtype=bool)
    if LUMP_SUM_DUE:
        mask = pd.to_datetime(df.due) == pd.Timestamp(LUMP_SUM_DUE)
        if not mask.any():
            warnings.append(f"LUMP_SUM_DUE = {LUMP_SUM_DUE} matches no payment month; what-if skipped")
        return mask
    return df.usd >= LUMP_SUM_FACTOR * df.usd.median()


def what_if(df, hourly, daily):
    """Compare each lump-sum payment with paying the same dollars in equal monthly installments."""
    results = []
    first = pd.Timestamp(WHAT_IF_FIRST_DUE).tz_localize(bt.TZ)
    for _, L in df[df.lump].iterrows():
        res = {"due": L.due, "usd": L.usd, "my_rate": L.my_rate, "krw_yahoo": L.my_rate * L.usd,
               "krw_paid": L.krw_paid, "plans": {}}
        for n in WHAT_IF_INSTALLMENTS:
            dues = [first + pd.DateOffset(months=k) for k in range(n)]
            legs = [(d, strategy_rates(hourly, daily, d)) for d in dues]
            missing = [d for d, sr in legs if sr is None]
            if missing:
                res["plans"][n] = {"missing": [d.date() for d in missing]}
                continue
            per = L.usd / n
            totals = {rule: sum(per * sr[f"rate_{rule}"] for _, sr in legs) for rule in bt.RULES}
            res["plans"][n] = {"dues": [d.date() for d in dues], "legs": [sr for _, sr in legs], "totals": totals}
        results.append(res)
    return results


def report_what_if(results, public=False):
    """public=True leaves out dollar and won amounts (rates and bps only)."""
    if not results:
        return
    print("\n" + "=" * 78)
    print("LUMP-SUM WHAT IF: actual lump sum vs equal monthly installments")
    print("(Yahoo rates, before platform spread; positive difference = the lump sum was cheaper)")
    for res in results:
        if public:
            print(f"\nLump sum due {res['due']}: paid at {res['my_rate']:,.2f} KRW per USD")
        else:
            print(f"\nLump sum due {res['due']}: ${res['usd']:,.2f} at {res['my_rate']:,.2f} "
                  f"= {res['krw_yahoo']:,.0f} KRW at the Yahoo rate"
                  + (f" ({res['krw_paid']:,.0f} KRW actually charged)" if pd.notna(res['krw_paid']) else ""))
        for n, plan in res["plans"].items():
            if "missing" in plan:
                print(f"\n  {n} installments: not computed, hourly data does not cover due date(s) {plan['missing']}")
                continue
            size = "equal installments" if public else f"installments of ${res['usd'] / n:,.2f}"
            print(f"\n  {n} {size}, due " + ", ".join(str(d) for d in plan["dues"]))
            if public:
                print(f"    {'strategy for each installment':44s} {'avg rate':>9s} {'lump cheaper by (bps)':>22s}")
            else:
                print(f"    {'strategy for each installment':44s} {'total KRW':>14s} {'avg rate':>9s} "
                      f"{'lump cheaper by':>16s} {'bps':>7s}")
            for rule in ["optimal", "expiry", "roll", "start", "due", "lookback"]:
                tot = plan["totals"][rule]
                diff = tot - res["krw_yahoo"]
                if public:
                    print(f"    {bt.LABELS[rule]:44s} {tot / res['usd']:9.2f} {1e4 * diff / tot:22.1f}")
                else:
                    print(f"    {bt.LABELS[rule]:44s} {tot:14,.0f} {tot / res['usd']:9.2f} {diff:16,.0f} "
                          f"{1e4 * diff / tot:7.1f}")
            print("    Installment detail (optimal strategy): " + "; ".join(
                f"{d:%b %d} {sr['rate_optimal']:,.2f}" for d, sr in zip(plan["dues"], plan["legs"])))


def report_public(df):
    """Shareable summary: rates, bps, counts and percentages only. No dollar or won
    amounts, no payment times, no data warnings."""
    cov = df[df.covered & ~df.lump]
    print(f"Payment months analyzed: {len(df)}"
          + (f" (lump-sum month reported separately: {', '.join(str(d) for d in df.loc[df.lump, 'due'])})"
             if df.lump.any() else ""))
    print(f"Monthly installments compared with the strategy: {len(cov)}"
          + (f" (payments due {cov.due.iloc[0]} to {cov.due.iloc[-1]})" if len(cov) else ""))
    print(f"Strategy settings: checks at {bt.CHECK_HOURS} US Eastern, {bt.LOCK_DAYS}-day lock")
    print("Payment amounts are not included in this report.\n")

    if len(cov):
        print("Average saving vs paying at the due-date price (Yahoo rates, before platform spread)")
        print(f"  {'':43s} {'mean bps':>9s}")
        print(f"  {'Me (actual decisions)':43s} {cov.bps_me.mean():9.1f}")
        for rule in ["optimal", "expiry", "roll", "start", "lookback"]:
            print(f"  {bt.LABELS[rule]:43s} {cov[f'bps_{rule}'].mean():9.1f}")
        print(f"  {'Lowest price traded in window (ceiling)':43s} {cov.bps_window_low.mean():9.1f}")

        tot_opt = cov.bps_optimal.sum()
        if tot_opt > 0:
            print(f"\nShare of the optimal strategy's savings I captured: {cov.bps_me.sum() / tot_opt:.0%}")
        print(f"Share of the lowest price traded in the window I captured: "
              f"{cov.bps_me.sum() / cov.bps_window_low.sum():.0%}")
        print(f"Months I did at least as well as the optimal strategy: {np.mean(cov.bps_me >= cov.bps_optimal - 1e-6):.0%}")
        print(f"Months I did at least as well as paying on the due date: {np.mean(cov.bps_me >= -1e-6):.0%}")
        print(f"Months I beat the best rate at the strategy's check times: {int((cov.bps_me > cov.bps_lookback + 1e-6).sum())}")

    sp = df.spread_bps.dropna()
    if len(sp):
        print(f"\nPlatform spread/fees over the Yahoo rate, {len(sp)} payments: mean {sp.mean():.1f} bps, "
              f"median {sp.median():.1f}, range {sp.min():.1f} to {sp.max():.1f}")
    print(f"\nBehavior: {df.initiations.mean():.1f} initiations and {df.cancels.mean():.1f} cancellations per month on "
          f"average; paid {df.days_before_due_paid.mean():.1f} days before the deadline on average")
    print(f"Re-locks at a worse rate while the previous lock was still valid: {int(df.relocked_worse_while_valid.sum())}")

    if len(cov):
        print("\nMonth by month (bps saved vs due-date price)")
        print(f"  {'due':10s} {'my rate':>8s} {'due rate':>8s} {'me':>7s} {'optimal':>8s} {'expiry':>7s} "
              f"{'chk best':>8s} {'lowest':>7s}")
        for _, r in cov.iterrows():
            print(f"  {str(r.due):10s} {r.my_rate:8.2f} {r.due_rate:8.1f} {r.bps_me:7.1f} {r.bps_optimal:8.1f} "
                  f"{r.bps_expiry:7.1f} {r.bps_lookback:8.1f} {r.bps_window_low:7.1f}")


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def report(df, warnings):
    print(f"Payment months in file: {len(df)}")
    if df.lump.any():
        print(f"Lump-sum month(s), reported separately in the what-if section and left out of the "
              f"monthly averages below: {', '.join(str(d) for d in df.loc[df.lump, 'due'])}")
    cov = df[df.covered & ~df.lump]
    print(f"Monthly installments covered by the hourly data (compared with the strategy): {len(cov)}")
    if (~df.covered).any():
        missing = ", ".join(str(d) for d in df.loc[~df.covered, "due"])
        print(f"  Not covered (hourly data starts later): {missing}")
    print(f"Strategy settings from backtest.py: checks at {bt.CHECK_HOURS} ET, lock {bt.LOCK_DAYS} days\n")

    if len(cov):
        print("Average saving vs paying at the due-date rate (Yahoo rates, before platform spread)")
        print(f"  {'':43s} {'mean bps':>9s} {'total KRW':>14s}")
        me_krw = ((cov.due_rate - cov.my_rate) * cov.usd).sum()
        print(f"  {'Me (actual decisions)':43s} {cov.bps_me.mean():9.1f} {me_krw:14,.0f}")
        for rule in ["optimal", "expiry", "roll", "start", "lookback"]:
            krw = ((cov.due_rate - cov[f"rate_{rule}"]) * cov.usd).sum()
            print(f"  {bt.LABELS[rule]:43s} {cov[f'bps_{rule}'].mean():9.1f} {krw:14,.0f}")
        krw = ((cov.due_rate - cov.rate_window_low) * cov.usd).sum()
        print(f"  {'Lowest price traded in window (ceiling)':43s} {cov.bps_window_low.mean():9.1f} {krw:14,.0f}")

        tot_opt = cov.bps_optimal.sum()
        print(f"\nShare of the optimal strategy's savings I captured: "
              f"{cov.bps_me.sum() / tot_opt:.0%}" if tot_opt > 0 else "\nOptimal strategy had no net savings in these months.")
        print(f"Share of the best rate at check times I captured: {cov.bps_me.sum() / cov.bps_lookback.sum():.0%}"
              f"  (can exceed 100%: I could initiate between the strategy's check times)")
        print(f"Share of the lowest price traded in the window I captured: "
              f"{cov.bps_me.sum() / cov.bps_window_low.sum():.0%}")
        print(f"Months I beat the best rate at check times: {int((cov.bps_me > cov.bps_lookback + 1e-6).sum())}")
        print(f"Months I did at least as well as the optimal strategy: {np.mean(cov.bps_me >= cov.bps_optimal - 1e-6):.0%}")
        print(f"Months I did at least as well as paying on the due date: {np.mean(cov.bps_me >= -1e-6):.0%}")

    sp = df.spread_bps.dropna()
    if len(sp):
        print(f"\nPlatform spread/fees (won charged vs column 7), {len(sp)} payments: "
              f"mean {sp.mean():.1f} bps, median {sp.median():.1f}, range {sp.min():.1f} to {sp.max():.1f}")
        extra = (df.krw_paid - df.krw_theoretical).sum()
        print(f"  Total won paid above the Yahoo rate: {extra:,.0f} KRW")

    print(f"\nBehavior: {df.initiations.mean():.1f} initiations and {df.cancels.mean():.1f} cancellations per month on average; "
          f"paid {df.days_before_due_paid.mean():.1f} days before the deadline on average")
    print(f"Re-locks at a worse rate while the previous lock was still valid: {int(df.relocked_worse_while_valid.sum())} "
          f"(the model never does this; each one gave up a better lock that was still usable)")

    print("\nMonth by month (bps saved vs due-date rate)")
    print(f"  {'due':10s} {'init':>4s} {'canc':>4s} {'my rate':>8s} {'due rate':>8s} {'me':>7s} {'optimal':>8s} "
          f"{'expiry':>7s} {'chk best':>8s} {'lowest':>7s} {'spread':>7s}")
    for _, r in df.iterrows():
        if r.covered:
            nums = (f"{r.due_rate:8.1f} {r.bps_me:7.1f} {r.bps_optimal:8.1f} {r.bps_expiry:7.1f} "
                    f"{r.bps_lookback:8.1f} {r.bps_window_low:7.1f}")
        else:
            nums = f"{'—':>8s} {'—':>7s} {'—':>8s} {'—':>7s} {'—':>8s} {'—':>7s}"
        sp_txt = f"{r.spread_bps:7.1f}" if pd.notna(r.spread_bps) else f"{'—':>7s}"
        tag = "  * lump sum" if r.lump else ""
        print(f"  {str(r.due):10s} {r.initiations:4d} {r.cancels:4d} {r.my_rate:8.2f} {nums} {sp_txt}{tag}")

    if warnings:
        print("\nData warnings (row numbers count data rows only, not a header row)")
        for w in warnings:
            print(f"  - {w}")


def plot(df, path="my_payments.png"):
    cov = df[df.covered & ~df.lump].reset_index(drop=True)
    if cov.empty:
        return
    import plot_style
    plt = plot_style.apply()
    C = plot_style.COLORS

    x = np.arange(len(cov))
    labels = [d.strftime("%b %y") for d in pd.to_datetime(cov.due)]
    fig, ax = plt.subplots(2, 1, figsize=(12, 8.5))
    ax[0].bar(x - 0.27, cov.bps_me, 0.27, color=C["me"], label="Me")
    ax[0].bar(x, cov.bps_optimal, 0.27, color=C["optimal"], label=bt.LABELS["optimal"])
    ax[0].bar(x + 0.27, cov.bps_lookback, 0.27, color=C["lookback"], alpha=0.75, label=bt.LABELS["lookback"])
    ax[0].plot(x, cov.bps_window_low, "_", color=C["market"], ms=10, mew=1.4,
               label="Lowest price traded in window (ceiling)")
    ax[0].axhline(0, color="#777777", lw=0.8)
    ax[0].set_xticks(x, labels, rotation=60)
    ax[0].set_ylabel("bps saved vs due-date price")
    ax[0].set_title("My payments vs the optimal strategy")
    ax[0].legend()
    ax[0].grid(axis="y")

    ax[1].plot(x, cov.bps_me.cumsum(), color=C["me"], lw=2.6, label="Me")
    for rule in ["optimal", "expiry", "roll"]:
        ax[1].plot(x, cov[f"bps_{rule}"].cumsum(), color=C[rule], lw=1.7, label=bt.LABELS[rule])
    ax[1].axhline(0, color="#777777", lw=0.8)
    ax[1].set_xticks(x, labels, rotation=60)
    ax[1].set_ylabel("cumulative bps saved")
    ax[1].set_title("Cumulative savings")
    ax[1].legend()
    ax[1].grid()
    fig.tight_layout(h_pad=2.5)
    fig.savefig(path)
    print(f"\nsaved {path}")


def plot_what_if(results, daily, path="lump_sum_what_if.png"):
    plans = [(res, n, p) for res in results for n, p in res["plans"].items() if "totals" in p]
    if not plans:
        return
    import plot_style
    import matplotlib.dates as mdates
    plt = plot_style.apply()
    C = plot_style.COLORS

    res = results[0]
    fig, ax = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={"width_ratios": [1.1, 1]})

    # Left: exchange rate over the period, the lump-sum rate and each installment's optimal rate
    all_dues = sorted({d for _, _, p in plans for d in p["dues"]})
    lo = pd.Timestamp(window_for(pd.Timestamp(all_dues[0]).tz_localize(bt.TZ))[0]) - pd.Timedelta(days=10)
    hi = pd.Timestamp(all_dues[-1]).tz_localize(bt.TZ) + pd.Timedelta(days=10)
    c = daily["Close"][(daily.index >= lo) & (daily.index <= hi)]
    ax[0].plot(c.index, c.values, lw=1.2, color=C["market"], label="USD/KRW (daily close)")
    ax[0].axhline(res["my_rate"], color=C["me"], lw=2, label=f"My lump-sum rate {res['my_rate']:,.2f}")
    for i, (_, n, p) in enumerate(plans):
        ds = [pd.Timestamp(d).tz_localize(bt.TZ) for d in p["dues"]]
        ax[0].plot(ds, [sr["rate_optimal"] for sr in p["legs"]], ["o", "s", "^", "D"][i % 4],
                   ms=13 - 5 * (i % 2), mfc="none" if i % 2 == 0 else C["optimal"], mec=C["optimal"], mew=1.6,
                   label=f"{n} installments: rate paid (optimal)")
    ax[0].axvline(pd.Timestamp("2024-12-03 09:00", tz=bt.TZ), color="#555555", ls=":", lw=1,
                  label="Martial law declared (Dec 3, 2024)")
    ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %y", tz=bt.TZ))
    ax[0].set_ylabel("KRW per USD")
    ax[0].set_title("Lump sum vs installment rates")
    ax[0].legend()
    ax[0].grid()

    # Right: average rate per dollar for the lump sum vs each plan (no amounts, safe to publish)
    names = {"optimal": "optimal", "due": "pay on due date", "lookback": "best at check times"}
    labels, vals, colors = ["Actual lump sum"], [res["my_rate"]], [C["me"]]
    for _, n, p in plans:
        for rule in ["optimal", "due", "lookback"]:
            labels.append(f"{n} installments, {names[rule]}")
            vals.append(p["totals"][rule] / res["usd"])
            colors.append(C[rule])
    y = np.arange(len(vals))
    ax[1].barh(y, vals, color=colors, height=0.7)
    ax[1].set_yticks(y, labels)
    ax[1].invert_yaxis()
    span = max(vals) - min(vals)
    ax[1].set_xlim(min(vals) - span, max(vals) + 0.6 * span)
    for yi, v in zip(y, vals):
        ax[1].text(v, yi, f"  {1e4 * (v - res['my_rate']) / v:+.0f} bps", va="center", fontsize=9)
    ax[1].set_xlabel("average rate paid, KRW per USD (Yahoo rates)\nlabels: how much more than the lump sum")
    ax[1].set_title("Average rate paid")
    ax[1].grid(axis="x")
    fig.tight_layout(w_pad=3)
    fig.savefig(path)
    print(f"saved {path}")


if __name__ == "__main__":
    from contextlib import redirect_stdout
    from datetime import datetime

    if len(sys.argv) < 2:
        raise SystemExit("usage: python3 compare_payments.py my_payments.csv")
    warnings = []
    with open("my_payments_results.txt", "w") as f, redirect_stdout(bt._Tee(sys.stdout, f)):
        print(f"compare_payments.py results, run {datetime.now():%Y-%m-%d %H:%M}\n")
        payments = read_payments(sys.argv[1], warnings)
        hourly, daily = bt.load_csv(HOURLY_CSV), bt.load_csv(DAILY_CSV)
        df = compare(payments, hourly, daily, warnings)
        report(df, warnings)
        wi = what_if(df, hourly, daily)
        report_what_if(wi)
        df.to_csv("my_payments_monthly.csv", index=False)
        plot(df)
        plot_what_if(wi, daily)
        with open(PUBLIC_TXT, "w") as pub, redirect_stdout(pub):
            print(f"compare_payments.py public summary, run {datetime.now():%Y-%m-%d}\n")
            report_public(df)
            report_what_if(wi, public=True)
        print("saved my_payments_monthly.csv   (private: contains payment amounts)")
        print("saved my_payments_results.txt   (private: contains amounts and data warnings)")
        print(f"saved {PUBLIC_TXT}  (shareable: rates, bps and counts only)")