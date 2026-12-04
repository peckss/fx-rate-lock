# Optimal Timing of a Cancelable FX Rate Lock

**Valuing and exercising the free USD/KRW option embedded in a tuition payment platform**

I pay my college tuition in South Korean won. The payment platform shows me a
fixed US dollar amount; when I initiate a payment, the platform locks the
amount of won I have to pay according to the current USD/KRW exchange rate.
I can cancel and restart for free as often as I like before the due date.
This flexibility is an option: a right to pay at a locked rate that I can
exercise or discard.

This project determines the best strategy for using this option, estimates
its value, tests it on real exchange rate data, and compares it with my own
payment history.

## Summary

**Problem.** Initiating payment locks the USD/KRW rate for 6 calendar days.
Before the lock expires, I must pay or cancel; canceling and re-locking is free.
Re-locking whenever the rate falls is always right, so the only real challenge
is deciding what to do when a lock is about to expire and the rate has risen
since: should you pay at the locked rate, or allow it to expire and wait for
something potentially better? Without this 6-day constraint, the lock option
would resemble a floating-strike lookback option, but the existence of this
constraint makes it an optimal stopping problem, much like exercising an
American option.

**Method.** I modeled USD/KRW as geometric Brownian motion with volatility
estimated from historical data (10.4%), solve for the optimal pay-or-wait
policy via backward dynamic programming (Gauss-Hermite quadrature on a 1 bp
grid), and evaluate it by Monte Carlo against simple strategies. I then
backtested it on real hourly data, re-solving the policy on each month's actual
check schedule with real weekends, calendar-day lock expiry, and volatility
estimated from earlier data.

**Results** (1 bp = 0.01%; savings measured against paying at the due-date price)

| | Result |
|---|---|
| Optimal strategy, simulated | **175 bps per month** on average, 82% of what a lock that never expired would be worth |
| Optimal strategy, real data (32 months) | **95.5 bps per month**, beating the due-date price in 28 of 32 months; consistent with the model's prediction for the same months (z = −1.6) |
| My own decisions (19 months) | **55.6 bps per month**, capturing **91%** of the optimal strategy's savings |
| Lump-sum hedge (Nov 2024) | Paying a full semester before Korea's December 2024 martial law declaration cost **284–305 bps less** than the optimal strategy applied to 4 or 5 monthly installments |
| Event study (13 events) | Martial law weakened the won **4.9% over the next 20 trading days**; currency-policy news moved USD/KRW most on the day (average **−1.9%, z = −5.0**); several events **doubled volatility**, roughly doubling the lock's value |

The simulation results support the optimal strategy's (albeit modest) edge over
simpler rules; the 32 months of real data agree with this finding but constitute
too few data points to confirm it with confidence.

The separate lump-sum result for one semester, where I opted to pay the
semester's tuition in full rather than in monthly installments, came from acting
on my inference about event risk (possible martial law). The model, having no
view on direction, cannot capture this.

**Repository contents**

| File | Purpose |
|---|---|
| `download_usdkrw.py` | Download hourly and daily USD/KRW data from Yahoo Finance |
| `estimate_vol.py` | Estimate volatility (close-to-close and Parkinson) |
| `fx_rate_lock.py` | Solve the optimal policy and evaluate it by simulation |
| `backtest.py` | Backtest every strategy on real payment months |
| `compare_payments.py` | Compare my own payments with the strategies (run on private records) |
| `event_study.py` | Measure USD/KRW moves around political and policy events |
| `plot_style.py` | Shared chart fonts and colors for clarity and consistency|
| `my_payments_public.txt`, `*.png` | Published results and charts (no payment amounts) |

---

## Contents

1. [Platform rules (constraints)](#1-platform-rules-constraints)
2. [Modeling assumptions](#2-modeling-assumptions)
3. [Project steps](#3-project-steps)
4. [Results](#4-results)
5. [Theory and methods](#5-theory-and-methods)
6. [Running the code and changing parameters](#6-running-the-code-and-changing-parameters)
7. [Data sources](#7-data-sources)
8. [Limitations and future work](#8-limitations-and-future-work)
9. [References](#9-references)

---

## 1. Platform rules (constraints)

These are the rules of the payment platform that the model must abide by.

| # | Rule |
|---|---|
| C1 | Tuition is a fixed amount in USD, paid in KRW. |
| C2 | Payment is **due on the 5th of every month**. |
| C3 | Initiating a payment **locks the USD/KRW rate at that moment**. |
| C4 | The lock is valid until **6 calendar days after initiation or the 5th of the month, whichever is sooner**. |
| C5 | Before the lock expires, you must either **pay** at the locked rate or **cancel**. |
| C6 | Canceling and re-initiating is **free and unlimited**; a new lock uses the rate at the moment of re-initiation. |
| C7 | Locking for a month's payment can **start on the 6th of the previous month** (the day after the previous due date). **Exceptions:** for payments due **November 5** and **July 5**, locking starts when term statements are posted, assumed to be **November 1** and **July 1** in this project. |

Two consequences simplify the problem (proved in [§5.1](#51-the-lock-as-an-option)):

- **Re-lock whenever the rate falls below the current lock.** This is always the right move, so the model does it automatically.
- **The "or the 5th, whichever is sooner" cap never binds in the model.** The model ends on the due date, where you pay at your current lock, so any validity past the 5th would never be used anyway.

---

## 2. Modeling assumptions

Assumptions are choices made to keep the model tractable. Each can be relaxed in
future improvements to this project; the parameter name in `fx_rate_lock.py` is
given where one exists.

| # | Assumption | Parameter | Current value |
|---|---|---|---|
| A1 | In the simulation model (Step 4), a payment window is a normal month: the 6th to the 5th, about **21 trading days**. The short November and July windows (C7) are handled exactly in the backtest (Step 5). | `days` | 21 |
| A2 | You check the rate **3 times per trading day** and can only act at a check. The simulation model spaces checks evenly; the backtest uses fixed clock times (A10). | `checks_per_day` | 3 |
| A3 | In the simulation model, the exchange rate only moves on trading days, so a 6-calendar-day lock is converted to **6 × 5/7 ≈ 4.29 trading days**, rounded down to whole checks (**12 checks** at 3/day). Rounding down is conservative. The backtest instead uses the real calendar (A11). | `lock_days` | 6 |
| A4 | USD/KRW follows **geometric Brownian motion** (random log-normal moves) with constant volatility. | `sigma` | 10.4% per year |
| A5 | **No drift**: the model makes no prediction about which way the rate will go. | `mu` | 0 |
| A6 | The platform's quoted rate equals the market rate (**no spread or fees**). | — | — |
| A7 | You **never miss a check before a lock expires**, so what the platform does on expiry (lapse vs. auto-pay) never matters. | — | — |
| A8 | You are **risk-neutral**: the goal is to minimize the *average* KRW paid, not its variability. | — | — |
| A9 | The due date is treated as a trading day with a check on it. | — | — |

Additional assumptions used only in the backtest (`backtest.py`):

| # | Assumption | Setting | Current value |
|---|---|---|---|
| A10 | Checks happen at fixed US Eastern clock times every day, but only when fresh market data exists: a check is skipped if the newest hourly bar is more than 2 hours old. In practice this removes Friday night through Sunday afternoon, holidays and data gaps. | `CHECK_HOURS`, `MAX_STALE_HOURS` | 9am, 3pm, 9pm; 2 h |
| A11 | Locks last 6 × 24 hours on the real clock, so a lock started on Thursday spans a weekend and one started on Monday does not. A lock reaching exactly 6 × 24 hours at a check counts as expired. | `LOCK_DAYS` | 6 |
| A12 | The deadline is 11:59pm Eastern on the 5th; the last check on or before it is the due-date check. | — | — |
| A13 | The rate at a check is the Close of the hourly bar ending at that time. | — | — |
| A14 | Volatility for each month uses daily closes from the 365 days before that month's window opens (no look-ahead). Rate moves between checks are scaled by the hours the FX market is open between them (closed Friday 5pm to Sunday 5pm Eastern). | `VOL_LOOKBACK_DAYS` | 365 |
| A15 | **Due-date price** (the benchmark for "bps saved vs due date"): Yahoo's daily Close for the 5th, or for the last trading day before it if the 5th is a weekend or holiday. Paying at the very last check is not practical, so the day's price is used instead. "Pay on due date" pays this price. Yahoo stamps daily bars at 00:00 or 23:00 UTC depending on daylight saving time; the trading date is the UTC timestamp shifted forward 2 hours. | — | — |

---

## 3. Project steps

| Step | What it does | File |
|---|---|---|---|
| 1 | Frame the problem: recognize the lock as an option and reduce it to one pay-or-wait decision | this README, §5.1 |
| 2 | Download historical USD/KRW data | `download_usdkrw.py` |
| 3 | Estimate real volatility from the data | `estimate_vol.py` |
| 4 | Find the optimal strategy (dynamic programming) and measure its value (Monte Carlo), plus what-if analysis | `fx_rate_lock.py` |
| 5 | Backtest the strategy on real historical months | `backtest.py` |
| 6 | Compare my actual past payments with the optimal strategy | `compare_payments.py` |
| 7 | Event study of political shocks to USD/KRW | `event_study.py` |

### Step 1: Problem

Every month, I can lock a rate, re-lock when it falls, and must eventually pay.

**When a lock is about to expire and the rate has risen since, do I pay at my
locked rate, or do I give it up and keep waiting for something better?**

The answer depends on how far below market the lock is and how much time is left
before the due date.

### Step 2: Data download (`download_usdkrw.py`)

Pulls USD/KRW (Yahoo ticker `KRW=X`) using `yfinance` and saves

- `usdkrw_hourly.csv`: Hourly bars for the last ~730 days (Yahoo's limit for hourly data). Used for the backtest.
- `usdkrw_daily.csv`: Daily bars back to 2003. Used for volatility estimation and the event study.

Timestamps are in US Eastern time. Each bar has Open, High, Low, Close; a
`rate` column (equal to Close) is added for the model's loader.

### Step 3: Volatility estimation (`estimate_vol.py`)

Computes annualized volatility from daily data in two ways (close-to-close and
Parkinson; see [§5.3](#53-estimating-volatility)), over several windows and by
calendar year, lists the largest daily moves for manual checking, and plots
rolling 3-month volatility (`usdkrw_vol.png`). All printed results are also
saved to `usdkrw_vol_results.txt` (timestamped, overwritten on each run).

Results on the downloaded data:

| Window | Close-to-close | Parkinson (High/Low) |
|---|---|---|
| Last 1 year | 10.4% | 10.9% |
| Last 2 years | 10.4% | 11.5% |
| Last 5 years | 10.0% | 10.6% |
| All data | 13.6% | 40.3% |

**Interpretation.** In recent windows, the two methods agree, suggesting the
recent data is clean. The all-data Parkinson value of 40.3% is not plausible
and indicates bad High/Low values in Yahoo's older data, so Parkinson is not
used for older years. The higher all-data close-to-close figure reflects
turbulent periods such as 2008 in the full history. **The model uses 10.4%**,
the close-to-close value for the last 1–2 years.

### Step 4: Optimal strategy and its value (`fx_rate_lock.py`)

Two jobs:

1. **Find the optimal strategy** by backward dynamic programming
   ([§5.4](#54-dynamic-programming-finding-the-optimal-strategy)). The output
   is a table saying, for every check, lock age, and gap between lock and
   market, whether to pay or wait. Summarized as a **pay boundary**: the
   smallest gap at which paying beats waiting.
2. **Measure its value** by Monte Carlo
   ([§5.7](#57-monte-carlo-evaluation)): play the optimal strategy and simple
   benchmark strategies on 100,000 simulated months and compare average costs.

It also runs what-if analyses over lock length, volatility and checks per day,
and saves the chart `fx_rate_lock.png` and a copy of all printed results
in `fx_rate_lock_results.txt` (timestamped, overwritten on each run).

### Step 5: Backtest on real data (`backtest.py`)

Plays the strategy on every payment month fully covered by the hourly data
(payments due April 2024 through November 2026, 32 months, including 6 short
November/July windows):

- Builds each month's real payment window (C7) and check schedule (A10–A13).
- Estimates volatility from the prior year only (A14).
- Solves the optimal strategy by dynamic programming **on that month's actual
  check schedule**, with real weekend gaps and calendar-day lock expiry
  ([§5.8](#58-backtest-methodology)).
- Plays the optimal strategy and the benchmarks on the real rates.
- Simulates the same schedule 20,000 times to get the model's expected saving
  for that month, so real results can be compared with what the model predicts.

Outputs: printed results, `backtest_results.txt`, `backtest_monthly.csv` (one
row per month) and `backtest.png` (monthly savings, cumulative savings by
strategy, and an example month showing locks and payment).

### Step 6: Comparison with my own payments (`compare_payments.py`)

My payment records stay private: the script runs locally and only its summary
results are shared. It reads a CSV with one row per payment initiation,
columns in this order (with optional header row):

| # | Column | Format |
|---|---|---|
| 1 | Initiation date | MM/DD/YY |
| 2 | Initiation time | HH:MM, 24-hour, US Eastern (EST/EDT) |
| 3 | Exchange rate | Yahoo rate at the nearest hour, or a more precise rate for a closer time; 2 decimals, used exactly as entered |
| 4 | Dollar amount paid | USD |
| 5 | Won actually paid | blank for canceled rows (a 0 is also accepted) |
| 6 | Status | `Canceled` or `Paid` |
| 7 | Theoretical won | column 3 × column 4 |

Numbers may include thousands commas (`1,420.63`, `5,680,000`), quoted or not.
Unquoted ones are repaired automatically when the file is read.

Assumptions specific to this step:

- **Due date** is the next 5th on or after the initiation date (initiated
  08/19/25 → due 09/05/25; initiated on a 5th → due that day).
- **Payment time** is 6 days after the paid row's initiation, or the deadline
  if sooner. The price paid is the locked rate (column 3) either way, so this
  only affects timing statistics.
- **Platform spread** is measured as won actually charged (column 5) relative
  to the theoretical amount at the Yahoo rate (column 7).

For each due month covered by the hourly data, the script replays the window
with `backtest.py` (same check times, lock rules and volatility) and reports:
my saving vs the due-date rate, the optimal strategy's and benchmarks' savings,
the share of the optimal strategy's savings I captured, totals in KRW, the
platform spread, my behavior (initiations and cancellations per month, how
early I paid), and the number of times I re-locked at a worse rate while the
previous lock was still valid. It also checks the data: column 3 against the
High–Low range the rate traded in within an hour of the initiation (catching
typos without flagging precise values from closer times; `RATE_CHECK = False`
turns this off), column 7 against column 3 × column 4, missing or duplicate `Paid`
rows, and initiations outside the payment windows.

**I use two different ceilings.** The *best rate at check times* (the no-expiry
bound) is the lowest rate seen at the strategy's 9am/3pm/9pm checks; it is the
right ceiling for comparing strategies, which only act at those times. My own
initiations happened at other times and use more precise rates, so I can beat
it in a month where I caught a dip between checks. The true ceiling for my
payments is the **lowest price traded in the window** (the lowest hourly Low
from the window's opening to the deadline), which nothing I paid can beat
unless there is a data error; the script warns if that happens.

**Lump-sum what if.** In November 2024, I paid the full spring 2025 semester in
one payment instead of 4–5 monthly installments, because martial law had been
hinted at. This was effectively a hedge, locking the whole semester's rate
ahead of an event risk. The script reports that payment separately (it is left
out of the monthly averages) and compares it with paying the same dollars in 4
or 5 equal monthly installments, each paid with the optimal strategy and with
the benchmarks, using the same windows, check times and volatility as the
backtest. It reports total KRW for each plan, the average rate, and how much
cheaper or more expensive the lump sum was. Settings at the top of the script:

| Setting | Meaning | Default |
|---|---|---|
| `LUMP_SUM_DUE` | Due date of the lump-sum payment | `None` (detect automatically) |
| `LUMP_SUM_FACTOR` | Detection: a payment at least this many times the median dollar amount | 2.0 |
| `WHAT_IF_FIRST_DUE` | First installment's due date in the hypothetical plan | 2024-11-05 |
| `WHAT_IF_INSTALLMENTS` | Numbers of equal installments to compare | (4, 5) |

The default plan starts with the November 5 installment, the first payment due
after the spring statement is posted on November 1, and runs monthly from
there (November–February for 4 installments, November–March for 5).

Outputs. My payment records (`tuition_payments.csv`) and the outputs that
contain payment amounts are private and excluded from this repository by
`.gitignore`:

| File | Contents | Published |
|---|---|---|
| `my_payments_public.txt` | Summary with rates, bps, counts and percentages only | Yes |
| `my_payments.png` | Monthly and cumulative savings in bps | Yes |
| `lump_sum_what_if.png` | Exchange rate with lump-sum and installment rates; average rate of each plan, labeled in bps | Yes |
| `my_payments_results.txt` | Full results, including won totals and data warnings | No |
| `my_payments_monthly.csv` | Every number for every month, including amounts | No |

Months before the hourly data begins (February 2024) are listed with spread
and behavior statistics but are not compared with the strategy.

**Going-forward check log.** From now on, each time I look at the platform, I
record: date and time (Eastern), the platform's quoted rate, the market
mid-rate at the same moment (from Google or XE), what I did (nothing, lock,
re-lock, cancel, pay) and a short reason if news drove the decision. This
measures the platform's spread over the market rate (assumption A6), my real
check frequency (A2) and my decisions as they happen rather than reconstructed
later.

### Step 7: Event study (`event_study.py`)

Measures how USD/KRW moved around 13 political and policy events between
November 2024 and March 2026, compared with its normal volatility, and how long
the effects lasted ([§5.9](#59-event-study)). The events fall into five groups:
Korean politics, US trade-policy escalation, US trade-policy de-escalation,
currency and FX policy, and geopolitics. It tests two observations from paying
my tuition: that the dollar strengthens against the won when the US government
makes isolationist statements, and that the won stayed weak for a while after
the martial law declaration. It also links each event to the lock's value:
higher volatility makes waiting more valuable.

Outputs: printed results, `event_study_results.txt`, `event_study_events.csv`
(one row per event), `event_study.png` (cumulative moves around each event, by
group) and `event_study_martial_law.png` (the martial law night, hour by hour).

---

## 4. Results

1 bp (basis point) = 0.01%; 100 bps = 1%.

### 4.1 Backtest on real data (Step 5)

32 payment months, due April 2024 through November 2026. Savings compared with
paying at the due-date price (Yahoo's daily Close for the 5th, A15):

| Strategy | Mean saving | Std. dev. | Months at least as good as due date |
|---|---|---|---|
| Pay immediately | −20.1 bps | 245.1 | 59.4% |
| Pay on due date (benchmark) | 0 | 0 | 100% |
| Keep rolling the lock, pay on due date | 46.5 bps | 44.8 | 84.4% |
| Pay when the first lock expires | 79.0 bps | 169.8 | 81.2% |
| **Optimal pay-or-wait (DP)** | **95.5 bps** | 134.9 | 87.5% |
| Best rate at check times (no-expiry bound) | 145.1 bps | 124.1 | 100% |

**Key findings**

- **The optimal strategy saved about 0.95% per month on real data.** It beat
  the due-date price in 28 of 32 months and captured 66% of the best rate seen at
  its check times (the no-expiry bound) in total.
- **The result is consistent with the model.** For the same 32 months and
  schedules, the model expected 141.4 ± 29.5 bps (1 standard error). The real
  average of 95.5 bps is 1.6 standard errors below that, within normal luck for
  32 months. (Simulated months have no separate daily close, so the model's
  benchmark is the last check on the due date.)
- **Against the simpler "pay when the first lock expires" rule**, the optimal
  strategy did better in 28% of months, tied in 47% and did worse in 25%, for
  an average edge of about 16 bps. With 32 months this edge is not
  statistically distinguishable from zero; the advantage the model predicts is
  modest and needs more data to confirm.
- **Largest loss: payment due May 2025 (−160 bps).** The strategy paid an
  expiring lock, then the won strengthened sharply in early May 2025, one of
  the largest moves in the data. **Largest gain: June 2026 (+579 bps).**
- **Keeping a lock to the end is no longer a sure win.** "Keep rolling, pay on
  due date" was at least as good as the due-date price in only 84% of months,
  because the benchmark is the day's close rather than the last check: on a
  few due dates the rate fell later in the day than the final lock.
- **The won weakened over the period** (about 1,330 to over 1,550 KRW per USD
  at its peak), which is why simply paying immediately was at least as good as
  the due date in 59% of months. The model assumes no drift (A5); a trending
  period favors paying early.
- **Why the model expects less here (141 bps) than in Step 4 (175 bps):** six
  of the 32 months are short November/July windows worth only about 50–85 bps;
  real weekends shorten locks and remove checks; and volatility in 2024 was
  lower (8–9%).

**Short November and July windows.** These windows last only 5 calendar days
(the 1st to the 5th), shorter than the lock, so one lock covers the whole
window. In those months every lock-based strategy reduces to paying the lowest
rate seen at a check, and all of them gave the same result.

![Backtest results](backtest.png)

### 4.2 My payments (Step 6)

19 monthly installments compared with the strategy (payments due June 2024
through November 2026), plus one lump-sum payment analyzed separately.
Payment amounts are not published; full output is in `my_payments_public.txt`.

| | Mean saving vs due-date price |
|---|---|
| **Me (actual decisions)** | **55.6 bps** |
| Optimal pay-or-wait (DP) | 60.9 bps |
| Keep rolling the lock, pay on due date | 34.4 bps |
| Pay when the first lock expires | 25.9 bps |
| Pay immediately | −74.3 bps |
| Best rate at the strategy's check times (no-expiry bound) | 98.3 bps |
| Lowest price traded in the window (ceiling) | 126.6 bps |

**Key findings**

- **My decisions captured 91% of the optimal strategy's savings** and clearly
  beat both simple rules. I did at least as well as the optimal strategy in
  53% of months and at least as well as the due-date price in 84%.
- **Disciplined execution.** About 2 initiations and 1 cancellation per month,
  payment on average 3.4 days before the deadline, and no re-locks at a worse
  rate while a better lock was still valid, the one clear mistake the model
  can count.
- **Improvement over time.** In my first five compared months (June–October
  2024) I averaged about 11 bps against the strategy's 83. From June 2025 on
  (14 months) I averaged about 71 bps against its 53. The cumulative chart shows
  my line closing most of the gap. With samples this small, part of this is
  luck.
- **Beating the check-time bound is possible.** In 6 months I did better than
  the best rate at the strategy's 9am/3pm/9pm checks, because I initiated at
  other times and caught dips between them (February 2026: 253 bps against a
  check-time best of 217 and a ceiling of 276). The comparison therefore
  slightly favors me: the strategy acts only three times a day.
- **Platform charges.** The won actually charged averaged about 238 bps above
  the Yahoo rate (median 248, range 149–298). The platform does not disclose
  how this charge is set, so it is not modeled, but it is several times larger
  than the savings from timing.

![My payments vs the optimal strategy](my_payments.png)

#### Lump-sum what if

In November 2024 I paid the full spring 2025 semester at once, at 1,372.08
KRW per USD, because martial law had been hinted at. Korea's president
declared martial law on December 3, 2024, and the won weakened sharply over
the following weeks. Compared with splitting the same dollars into equal
monthly installments starting November 5:

| Plan | Average rate, optimal strategy | Lump sum cheaper by |
|---|---|---|
| 4 installments (Nov–Feb) | 1,412.14 | **284 bps** |
| 5 installments (Nov–Mar) | 1,415.24 | **305 bps** |

The lump sum also beat the best rate available at the strategy's check times
across the installments (by 197 and 236 bps), something no timing strategy
could do. That is because it was a different kind of decision: a hedge that
locked in the whole semester's exposure ahead of an identified event risk,
rather than better timing within each month.

![Lump sum vs installments](lump_sum_what_if.png)

### 4.3 Event study (Step 7)

13 events, measured on a consistent daily series (the USD/KRW rate at the New
York 5pm close). Positive moves mean the won weakened. *z* is the move divided
by normal volatility over the same number of days; |*z*| above about 2 is
unusual.

| Day 0 | Event | Day 0 | *z* | Days 0–5 | Days 0–20 | *z* (0–20) | Vol after / before |
|---|---|---|---|---|---|---|---|
| 2024-11-06 | Trump wins US election | +1.66% | +3.0 | +1.98% | +2.43% | +1.0 | 1.05× |
| 2024-12-03 | Martial law declared | +0.60% | +1.1 | +1.99% | **+4.91%** | +1.9 | 0.73× |
| 2024-12-16 | Yoon impeached by parliament | +0.19% | +0.3 | +1.20% | +1.67% | +0.6 | 0.93× |
| 2025-04-02 | Liberation Day tariffs | −0.46% | −1.0 | −1.66% | −3.20% | −1.4 | 2.02× |
| 2025-04-04 | Court removes Yoon | +0.55% | +1.1 | −2.23% | −3.70% | −1.7 | 2.33× |
| 2025-04-09 | 90-day tariff pause | **−2.73%** | **−5.7** | −5.01% | −6.14% | −2.8 | 2.19× |
| 2025-05-02 | Taiwan dollar surge | −2.62% | −3.9 | −2.79% | −4.20% | −1.4 | 1.32× |
| 2025-05-14 | US–Korea currency talks reported | −0.61% | −0.8 | −3.02% | −4.41% | −1.2 | 0.92× |
| 2025-06-03 | Lee Jae-myung elected | +0.12% | +0.1 | −0.74% | −1.45% | −0.4 | 0.84× |
| 2025-07-07 | 25% tariff letter to Korea | +0.95% | +1.0 | +1.46% | +1.68% | +0.4 | 0.40× |
| 2025-07-31 | US–Korea trade deal (15%) | −0.05% | −0.1 | −0.66% | −0.28% | −0.1 | 0.57× |
| 2025-12-24 | FX authorities' verbal intervention | **−2.32%** | **−5.4** | −2.70% | −1.02% | −0.5 | 1.03× |
| 2026-03-02 | US–Israel strikes on Iran | +1.01% | +1.8 | +1.53% | **+5.28%** | +2.1 | 1.72× |

By group (average move; *z* combines all events in the group):

| Group | Events | Day 0 | *z* | Days 0–5 | *z* | Days 0–20 | *z* |
|---|---|---|---|---|---|---|---|
| US trade policy: escalation | 3 | +0.72% | +1.8 | +0.60% | +0.6 | +0.30% | +0.2 |
| US trade policy: de-escalation | 2 | −1.39% | −3.1 | −2.84% | −2.6 | −3.21% | −1.5 |
| Korean politics | 4 | +0.36% | +1.2 | +0.06% | +0.1 | +0.36% | +0.2 |
| Currency and FX policy | 3 | −1.85% | −5.0 | −2.84% | −3.1 | −3.21% | −1.9 |
| Geopolitics | 1 | +1.01% | +1.8 | +1.53% | +1.1 | +5.28% | +2.1 |

**Key findings**

- **The won stayed weak after martial law.** Most of the overnight spike had
  faded by the New York close, after martial law was lifted (+0.6% on day 0).
  Over the next 20 trading days, though, the won weakened steadily, by 4.9%, the
  largest sustained move of any Korean political event in the study. The
  impeachment vote added to the pressure. Daily volatility fell afterward
  (0.73×), so this was a gradual repricing of political risk rather than a
  turbulent period. When that risk was resolved by the court's removal ruling in
  April 2025, the won rallied 2.2% over five days, although the tariff pause
  falls in the same window.
- **Isolationist US news usually strengthened the dollar against the won, with
  one big exception.** Trump's election win (+1.66%, *z* = 3.0) and the 25%
  tariff letter (+0.95%) fit the pattern, and the two de-escalation events moved
  the other way (average −1.39%, *z* = −3.1). But the won *strengthened* after
  the Liberation Day tariffs, because the announcement set off a broad sell-off
  in the dollar itself. The direction depends on whether the news hurts Korea's
  outlook or the dollar's credibility more. Across the three escalation events,
  the average day-0 move (+0.72%, *z* = 1.8) is in the expected direction but
  not statistically significant.
- **Currency news moved the won the most on the day.** The Taiwan dollar's
  record surge, the report of US–Korea currency talks and the December 2025
  verbal intervention averaged −1.85% on day 0 (*z* = −5.0). The intervention's
  effect faded: −2.3% on the day but only −1.0% after 20 days.
- **The largest single shock was the 90-day tariff pause** (−2.73% on the day,
  *z* = −5.7, and −6.1% over 20 days).
- **War brought both a weaker won and higher volatility.** After the US–Israel
  strikes on Iran, the won weakened 5.3% over 20 trading days, pushing USD/KRW
  past 1,500 for the first time since 2009, and volatility rose 1.7×.
- **Volatility and the lock's value.** Several events roughly doubled
  volatility: around April 2025 it rose from about 7.7% to 15.6–17.9%, which in
  the simulation model raises the lock's value from about 130 to about 270–310
  bps per month. Martial law did the opposite (8.8% to 6.4%). That is why my
  lump-sum payment paid off: the gain came from the won's *direction* after
  martial law, which the option model, with no view on direction, does not
  capture.
- **Many of the sample's largest days are not tied to these events**, such as
  August–September 2024 and November 2025. Broad dollar moves and global macro
  news drive much of USD/KRW's day-to-day volatility.

**Caveats.** Thirteen events is a small sample, and several event windows
overlap (April 2, 4 and 9, 2025; May 2 and 14, 2025; July 7 and 31, 2025), so
their 20-day moves are not independent. The *z*-scores assume normally
distributed returns, which understates how often large moves happen. Some event
times are approximate (marked in the script); with day 0 defined at the 5pm
close, an error of an hour or two rarely changes the result. Yahoo's hourly
data has no bars from 6am to 9am Eastern on December 3, 2024, exactly when
martial law was declared, so it misses the overnight peak: news reports put
the won's low near 1,442–1,445 per dollar, against about 1,429 in Yahoo's
data.

![Event study](event_study.png)

![Martial law, hour by hour](event_study_martial_law.png)

### 4.4 Simulation model (Step 4)

Simulated under the assumptions in §2, with σ = 10.4%, a 6-calendar-day lock
(12 checks), 3 checks per day and a normal 21-trading-day window.

#### Value of each strategy

Savings compared with paying at the market rate on the due date, 100,000 simulated months:

| Strategy | Mean saving | Std. dev. | Months at least as good as due date |
|---|---|---|---|
| Pay immediately | −7.5 bps | 300.5 | 49.6% |
| Pay on due date (benchmark) | 0 | 0 | 100% |
| Keep rolling the lock, pay on due date | 64.9 bps | 67.8 | 100% |
| Pay when the first lock expires | 136.2 bps | 247.8 | 72.6% |
| **Optimal pay-or-wait (DP)** | **175.0 bps** | 195.3 | 88.2% |
| No-expiry lock (upper limit, not achievable) | 213.0 bps | 174.3 | 100% |

The optimal strategy saves about **1.75% per month on average**, about 82% of
the value of an imaginary lock that never expires. The dynamic programming
calculation independently predicts an expected cost 178.5 bps below the
starting rate; the small difference from 175.0 is expected because the two
numbers are measured against different reference rates (starting rate vs. due
date rate).

#### The pay boundary

Pay an **expiring** lock if it is at least this far below the current market rate:

| Trading days to due date | 20 | 15 | 10 | 5 | 3 | 2 | 1 |
|---|---|---|---|---|---|---|---|
| Cutoff | 178 bps | 160 bps | 136 bps | 96 bps | 71 bps | 55 bps | 35 bps |

Far from the due date, there is time for the rate to fall further, so a larger
gap is needed before paying is worth it. The cutoff falls to zero at the due
date. For locks that are *not* about to expire, the cutoff is much higher
(several hundred bps), because waiting costs nothing while the lock is still
valid.

#### Sensitivity

Mean saving of the optimal strategy (bps) by lock length and volatility
(upper limit with no expiry in brackets):

| Lock length | σ = 8.0% | σ = 10.4% | σ = 14.0% |
|---|---|---|---|
| 2 days | 99 (165) | 128 (213) | 169 (283) |
| 4 days | 123 (165) | 158 (213) | 211 (283) |
| 6 days | 135 (165) | 175 (213) | 232 (283) |
| 8 days | 145 (165) | 187 (213) | 249 (283) |

Mean saving by checks per day (σ = 10.4%, 6-day lock):

| Checks per day | 1 | 2 | 3 | 6 | 12 |
|---|---|---|---|---|---|
| Optimal (bps) | 159 | 169 | 175 | 183 | 187 |

The value rises with volatility and lock length. Checking more often helps,
with diminishing returns beyond a few checks per day.

![Pay boundary and value of the lock](fx_rate_lock.png)

---

## 5. Theory and methods

### 5.1 The lock as an option

Let `S_t` be the market USD/KRW rate (KRW per USD) and `L` your locked rate.

**Re-locking when the rate falls is always optimal.** If `S_t < L`, a new lock
at `S_t` gives a lower rate *and* a fresh 6-day expiry. There is no situation
in which keeping the old lock is better.

**Without expiry, the lock is a floating-strike lookback option.** If locks
never expired, repeated re-locking would mean paying the minimum rate observed
at your checks. The saving relative to paying on the due date `T` would be

```
saving = S_T − min_t S_t
```

which is exactly the payoff of a floating-strike lookback call (Goldman, Sosin
and Gatto, 1979). This is the "no-expiry upper limit" in the results.

**With expiry, it becomes an optimal stopping problem.** Because a lock lasts
only 6 days, a good rate can be lost if the market rises and the lock runs out.
Paying is an irreversible decision taken at a moment of your choosing, like
exercising an American option, which is why it is solved by dynamic
programming.

**What happens on expiry does not matter for an attentive payer.** At the last
check before a lock expires, cancelling and re-locking at `S_t` is at least as
good as letting the lock lapse and re-locking at the next check (you still get
to re-lock lower later), and paying now gives the same amount as an automatic
payment at expiry. So assumption A7 removes the platform's expiry behavior
from the problem.

### 5.2 Exchange rate model

Between consecutive checks, separated by `Δt` years, the log of the rate moves by a normal random amount:

```
ln(S_{t+Δt} / S_t)  ~  Normal( (μ − σ²/2)·Δt ,  σ²·Δt )

Δt = 1 / (252 · checks_per_day)          (252 trading days per year)
```

With σ = 10.4% and 3 checks per day, `Δt = 1/756` and the typical move between
checks is `σ·√Δt ≈ 0.38%`.

This is the standard currency version of the Black-Scholes setting (Garman and
Kohlhagen, 1983). For pricing, the drift would be the interest-rate
differential between KRW and USD; here the question is the payer's actual
expected cost, so μ is the real-world drift, set to zero (assumption A5).

**Why √Δt.** Independent random moves partly cancel, so their variances (not
their sizes) add. Over `n` steps the variance is `n` times larger, so the
typical size is `√n` times larger. The same reasoning gives the annualization
factor `√252` below.

**Why log returns.** They add across periods (`ln(C/A) = ln(B/A) + ln(C/B)`)
and are nearly equal to percentage changes for small moves.

### 5.3 Estimating volatility

**Close-to-close.** With daily closes `C_t`:

```
r_t     = ln(C_t / C_{t−1})                 daily log return
σ_daily = standard deviation of r_t
σ       = σ_daily · √252                    annualized
```

**Parkinson estimator.** Uses each day's High `H_t` and Low `L_t`:

```
σ²_daily = (1 / (4·ln 2)) · mean[ (ln(H_t / L_t))² ]
σ        = √(σ²_daily) · √252
```

The daily range contains information about the path within the day, not just
its endpoints, so under ideal conditions (continuous trading, no drift, no
jumps) it estimates volatility several times more efficiently than
close-to-close. The constant `4·ln 2` makes it unbiased for Brownian motion.
In practice it is very sensitive to bad High/Low data points, which is why it
fails on Yahoo's older data (§3, Step 3). It is used here as a cross-check, not
as the model input. The Garman-Klass estimator (1980) extends the same idea by
also using the Open and Close.

**Choice of window.** Volatility changes over time. The model uses the last
1–2 years to describe current conditions; the by-year and rolling estimates
show how much it varies and motivate the sensitivity analysis.

### 5.4 Dynamic programming: finding the optimal strategy

**State.** At each check `t`, everything relevant is captured by:

```
y = ln(S_t / L) ≥ 0      how far your lock is below market (≈ percent gap)
a ∈ {0, 1, …, A}         lock age in checks;  A = floor(6 · 5/7 · checks_per_day)
```

(`y` is never negative, because you re-lock whenever the market falls below `L`.)

**Normalization.** Under the model, being 1% below market works the same way
whether the rate is 1,300 or 1,500. So values are expressed per unit of the
current rate:

```
V(t, y, a) = (expected KRW paid per USD under optimal play) / S_t
```

and paying now costs `L / S_t = e^{−y}`.

**Terminal condition (due date, t = N).** You must pay:

```
V(N, y, a) = e^{−y}
```

**Recursion (working backward from N−1 to 0).** At each state, compare paying now with the expected value of waiting one more check:

```
V(t, y, a) = min{  e^{−y}  ,  C(t, y, a)  }
               pay now     continue
```

If the lock is still valid at the next check (`a < A`), with `r` the log return to the next check:

```
C(t, y, a) = E[ e^{r} · V(t+1, y', a') ]

    y' = y + r,  a' = a + 1      if y + r ≥ 0   (keep the lock)
    y' = 0,      a' = 0          if y + r < 0   (market fell below lock: re-lock)
```

The factor `e^{r} = S_{t+1} / S_t` converts a value normalized by `S_{t+1}`
back to units of `S_t`.

If the lock expires before the next check (`a = A`), continuing means
cancelling and re-locking at the current rate:

```
C(t, y, A) = V(t, 0, 0)
```

**The pay boundary.** For each check and lock age, the cutoff is the smallest gap at which paying is at least as good as waiting:

```
y*(t, a) = min{ y : e^{−y} ≤ C(t, y, a) }
```

Pay if `y ≥ y*(t, a)`, otherwise wait. Plotting `y*` against time to the due
date gives the boundary chart.

**Why it works.** The value of waiting depends on the best you can do
afterward. Starting at the due date, where there is no choice, every quantity
needed at check `t` has already been computed at check `t+1`. This is
Bellman's principle of optimality.

**Size.** 63 checks × 13 lock ages × 1,201 gap values × 41 possible moves ≈ 40
million simple operations, a few seconds in NumPy.

**Why not Longstaff-Schwartz?** Longstaff-Schwartz least-squares Monte Carlo
learns the continuation value by regression on simulated paths and is the
standard tool when the state has many dimensions. Here the state has only one
continuous variable (`y`) and one small discrete one (`a`) besides time, so
solving exactly on a grid is simpler and more accurate.

### 5.5 Gauss-Hermite quadrature

The expectation in the recursion is over a normally distributed return. Write
`r = m + s·Z` with `Z ~ Normal(0, 1)`, `m = (μ − σ²/2)Δt`, `s = σ√Δt`. Then

```
E[ f(Z) ]  ≈  Σ_{i=1}^{n}  w_i · f(z_i)
```

where the nodes `z_i` and weights `w_i` are those of **probabilists'
Gauss-Hermite quadrature** (`numpy.polynomial.hermite_e.hermegauss`),
normalized so the weights sum to 1. With `n` nodes the formula is exact for any
polynomial `f` of degree up to `2n − 1`, so a few dozen well-chosen points
reproduce the full normal distribution very accurately. The model uses
`n = 41`. Each node is one possible move between checks; most weight sits on
small moves and very little on large ones.

### 5.6 Interpolation on the gap grid

After a move, the new gap `y'` rarely lands exactly on a stored value. `V` is
stored on a grid of **1,201 points from 0 to 12%** (1 bp spacing) and values
between grid points are estimated by **linear interpolation** (`np.interp`).
The highest cutoff found is about 805 bps, well inside the grid.

**Numerical check.** Doubling the grid to 2,401 points and using 61 quadrature
nodes changes the expected cost by about 0.04 bps, so the discretization is
not affecting the results.

### 5.7 Monte Carlo evaluation

The strategy is evaluated on 100,000 simulated months drawn from the model in
§5.2 (fixed random seed for reproducibility). Each strategy is played on the
same paths:

| Strategy | Rule |
|---|---|
| Pay immediately | Pay at the first check. |
| Pay on due date | Pay at the market rate on the due date, no lock. |
| Keep rolling | Never pay early; re-lock on expiry; pay on the due date. |
| Pay when first lock expires | Lock at the start, re-lock when lower, pay when the lock is about to expire. |
| Optimal (DP) | Pay when `y ≥ y*(t, a)`. |
| Best rate at check times (no-expiry bound) | Pay the minimum rate seen at any check: the best a strategy checking at these times could do with perfect hindsight. |

Savings are measured in bps against the due-date market rate. With a standard
deviation of about 195 bps and 100,000 months, the standard error of the
optimal strategy's mean is about `195 / √100,000 ≈ 0.6 bps`.

**Why simulate at all?** Month-to-month results are noisy: a typical month
differs from the average by about 2%. A few years of real data (24–36 months)
can only pin down the average to within several tenths of a percent.
Simulation removes that luck from the estimate and allows what-if analysis
(different lock lengths, volatility, check frequency) that history cannot
provide. The simulation is only as realistic as the model, which is why Step 5
tests the strategy on real data.

**Strategy vs. evaluation.** The optimal strategy is *calculated* by dynamic
programming (§5.4), not chosen by trying strategies on the simulations. The
simulation *measures* it. The optimal strategy beating every benchmark is a
check on the calculation, not how it was selected.

### 5.8 Backtest methodology

**Dynamic programming on the real schedule.** Real months have uneven gaps
between checks (weekends, skipped checks) and locks that expire on the real
clock. The backtest therefore solves the same recursion as §5.4 on each
month's actual check times `τ_0, …, τ_N`, with two changes:

1. **Step size varies.** The variance of the log return from check `k` to `k+1` is

   ```
   v_k = σ²_day · (market-open hours between τ_k and τ_{k+1}) / 24
   ```

   where `σ_day` is the standard deviation of daily log returns over the prior
   365 days. Weekend closure counts as zero time, so a Friday-to-Sunday-night
   gap adds little variance.

2. **Expiry follows the calendar.** A lock started at check `j` is valid at check `m` if

   ```
   τ_m < τ_j + 6 days
   ```

   The lock age `a = k − j` is tracked as before, but whether the lock survives
   to the next check is decided by this calendar test rather than a fixed
   maximum age.

**Due-date benchmark.** Savings are measured against Yahoo's daily Close for
the 5th (or the last trading day before it), not the last check, because
paying at the very last possible moment is not practical (A15). In the
simulated months used for the model expectation, which have no separate daily
close, the last check on the due date stands in for it.

**Sampling.** The rate at a check is the Close of the hourly bar ending at that
time. Using bar Lows would assume you caught every intraday low, which is
look-ahead bias.

**No look-ahead in parameters.** Each month's volatility uses only data from
before its window opens. The strategy is computed from the model and never
tuned to the months it is tested on.

**Model expectation for each month.** The schedule is simulated 20,000 times
under the model, and the optimal strategy is played on each simulation. This
gives the expected saving `m_i` and standard deviation `s_i` for month `i`.
Over `n` months, the real average is compared with

```
expected average = (1/n) Σ m_i
standard error   = √(Σ s_i²) / n
z                = (real average − expected average) / standard error
```

A `|z|` below about 2 means the real result is consistent with the model.

**Validation of the solver.** (1) On an idealized, evenly spaced schedule with
no weekends, the schedule solver gives exactly the same expected cost as the
original solver in `fx_rate_lock.py` (difference 0.0 bps, using the same
expiry convention). (2) For every real month, the solver's predicted expected
cost agrees with the simulation of its own strategy to within 2.3 bps, about
the size of the simulation's random error.

### 5.9 Event study

**Daily series.** Yahoo's daily bars are stamped inconsistently (A15), so the
event study builds its own daily series from the hourly data: the rate at the
New York 5pm close each weekday. Every daily return then covers the same 24
hours.

**Event day.** Day 0 is the first 5pm close at or after the event time (US
Eastern). An event on a weekend, such as the impeachment vote or the strikes on
Iran, has its day 0 on the following Monday.

**Normal volatility.** `σ_pre` is the standard deviation of daily log returns
over 60 trading days ending 6 trading days before day 0, so that neither the
event nor any run-up to it inflates the baseline.

**Measures.** With `r_k` the log return on day `k`:

```
day-0 move                 r_0                        z_0 = r_0 / σ_pre
cumulative move, days 0..K CAR_K = Σ_{k=0..K} r_k     z_K = CAR_K / (σ_pre · √(K+1))
volatility ratio           std(r_1..r_20) / σ_pre
```

USD/KRW has no meaningful drift over a few weeks (A5), so raw returns serve as
abnormal returns. The `√(K+1)` scaling is the same reasoning as in §5.2.

**Groups.** For a group of events, the combined *z* is the sum of the group's
moves divided by the square root of the sum of their variances:

```
z_group = Σ CAR_i / √( Σ σ_pre,i² · (K+1) )
```

This treats the events as independent, which is only approximately true when
their windows overlap.

**Link to the lock's value.** For each event, the lock's value is computed with
the simulation model (§5.4) at the volatility before the event and at the
volatility over the 20 days after it, showing how much an event changes what the
free option is worth.

**Event dates and times** come from news reports: the martial law declaration
(10:27–10:30pm KST, December 3, 2024)
[[Asia Business Daily](https://www.asiae.co.kr/en/article/2024120323201413032)],
the impeachment vote (5pm KST, December 14, 2024)
[[Korea Times](https://www.koreatimes.co.kr/amp/southkorea/politics/20241214/cheers-erupt-heads-hang-in-defeat-as-national-assembly-impeaches-president)],
the court's ruling (11:22am KST, April 4, 2025)
[[Korea.net](https://www.korea.net/NewsFocus/policies/view?articleId=269283)],
the Liberation Day tariffs (April 2, 2025)
[[Korea Herald](https://www.koreaherald.com/article/10457411)],
the 90-day pause (1:18pm ET, April 9, 2025)
[[Yahoo News](https://www.yahoo.com/news/donald-trump-backs-down-trade-173744313.html)],
the Taiwan dollar surge and US–Korea currency talks (May 2025)
[[Asia Business Daily](https://cm.asiae.co.kr/en/article/2025051509445994861)],
the 25% tariff letter (July 7, 2025)
[[Asia Business Daily](https://www.asiae.co.kr/en/article/2025070802274863134)],
the US–Korea trade deal (July 30, 2025)
[[CBS News](https://www.cbsnews.com/news/trump-south-korea-tariff-deal)],
the verbal intervention (about 9:05am KST, December 24, 2025)
[[Asia Business Daily](https://cm.asiae.co.kr/en/article/2025122409293255130)]
and the strikes on Iran (February 28, 2026)
[[Al Jazeera](https://www.aljazeera.com/news/2026/3/28/how-the-us-israel-war-on-iran-unfolded-in-its-first-four-weeks)].

---

## 6. Running the code and changing parameters

```bash
pip install numpy scipy matplotlib pandas yfinance

python3 download_usdkrw.py      # Step 2: saves usdkrw_hourly.csv, usdkrw_daily.csv
python3 estimate_vol.py         # Step 3: volatility estimates,
                                #         usdkrw_vol.png, usdkrw_vol_results.txt
python3 fx_rate_lock.py         # Step 4: strategy, values, sensitivity,
                                #         fx_rate_lock.png, fx_rate_lock_results.txt
python3 backtest.py             # Step 5: real-data backtest, backtest.png,
                                #         backtest_results.txt, backtest_monthly.csv
python3 compare_payments.py tuition_payments.csv
                                # Step 6: my payments vs the strategy (needs backtest.py
                                #         and both data CSVs in the same folder)
python3 event_study.py          # Step 7: event study, event_study.png,
                                #         event_study_martial_law.png,
                                #         event_study_results.txt, event_study_events.csv
```

All charts share one style file, `plot_style.py`, which must be in the same
folder as the scripts. It sets a readable serif font (Charter, falling back to
Georgia, Palatino, Times New Roman and others, whichever is installed) and one
color per quantity across every chart:

| Quantity | Color |
|---|---|
| Me (actual decisions) | purple |
| Optimal pay-or-wait | blue |
| Best rate at check times (no-expiry bound) | gray |
| Keep rolling, pay on due date | dark green |
| Pay immediately | pink |
| Pay when first lock expires | peach |
| Pay on due date | brown |
| Market rate | near-black |

All model settings live in the `Params` class in `fx_rate_lock.py`:

| Parameter | Meaning | Default |
|---|---|---|
| `sigma` | Annualized USD/KRW volatility | 0.104 |
| `mu` | Annualized drift of the rate | 0.0 |
| `days` | Trading days in the payment window (5th to 5th) | 21 |
| `checks_per_day` | Number of rate checks per trading day | 3 |
| `lock_days` | Lock validity in calendar days | 6.0 |
| `y_max`, `n_y` | Gap grid upper bound and number of points | 0.12, 1201 |
| `n_quad` | Number of Gauss-Hermite nodes | 41 |

To change the number of checks per day, either edit the default or pass it in:

```python
from fx_rate_lock import Params, report
report(Params(checks_per_day=6))
```

The lock length in checks and the time step update automatically.

Backtest settings are constants at the top of `backtest.py`: `CHECK_HOURS`
(check times, US Eastern), `LOCK_DAYS`, `EARLY_OPEN` (months whose window opens
on the 1st), `MAX_STALE_HOURS`, `VOL_LOOKBACK_DAYS` and `N_SIM`. To check four
times a day, for example, set `CHECK_HOURS = (8, 12, 17, 22)`.

---

## 7. Data sources

- **Yahoo Finance** via `yfinance`, ticker `KRW=X` (KRW per USD). Hourly data is available for roughly the last 730 days only; daily data goes back further. Unofficial and rate-limited, so data is saved locally.
- **FRED, series DEXKOUS**: the Federal Reserve's daily noon buying rate in New York, back to 1981. A clean alternative for daily data.

The downloaded CSVs are not included in this repository. Run
`python3 download_usdkrw.py` to recreate them. Yahoo's hourly history only
reaches back about 730 days, so a fresh download will cover a later period
than the one used for the results above (hourly data from February 2024).

---

## 8. Limitations and future work

- **Constant volatility and smooth moves.** Real FX rates have calm and turbulent periods and occasional jumps. Possible extensions: a regime-switching or GARCH-type volatility model, or using the empirical distribution of historical returns in place of the normal distribution.
- **Weekends are averaged in the simulation model.** Step 4 treats a 6-calendar-day lock as 4.29 trading days on average. The backtest uses the real calendar; the Step 4 model could be extended the same way.
- **Small real sample.** 32 months pin down the real average saving only to within about ±30 bps (1 standard error). The gap between the optimal strategy and simpler rules cannot yet be confirmed on real data.
- **No-drift assumption.** The won weakened over the backtest period, which favored paying early. Allowing for drift, or testing whether trends persist, is a possible extension.
- **No platform spread.** The platform charged about 238 bps above the Yahoo rate on my payments, but does not disclose how the charge is set, so the model works with market rates only. The charge scales with the rate, so it does not change the ranking of timing strategies, but it is the largest single cost of paying through the platform.
- **Risk neutrality.** The strategy minimizes the average cost. A payer who dislikes variability might pay earlier; a mean-variance objective is a possible extension.
- **Analytical cross-check.** The no-expiry case could be compared with the closed-form lookback formula of Goldman, Sosin and Gatto, with a discrete-monitoring correction (Broadie, Glasserman and Kou).

---

## 9. References

- Bellman, R. (1957). *Dynamic Programming.* Princeton University Press.
- Broadie, M., Glasserman, P. & Kou, S. (1997). "A continuity correction for discrete barrier options." *Mathematical Finance.*
- Garman, M. & Klass, M. (1980). "On the estimation of security price volatilities from historical data." *Journal of Business.*
- Garman, M. & Kohlhagen, S. (1983). "Foreign currency option values." *Journal of International Money and Finance.*
- Goldman, M. B., Sosin, H. B. & Gatto, M. A. (1979). "Path dependent options: 'Buy at the low, sell at the high'." *Journal of Finance.*
- Longstaff, F. & Schwartz, E. (2001). "Valuing American options by simulation: a simple least-squares approach." *Review of Financial Studies.*
- Parkinson, M. (1980). "The extreme value method for estimating the variance of the rate of return." *Journal of Business.*
