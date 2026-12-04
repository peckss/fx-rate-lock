"""
Shared chart style for the project: serif fonts and one color per quantity, so the
same strategy looks the same in every chart.

Used by fx_rate_lock.py, estimate_vol.py, backtest.py and compare_payments.py.
Keep this file in the same folder as those scripts.
"""

import logging

# One color per quantity, used in every chart
COLORS = {
    "me": "#8E6BBF",          # my actual decisions: medium purple
    "lookback": "#9E9E9E",    # no-expiry upper bound: gray
    "optimal": "#2F6DB5",     # optimal pay-or-wait: blue
    "roll": "#2E6B30",        # keep rolling, pay on due date: dark green
    "start": "#E377A6",       # pay immediately: pink
    "expiry": "#F4A582",      # pay when first lock expires: peach
    "due": "#8C6D46",         # pay on the due date (benchmark): brown
    "market": "#333333",      # market exchange rate
    "model": "#222222",       # model expectation
}

# Readable serif fonts, in order of preference; the first one installed is used.
# Charter ships with macOS, Georgia with Windows and macOS.
SERIF = ["Charter", "Bitstream Charter", "Georgia", "Palatino", "Palatino Linotype",
         "Book Antiqua", "Times New Roman", "Liberation Serif", "DejaVu Serif"]


def apply():
    """Set up matplotlib with the project style and return pyplot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # quiet "font not found"
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": SERIF,
        "mathtext.fontset": "dejavuserif",     # Greek letters and symbols in $...$
        "font.size": 10,
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#DDDDDD",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#555555",
        "axes.linewidth": 0.8,
        "axes.titlepad": 10,
        "grid.color": "#CCCCCC",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.6,
        "lines.linewidth": 1.8,
        "errorbar.capsize": 2,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })
    return plt


def errorbar_style():
    """Thin, unobtrusive error bars."""
    return dict(fmt="none", ecolor=COLORS["model"], elinewidth=0.7, capsize=2, capthick=0.7, alpha=0.8)
