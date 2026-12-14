"""Draw the manuscript figures (PDF) from computed data.

Run: python3 make_figures.py   (needs matplotlib; run rule_of_thumb.py first)
Figure 1: least-load mask schedule and the mask-count law of Section 9.
Figure 2: best polynomial exponents of Theorem 6 and Proposition 8.
Figure 3: rule of thumb (Proposition 13), from results/rule_of_thumb.csv.
"""
from fractions import Fraction as F
from math import comb
import os
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from schedule import least_load          # noqa: E402
from rule_of_thumb import profile        # noqa: E402

OUT = os.path.join(HERE, "..", "figures")
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42,
                     "svg.hashsalt": "fixed", "axes.spines.top": False,
                     "axes.spines.right": False})
META = {"CreationDate": None, "Producer": None, "Creator": None}
BLUE, ORANGE, GREEN, GREY = "#1f5f8b", "#c8641e", "#2e7d4f", "#777777"


def figure1():
    n0, n, a, t = 1, 10**4, F(1, 100), 10
    S, _ = profile(n0, [(n, a)] * t, exact=True)
    c = n * a * (1 - a)
    steps = [(c, min(F(1), 2 / S[i - 1])) for i in range(1, t + 1)]
    cells = list(least_load(steps))[-1]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for z in cells:
        for j, bit in enumerate(z.history):
            if bit:
                ax[0].add_patch(plt.Rectangle((float(z.left), j), float(z.mass), 0.9,
                                              color=BLUE, lw=0))
    ax[0].set_xlim(0, 1)
    ax[0].set_ylim(-0.2, t)
    ax[0].set_xlabel("seed u (each u is one possible run)")
    ax[0].set_ylabel("release j masked (B_j = 1)")
    ax[0].set_title("(a) least-load schedule: masks spread over runs", fontsize=9)
    m = 20
    ks = list(range(0, 5))
    ind = [comb(m, k) * 19 ** (m - k) / 20 ** m for k in ks]
    ax[1].bar([k - 0.18 for k in ks], ind, width=0.36, color=ORANGE,
              label="independent masks")
    ax[1].bar([k + 0.18 for k in ks], [1 if k == 1 else 0 for k in ks],
              width=0.36, color=BLUE, label="one mask per run")
    ax[1].set_xticks(ks)
    ax[1].set_xlabel("number of masks K among 20 releases")
    ax[1].set_ylabel("probability")
    ax[1].set_title("(b) same marginals 1/20, different spread", fontsize=9)
    ax[1].legend(frameon=False, fontsize=8)
    ax[1].annotate("K = 0: information 120\ninstead of 1119\n(probability 0.358)",
                   xy=(-0.18, ind[0]), xytext=(1.6, 0.62), fontsize=8,
                   arrowprops={"arrowstyle": "->", "color": GREY})
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig1-schedule.pdf"), metadata=META)


def figure2():
    a = 7 / 8
    bs = [-0.99 + 0.01 * i for i in range(300)]
    base = [max(0.0, 1 + b - a) for b in bs]
    latest = [max(1 + b - a, (1 + b) / 2 if b <= 1 else 1.0) for b in bs]
    window = [max(1 + b - a, (1 + b) / 2 if b <= 0 else 0.5) for b in bs]
    labels = [max(0.0, 1 + b) for b in bs]
    fig, ax = plt.subplots(figsize=(5.6, 3.0))
    ax.plot(bs, labels, color=GREEN, label="perfect provenance labels: 1+b")
    ax.plot(bs, latest, color=BLUE, label="latest release, designed masks")
    ax.plot(bs, window, color=BLUE, ls="--",
            label="window of about t^(1/2) recent releases")
    ax.plot(bs, base, color=ORANGE, label="no masks, or uniform replay: 1+b-a")
    ax.plot([0.5], [0.75], "o", color=BLUE)
    ax.plot([0.5], [0.625], "o", color=ORANGE)
    ax.annotate("3/4", (0.5, 0.75), xytext=(0.6, 0.86), fontsize=8)
    ax.annotate("5/8", (0.5, 0.625), xytext=(0.6, 0.5), fontsize=8)
    ax.set_xlabel("growth exponent b of the expected fresh count per batch (n_i alpha_i ~ i^b)")
    ax.set_ylabel("best exponent e in risk ~ t^(-e)")
    ax.set_title("fresh fraction alpha_i ~ i^(-7/8); logarithmic factors omitted", fontsize=9)
    ax.set_ylim(0, 2.1)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig2-exponents.pdf"), metadata=META)


def figure3():
    rows = [line.strip().split(",") for line in
            open(os.path.join(HERE, "..", "results", "rule_of_thumb.csv"))][1:]
    pa = [[float(x) for x in r[1:]] for r in rows if r[0] == "a"]
    pb = [[float(x) for x in r[1:]] for r in rows if r[0] == "b"]
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.9))
    t = [r[0] for r in pa]
    ax[0].loglog(t, [r[3] for r in pa], color=GREEN, label="labelled: 1 + n0 + sum f")
    ax[0].loglog(t, [r[1] for r in pa], color=BLUE, label="unlabelled + designed masks: S_t")
    ax[0].loglog(t, [r[2] for r in pa], color=ORANGE, ls="--",
                 label="unlabelled: 1 + n0 + sum f^2/n")
    ax[0].set_xlabel("generation t")
    ax[0].set_ylabel("effective sample size (risk ~ 1/size)")
    ax[0].set_title("(a) n0=100, n=10^6 per batch, 0.1% fresh", fontsize=9)
    ax[0].legend(frameon=False, fontsize=7)
    t = [r[0] for r in pb]
    ax[1].loglog(t, [r[3] for r in pb], color=GREEN, label="labelled")
    ax[1].loglog(t, [r[1] for r in pb], color=BLUE, label="unlabelled + masks")
    ax[1].loglog(t, [r[2] for r in pb], color=ORANGE, ls="--", label="unlabelled")
    ax[1].set_xlabel("generation t")
    ax[1].set_ylabel("fresh fraction needed")
    ax[1].set_title("(b) fraction giving size 10^4 by generation t", fontsize=9)
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3-rule-of-thumb.pdf"), metadata=META)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    figure1()
    figure2()
    figure3()
    print("Wrote figures/fig1-schedule.pdf, fig2-exponents.pdf, fig3-rule-of-thumb.pdf")
