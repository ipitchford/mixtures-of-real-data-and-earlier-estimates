"""Effective-sample rule of thumb for the latest-release model (Section 8).

Run:  python3 rule_of_thumb.py            (Python 3.10+, standard library only)
Do not use python -O: the exact checks are assertions and the script refuses -O.

For batch sizes n_i and real (fresh) fractions alpha_i, with no provenance
labels, put d_i = n_i alpha_i^2 (unlabelled information) and
c_i = n_i alpha_i (1 - alpha_i) (extra information when the previous
release was a point mass). With A_t = 1 + sum_{i<=t} d_i define
    S_0 = A_0,  S_t = largest root of  S = A_t + sum_{i=1}^t min(c_i, S)/S_{i-1}.
Proposition 13 of the manuscript: one policy has worst-case squared risk at
most 8/S_t at every t, and no policy has risk at most 1/(lambda S_t) at
every t <= H when lambda > 2048.  The script
  (1) solves S_t exactly over the rationals for small designs and checks that
      the profile r_t = 1/S_t has criterion value F_t(r) = 1 exactly,
  (2) checks the float solver against the exact one,
  (3) writes the numbers used in Figure 3 to ../results/rule_of_thumb.csv.
Floating-point outputs are rounded to 6 significant figures.
"""
from fractions import Fraction as F
import os
import sys


def largest_root(A, cs, ws):
    """Largest S >= A with S = A + sum_i min(c_i, S) w_i (exact or float).

    g(S) = A + sum min(c_i,S) w_i - S is concave and piecewise linear with
    g(A) >= 0 and g -> -infinity, so the largest root is found by scanning
    the breakpoints c_i from the top.
    """
    pairs = sorted(zip(cs, ws), key=lambda z: z[0])
    tail_w = sum(ws)            # sum of w_i with c_i > S on current piece
    head = 0 * A                # sum of c_i w_i with c_i <= S
    # pieces: (-inf, c_1], (c_1, c_2], ..., (c_last, inf)
    # Walk from the top piece downwards.
    head = sum(c * w for c, w in pairs)
    tail_w = 0 * A
    upper = None
    for j in range(len(pairs), -1, -1):
        lower = pairs[j - 1][0] if j > 0 else None
        # on this piece: g(S) = A + head + S*(tail_w - 1)
        slope = tail_w - 1
        if slope < 0:
            root = (A + head) / (1 - tail_w)
            ok_low = lower is None or root >= lower
            ok_up = upper is None or root <= upper
            if ok_low and ok_up and root >= A:
                return root
        if j == 0:
            break
        c, w = pairs[j - 1]
        head -= c * w
        tail_w += w
        upper = c
    raise AssertionError("no root found")


def profile(n0, batches, exact=True):
    """Return lists S, A for batches [(n_i, alpha_i)], i = 1..t."""
    one = F(1) if exact else 1.0
    A = one + n0
    S = [A]
    As = [A]
    cs, ws = [], []
    for n, a in batches:
        A = A + n * a * a
        cs.append(n * a * (1 - a))
        ws.append(one / S[-1])
        S.append(largest_root(A, cs, ws))
        As.append(A)
    return S, As


def criterion(n0, batches, S):
    """F_t(r) of Theorem 1 for r_t = 1/S_t, squared loss (m = 1)."""
    out = []
    A = F(1) + n0
    terms = []
    for t in range(len(S)):
        if t > 0:
            n, a = batches[t - 1]
            A += n * a * a
            terms.append((F(1) / S[t - 1], n * a * (1 - a)))
        T = S[t]
        out.append((A + sum(r * min(c, T) for r, c in terms)) / T)
    return out


def sig(x, k=6):
    return float(f"{x:.{k}g}")


def constant_design(n0, n, a, t):
    """Float S_t, unlabelled A_t and labelled information for constant n, a."""
    c = n * a * (1 - a)
    d = n * a * a
    S_prev = 1.0 + n0
    W = 0.0
    for i in range(1, t + 1):
        W += 1.0 / S_prev
        A = 1.0 + n0 + i * d
        # constant c: S = A + min(c,S) W
        s_hi = A + c * W
        S_prev = s_hi if s_hi >= c else A / (1.0 - W)
    return S_prev, 1.0 + n0 + t * d, 1.0 + n0 + t * n * a


def min_fraction(n0, n, t, target, which, grid=400):
    """Smallest fresh fraction in (0, 1/2] with information >= target at t.

    S_t need not be monotone in the fresh fraction in general (for example
    n0=1, n=10^12, t=10), so plain bisection is not safe.  We scan a grid of
    log-spaced fractions from 10^-9 to 1/2, take the FIRST grid point that
    reaches the target, and bisect only inside that first bracket.  The
    function also reports whether the curve was monotone along the grid.
    """
    idx = {"masks": 0, "unlabelled": 1, "labelled": 2}[which]
    xs = [10 ** (-9 + (9 - 0.30102999566398) * j / (grid - 1)) for j in range(grid)]
    xs[-1] = 0.5
    vals = [constant_design(n0, n, x, t)[idx] for x in xs]
    monotone = all(b >= a for a, b in zip(vals, vals[1:]))
    first = next((j for j, v in enumerate(vals) if v >= target), None)
    if first is None:
        return float("nan"), monotone
    if first == 0:
        return xs[0], monotone
    lo, hi = xs[first - 1], xs[first]
    for _ in range(60):
        mid = (lo + hi) / 2
        if constant_design(n0, n, mid, t)[idx] >= target:
            hi = mid
        else:
            lo = mid
    return hi, monotone


def main():
    print("Rule of thumb for the latest-release model, squared loss, no labels.")
    designs = {
        "constant, Section 9 example (n0=100, n=10^6, alpha=1/1000, t=20)":
            (100, [(10**6, F(1, 1000))] * 20),
        "growing batches (n_i=4^i, alpha_i=2^-i, t=12)":
            (1, [(4**i, F(1, 2**i)) for i in range(1, 13)]),
        "tiny fresh fraction (n0=1, n=10^4, alpha=1/100, t=25)":
            (1, [(10**4, F(1, 100))] * 25),
    }
    for name, (n0, batches) in designs.items():
        S, A = profile(n0, batches, exact=True)
        Fv = criterion(n0, batches, S)
        assert all(v == 1 for v in Fv), "criterion must equal one exactly"
        Sf, _ = profile(float(n0), [(float(n), float(a)) for n, a in batches],
                        exact=False)
        assert all(abs(x - float(y)) <= 1e-9 * float(y) for x, y in zip(Sf, S))
        lab = 1 + n0 + sum(n * a for n, a in batches)
        print(f"{name}")
        print(f"  exact F_t(1/S) = 1 at all {len(S)} stages; float solver agrees")
        print(f"  final S_t = {sig(float(S[-1]))}, unlabelled A_t = "
              f"{sig(float(A[-1]))}, labelled = {sig(float(lab))}")
    # constant-design closed form against the general solver
    for (n0, n, a, t) in [(100, 10**6, 1e-3, 20), (1, 10**4, 1e-2, 25),
                          (10, 10**8, 1e-4, 300)]:
        S, _ = profile(float(n0), [(float(n), a)] * t, exact=False)
        s2 = constant_design(n0, n, a, t)[0]
        assert abs(S[-1] - s2) <= 1e-9 * s2
    print("PASS constant-design shortcut agrees with the general solver")

    here = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(here, "..", "results", "rule_of_thumb.csv")
    gens = sorted({int(round(10 ** (k / 8))) for k in range(0, 33)})
    n0, n, a = 100, 10**6, 1e-3
    lines = ["panel,generation,masks_S,unlabelled_A,labelled"]
    for t in gens:
        s, u, l = constant_design(n0, n, a, t)
        lines.append(f"a,{t},{sig(s)},{sig(u)},{sig(l)}")
    target = 1e4
    for t in gens:
        res = [min_fraction(n0, n, t, target, w)
               for w in ("masks", "unlabelled", "labelled")]
        assert all(m for _, m in res), "information not monotone on the grid"
        vals = [v for v, _ in res]
        lines.append("b,%d,%s" % (t, ",".join(
            "nan" if v != v else str(sig(v)) for v in vals)))
    with open(out, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    s, u, l = constant_design(n0, n, a, 20)
    print(f"Panel a design n0={n0}, n={n}, alpha={a}: at t=20 S={sig(s)}, "
          f"A={sig(u)}, labelled={sig(l)}")
    s, u, l = constant_design(n0, n, a, 10000)
    print(f"  at t=10000 S={sig(s)}, A={sig(u)}, labelled={sig(l)}")
    for t in (10, 100, 1000, 10000):
        vals = [min_fraction(n0, n, t, target, w)[0]
                for w in ("masks", "unlabelled", "labelled")]
        print(f"Panel b, information 10^4 by generation {t}: fresh fraction "
              f"needed masks={sig(vals[0], 4)}, unlabelled={sig(vals[1], 4)}, "
              f"labelled={sig(vals[2], 4)}")
    print("Panel b: for this design the information was nondecreasing in the fresh")
    print("fraction along a 400-point grid at every plotted generation (asserted).")
    s1 = [constant_design(1, 10**12, x, 10)[0] for x in (1e-9, 1e-8, 1e-6)]
    print("Non-monotone example n0=1, n=10^12, t=10: S_10 at fractions 1e-9, 1e-8, "
          "1e-6 = " + ", ".join(str(sig(v)) for v in s1))
    assert s1[1] > s1[2]
    print("Wrote results/rule_of_thumb.csv")


if __name__ == "__main__":
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("Run without -O: the checks are assertions.")
    main()
