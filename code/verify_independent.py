"""Independent checks written separately from schedule.py, binary.py, replay_lp.py.

Run: python3 verify_independent.py   (Python 3.10+, NumPy; refuses python -O)

1. Theorem 1 schedule: random rational instances; whenever the criterion
   F_t(r) >= kappa holds at every prefix, the least-load schedule (here
   implemented as a sorted list of (load, length) pieces, without seeds)
   gives A_t + min_u L_t(u) >= kappa T_t / 3 at every prefix.
2. Simulation of the actual released estimates in the latest-release model
   (k = 3, no labels) under the least-load schedule; the Monte Carlo squared
   risk at several parameters is compared with the bound 8 r_t / kappa.
3. Section 9 numbers recomputed directly (mask count law, Jensen factor,
   binary risk bounds and their sensitivity to the fresh fraction).
4. The explicit constants of Theorem 2 by numerical minimisation.
5. The exact LP certificates printed in replay-log.txt re-verified with an
   independent column computation.
Floating diagnostics are rounded to 4-6 significant figures.
"""
from fractions import Fraction as F
from math import comb
import random
import sys

import numpy as np


# ---------------------------------------------------------------- 1
def least_load_pieces(steps):
    """Yield the minimum load after each (bonus, budget) step."""
    pieces = [(F(0), F(1))]                      # (load, length)
    for c, b in steps:
        pieces.sort(key=lambda z: z[0])
        new, need = [], b
        for load, length in pieces:
            take = min(need, length)
            if take > 0:
                new.append((load + c, take))
            if length - take > 0:
                new.append((load, length - take))
            need -= take
        assert need == 0
        pieces = new
        yield min(l for l, _ in pieces)


def check_schedule(trials=3000, seed=20261214):
    rng = random.Random(seed)
    tested = 0
    for _ in range(trials):
        t = rng.randint(1, 6)
        kappa = rng.choice([F(1), F(1, 2), F(1, 5)])
        d = [F(rng.randint(0, 6), rng.randint(1, 4)) for _ in range(t + 1)]
        c = [F(0)] + [F(rng.choice([0, 1, 3, 50, 10**4]), rng.randint(1, 3))
                      for _ in range(t)]
        r = [F(1, rng.randint(1, 40)) for _ in range(t + 1)]
        T = [1 / x for x in r]
        ok = True
        for s in range(t + 1):
            A = 1 + sum(d[:s + 1])
            Fs = (A + sum(r[i - 1] * min(c[i], T[s]) for i in range(1, s + 1))) / T[s]
            ok &= Fs >= kappa
        if not ok:
            continue
        steps = [(c[i], min(F(1), 2 * r[i - 1] / kappa)) for i in range(1, t + 1)]
        mins = [F(0)] + list(least_load_pieces(steps))
        for s in range(t + 1):
            A = 1 + sum(d[:s + 1])
            assert A + mins[s] >= kappa * T[s] / 3, (d, c, r, kappa, s)
        tested += 1
    return tested


# ---------------------------------------------------------------- 2
def project_simplex(y):
    u = np.sort(y)[::-1]
    css = np.cumsum(u) - 1
    k = np.arange(1, len(y) + 1)
    rho = np.nonzero(u - css / k > 0)[0][-1]
    return np.maximum(y - css[rho] / (rho + 1), 0)


def simulate(p, n0, n, alpha, r, kappa, runs, rng):
    """Monte Carlo squared risk of released estimates, stratified seeds."""
    t_max = len(r) - 1
    k = len(p)
    b = [min(1.0, 2 * r[i - 1] / kappa) for i in range(1, t_max + 1)]
    # least-load schedule on runs equally weighted atoms (seed = run index)
    loads = np.zeros(runs)
    masks = np.zeros((runs, t_max + 1), dtype=int)   # masks[:, j] = B_j
    c = n * alpha * (1 - alpha)
    for i in range(1, t_max + 1):
        order = np.lexsort((np.arange(runs), loads))
        chosen = order[:int(round(b[i - 1] * runs))]
        masks[chosen, i - 1] = 1
        loads[chosen] += c
    risk = np.zeros(t_max + 1)
    z = np.full(k, 1.0 / k)
    for run in range(runs):
        total = z.copy()
        info = 0.0
        q_prev = None
        for i in range(t_max + 1):
            if i == 0:
                counts = rng.multinomial(n0, p)
                total += counts
                info += n0
            else:
                law = alpha * p + (1 - alpha) * q_prev
                counts = rng.multinomial(n, law / law.sum())
                if masks[run, i - 1]:
                    total += counts - n * (1 - alpha) * q_prev
                    info += n * alpha
                else:
                    total += alpha * (counts - n * (1 - alpha) * q_prev)
                    info += n * alpha ** 2
            a = project_simplex(total / (1 + info))
            if masks[run, i]:
                zsym = rng.choice(k, p=a / a.sum())
                q = np.zeros(k)
                q[zsym] = 1.0
            else:
                q = a
            risk[i] += np.sum((q - p) ** 2)
            q_prev = q
    return risk / runs, masks.mean(axis=0)


# ---------------------------------------------------------------- 3
def section9():
    m = 20
    p0 = F(19, 20) ** m
    probs = [F(comb(m, j) * 19 ** (m - j), 20 ** m) for j in range(m + 1)]
    EI = sum(pr * (120 + 999 * j) for j, pr in enumerate(probs))
    Einv = sum(pr / (120 + 999 * j) for j, pr in enumerate(probs))
    jensen = EI * Einv

    def bounds(a):
        a = F(a)
        n, n0 = 10**6, 100

        def up(j):
            return 2 * (F(n0, 4) + j * n * (a / 2 - a * a / 4)) / (n0 + j * n * a) ** 2
        lower = p0 / (2 * n0)
        single_printed = 2 * (F(n0, 4) + n * a / 2) / (n0 + n * a) ** 2
        return lower, up(1), single_printed, lower / single_printed
    return p0, EI, jensen, bounds


# ---------------------------------------------------------------- 4
def constants():
    ys = np.logspace(-6, 0, 200)

    def tail_sq(R, y):
        eps = np.logspace(-8, 0, 4000)
        return np.min(12 * eps / np.sqrt(y) + R / eps ** 2)

    def tail_tv(R, y):
        eps = np.logspace(-8, 0, 4000)
        return np.min(12 * eps / y + 2 * R / eps)
    R = 1e-7
    k_sq = max(tail_sq(R, y) / (R / y) ** (1 / 3) for y in ys)
    k_tv = max(tail_tv(R, y) / (R / y) ** 0.5 for y in ys)
    # E phi <= int_0^1 min(1, K^4 (R/y)^e) dy = R * K^(4/e) * e/(e-1)
    Ephi_sq = 4 * k_sq ** 3   # int_0^1 min(1, K^4 (R/y)^(4/3)) dy = 4 K^3 R
    Ephi_tv = 2 * k_tv ** 2   # int_0^1 min(1, K^4 (R/y)^2) dy = 2 K^2 R
    return k_sq, k_tv, Ephi_sq, Ephi_tv


# ---------------------------------------------------------------- 5
def lp_columns(n_list, alphas_rows, targets, bits):
    """Independent column: (1/(1+I_t) + b_t)/r_t; rows give joint masses."""
    out, I = [], F(0)
    for t, (n, rows) in enumerate(zip(n_list, alphas_rows)):
        gain = F(0)
        for row in rows:
            real = row[0]
            if real == 0:
                continue
            unmasked = sum(x for x, bit in zip(row[1:], bits[:t]) if bit == 0)
            gain += real * real / (real + unmasked)
        I += n * gain
        out.append((1 / (1 + I) + bits[t]) / targets[t])
    return out


def check_lp_certificates():
    pure = [(F(1),)]
    half = [(F(1, 2), F(1, 2))]
    designs = {
        "blind H=1": ([1, 4], [pure, half], [F(1, 2), F(1, 4)],
                      {"00": F(6, 7), "10": F(1, 7)}, [F(1, 7), F(6, 7)], F(9, 7)),
        "pooled H=2": ([1, 4, 16], [pure, half, [(F(1, 4), F(3, 8), F(3, 8))]],
                       [F(1, 2), F(1, 4), F(1, 8)],
                       {"000": F(50, 79), "100": F(56, 237), "110": F(31, 237)},
                       [F(17, 79), F(6, 79), F(56, 79)], F(137, 79)),
        "age only H=2": ([1, 4, 16], [pure, half, [(F(1, 8), F(3, 8), F(0)),
                                                   (F(1, 8), F(0), F(3, 8))]],
                         [F(1, 2), F(1, 4), F(1, 8)],
                         {"000": F(2899, 5298), "010": F(605, 5298), "100": F(299, 883)},
                         [F(233, 883), F(78, 883), F(572, 883)], F(1481, 883)),
        "age and changing beta H=2": (
            [1, 4, 16], [pure, half, [(F(1, 8), F(1, 4), F(0)), (F(1, 8), F(0), F(1, 8)),
                                      (F(0), F(1, 8), F(1, 4))]],
            [F(1, 2), F(1, 4), F(1, 8)],
            {"000": F(2579, 3924), "010": F(289, 3924), "100": F(88, 327)},
            [F(71, 327), F(6, 109), F(238, 327)], F(503, 327)),
        "oracle H=2": ([1, 4, 16], [pure, half, [(F(1, 4), F(0), F(0)),
                                                 (F(0), F(3, 8), F(3, 8))]],
                       [F(1, 2), F(1, 4), F(1, 8)],
                       {"000": F(6, 7), "100": F(1, 7)}, [F(1, 7), F(6, 7), F(0)], F(9, 7)),
    }
    from itertools import product
    for name, (ns, rows, targets, primal, dual, value) in designs.items():
        H = len(ns)
        paths = [p + (0,) for p in product((0, 1), repeat=H - 1)]
        cols = {"".join(map(str, p)): lp_columns(ns, rows, targets, p) for p in paths}
        assert sum(primal.values()) == 1 and sum(dual) == 1
        upper = max(sum(primal[k] * cols[k][s] for k in primal) for s in range(H))
        lower = min(sum(w * col[s] for s, w in enumerate(dual)) for col in cols.values())
        assert upper == lower == value, (name, upper, lower)
        print(f"  {name}: primal max = dual min = {value}")


def main():
    print("1. Least-load schedule, independent implementation, rational inputs")
    n = check_schedule()
    print(f"   PASS {n} random feasible instances: A_t + min load >= kappa T_t/3 "
          "at every prefix")
    print("2. Simulation of released estimates, latest release, k=3, no labels")
    rng = np.random.default_rng(20261214)
    n0, nb, alpha, t_max = 2, 400, 0.05, 8
    # targets from the rule of thumb (criterion exactly one, kappa = 1)
    sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    from rule_of_thumb import profile
    S, _ = profile(float(n0), [(float(nb), alpha)] * t_max, exact=False)
    r = [1 / s for s in S]
    for p in (np.array([1 / 3, 1 / 3, 1 / 3]), np.array([0.6, 0.3, 0.1]),
              np.array([0.05, 0.05, 0.9])):
        risk, marg = simulate(p, n0, nb, alpha, r, 1.0, 2000, rng)
        ratio = max(risk[i] / r[i] for i in range(t_max + 1))
        assert ratio <= 8, ratio
        print(f"   p={np.round(p, 3).tolist()}: max_t MC risk / r_t = {ratio:.3g} "
              f"(bound 8); mask marginals max {marg.max():.3g}")
    print(f"   targets r_t = 1/S_t: first {r[0]:.4g}, last {r[-1]:.4g}; "
          f"no-mask baseline 1/A_t last {1 / (1 + n0 + t_max * nb * alpha**2):.4g}")
    print("3. Section 9 numbers recomputed")
    p0, EI, jensen, bounds = section9()
    print(f"   P(K=0) = {float(p0):.6f}; E I_20 = {EI}; Jensen factor = {float(jensen):.6f}")
    assert EI == 1119 and abs(float(jensen) - 3.84548) < 1e-5
    for a in (F(1, 1000), F(1, 500), F(1, 2000), F(1, 5000)):
        lo, up1, pr, ratio = bounds(a)
        print(f"   alpha={a}: independent lower {float(lo):.6g}, single-mask upper "
              f"{float(pr):.6g}, ratio lower bound {float(ratio):.6g}")
    assert bounds(F(1, 1000))[3] > 2 and bounds(F(1, 5000))[3] < 1
    print("4. Theorem 2 converse constants (numerical minimisation)")
    k_sq, k_tv, e_sq, e_tv = constants()
    print(f"   tail constants: squared {k_sq:.5g} (closed form 3*6^(2/3) = "
          f"{3 * 6 ** (2 / 3):.5g}), TV {k_tv:.5g} (4*sqrt 6 = {4 * 6 ** 0.5:.5g})")
    print(f"   E phi / R: squared {e_sq:.5g} (3888), TV {e_tv:.5g} (192); "
          f"with mask marginals: {e_sq + 256:.5g} and {e_tv + 32:.5g}")
    assert abs(e_sq - 3888) < 5 and abs(e_tv - 192) < 1
    print("5. LP certificates from replay-log.txt, independent columns")
    check_lp_certificates()
    print("All independent checks passed.")


if __name__ == "__main__":
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("Run without -O: the checks are assertions.")
    main()
