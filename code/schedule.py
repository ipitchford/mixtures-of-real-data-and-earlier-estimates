"""Reproducible exact checks of mask scheduling for the latest-release model.

Python 3.10+ standard library. Run 'python3 schedule.py' to print the report.
The checks concern the scheduling inequalities and reciprocal information.
They do not simulate observed data or compute the exact statistical minimax risk.
"""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product
from math import comb, lcm


@dataclass(frozen=True)
class Cell:
    """A half-open part of the unit interval, carrying its mask history."""
    left: F
    right: F
    load: F
    history: tuple

    @property
    def mass(self):
        return self.right - self.left


def rational(x):
    if isinstance(x, float):
        raise TypeError("Pass exact numbers, e.g. Fraction(1, 20) or '0.05'.")
    return F(x)


def least_load(steps):
    """Yield the partition after each (bonus, mask_probability) pair.

    A mask at release i-1 earns the next batch's nonnegative bonus c_i.
    Each step chooses the b_i smallest loads, breaking ties by the seed.
    To test the target profile criterion use b_i = min(1, 2*r_{i-1}/kappa).
    At most one cell splits per step. Keeping the entire history here is
    solely for auditing. A live scheduler needs only lengths and loads.
    """
    cells = [Cell(F(0), F(1), F(0), ())]
    for c, b in steps:
        c, b = rational(c), rational(b)
        if c < 0 or not (0 <= b <= 1):
            raise ValueError("Expected c >= 0 and 0 <= b <= 1")
        pending, new = b, []
        for cell in sorted(cells, key=lambda z: (z.load, z.left)):
            chosen = min(pending, cell.mass)
            cut = cell.left + chosen
            if chosen:
                new.append(Cell(cell.left, cut, cell.load+c, cell.history+(1,)))
            if cut != cell.right:
                new.append(Cell(cut, cell.right, cell.load, cell.history+(0,)))
            pending -= chosen
        if pending:
            raise AssertionError("Mask budget left over")
        cells = sorted(new, key=lambda z: z.left)
        yield tuple(cells)


def reciprocal(cells, base):
    """Return E[1/(base + L)] exactly under a uniform seed."""
    base = rational(base)
    if base <= 0:
        raise ValueError("Positive base required")
    return sum(z.mass/(base+z.load) for z in cells)


def verify_case(case, targets):
    """Compare every prefix with an independent equal-atom implementation.

    c_i and r_{i-1} are supplied as pairs. Also check the clipped inequality
    for the supplied positive T's. For fixed T, kappa and clipped sum C,
    the least nonnegative A satisfying A+C >= kappa*T is max(0,kappa*T-C).
    Checking that A suffices for every larger nonnegative baseline.
    """
    counts = [0, 0, 0, 0]
    for kappa in (F(1), F(1, 2), F(2, 3)):
        K = 2/kappa
        steps = [(c, min(F(1), K*r)) for c, r in case]
        N = lcm(*(b.denominator for _, b in steps))
        loads, histories = [F(0)]*N, [()]*N
        for t, cells in enumerate(least_load(steps), 1):
            counts[0] += 1
            assert len(cells) <= t+1
            assert cells[0].left == 0 and cells[-1].right == 1
            assert all(x.right == y.left for x, y in zip(cells, cells[1:]))
            assert all(z.mass > 0 for z in cells)
            c, b = steps[t-1]
            chosen = set(sorted(range(N), key=lambda a: (loads[a], a))[:int(N*b)])
            for a in range(N):
                loads[a] += c*int(a in chosen)
                histories[a] += (int(a in chosen),)
            for z in cells:
                assert (N*z.left).denominator == (N*z.right).denominator == 1
                for a in range(int(N*z.left), int(N*z.right)):
                    assert z.load == loads[a] and z.history == histories[a]
                    counts[1] += 1
            for i, (_, budget) in enumerate(steps[:t]):
                assert sum(z.mass*z.history[i] for z in cells) == budget
                counts[2] += 1
            assert sum(z.mass*z.load for z in cells) == sum(c*b for c, b in steps[:t])
            witness = min(cells, key=lambda z: z.load)
            h = witness.load
            for T in targets:
                C = sum(r*min(c, T) for c, r in case[:t])
                assert C <= h+(h+T)/K
                assert max(F(0), kappa*T-C)+h >= kappa*T/4
                counts[3] += 1
    return counts


def checks():
    options = list(product([F(0), F(1, 3), F(1), F(20)],
                           [F(0), F(1, 8), F(1, 3), F(1)]))
    targets = [F(1, 7), F(1), F(5), F(20), F(100)]
    counts = [0]*4
    for case in product(options, repeat=3):
        counts = [a+b for a, b in zip(counts, verify_case(case, targets))]
    print("Latest-release scheduler. All tests use rational arithmetic.")
    print(f"Exhaustive grid of {len(options)**3} three-step input sequences")
    print("Bonuses in {0, 1/3, 1, 20}, preceding targets in {0, 1/8, 1/3, 1}")
    print("kappa in {1, 1/2, 2/3}, T in {1/7, 1, 5, 20, 100}")
    print("The zero target exercises the zero-budget boundary.")
    print(f"PASS {counts[0]} prefixes including partition and mean load invariants")
    print(f"PASS {counts[1]} equal-atom comparisons of loads and histories")
    print(f"PASS {counts[2]} marginal probability checks")
    print(f"PASS {counts[3]} pairs of clipped-sum and minimum-load inequalities")
    stress = [(F(10**(j % 8), 3**(j % 6)), F((7*j+1) % 19, 20))
              for j in range(1, 41)]
    verify_case(stress, targets + [F(10**9)])
    print("PASS separate 40-step stress case with rational bonuses and T up to 10^9")


def illustration(n0, n, alpha, m=20):
    """Binomial counts enumerate the 2^20 independent paths by multiplicity."""
    b = F(1, m)
    d = n*alpha**2
    c = n*alpha-d
    cells = list(least_load([(c, b)]*m))[-1]
    assert len(cells) == m and all(z.mass == b and sum(z.history) == 1 for z in cells)
    assert all(sum(z.mass*z.history[i] for z in cells) == b for i in range(m))
    weights = [comb(m, k)*b**k*(1-b)**(m-k) for k in range(m+1)]
    assert sum(weights) == 1 and sum(k*w for k, w in enumerate(weights)) == 1
    assert sum(comb(m, k) for k in range(m+1)) == 2**m
    print()
    print("Illustration of the identity only. No observations were fitted.")
    print(f"n0={n0}, {m} equal subsequent batches, n={n}, alpha={alpha}, no marks")
    print(f"d={d}, c={c}, each preceding mask probability={b}")
    print(f"All {2**m} independent mask paths grouped by number of masks.")
    print(f"Independent probability of no mask = {weights[0]} = {float(weights[0]):.10g}")
    print("Least-load scheduling gives exactly one mask for every seed.")
    for extra in (0, 1):
        A = extra+n0+m*d
        mean = A+c
        balanced = reciprocal(cells, A)
        independent = sum(w/(A+k*c) for k, w in enumerate(weights))
        assert balanced == 1/mean and independent > balanced
        print(f"Denominator D = {A} + {c} times mask count (regularising unit={extra})")
        print(f"Both E[D] = {mean}. Least-load E[1/D] = {balanced}. Jensen factor = 1.")
        print(f"Independent E[1/D] = {independent}")
        print(f"Independent E[1/D] rounded = {float(independent):.10g}")
        print(f"Independent Jensen factor E[D] E[1/D] rounded = {float(mean*independent):.10g}")
    print("The factors compare reciprocal-information expressions, not measured errors.")


if __name__ == "__main__":
    import sys
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("Run without -O to enable verification.")
    checks()
    illustration(100, 10**6, F(1, 1000))
    print('Extreme-parameter numerical stress test follows.')
    illustration(1, 10**12, F(1, 10**6))
