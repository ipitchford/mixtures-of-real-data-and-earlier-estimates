"""Mask schedule calculations for arbitrary known source mixtures.

Run with Python 3.10+, NumPy and SciPy. No input or external files needed.
Batch i is (sample_count, rows). A row for one observed metadata outcome w
lists the JOINT masses P(w, real), P(w, source=0), ..., P(w, source=i-1).
Use integers or fractions.Fraction. Batch 0 is pure. Releases run from 0 to H.

The LP values concern the reciprocal schedule objective, not exact minimax
risk. Small cases below include primal and dual checks over the rationals.
"""
from bisect import bisect_right
from fractions import Fraction as F
from itertools import product
from math import e

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def validate(batches, targets):
    if not batches or len(batches) != len(targets) or min(targets) <= 0:
        raise ValueError("Need one positive target per batch")
    for i, (n, rows) in enumerate(batches):
        if not isinstance(n, int) or n < 0 or sum(map(sum, rows)) != 1:
            raise ValueError("Invalid count or joint probabilities")
        for row in rows:
            if len(row) != i + 1 or min(row) < 0 or sum(row) <= 0:
                raise ValueError("Invalid metadata row")


def increment(batch, prefix):
    """n_i E[beta^2/(beta+u)] after cancellation of metadata probability."""
    n, rows = batch
    total = F(0)
    for row in rows:
        a = F(row[0])
        if a:
            total += a*a / (a + sum(x for x, b in zip(row[1:], prefix) if not b))
    return n * total


def objective_column(batches, targets, bits):
    precision = F(1)
    costs = []
    for t, (batch, risk) in enumerate(zip(batches, targets)):
        precision += increment(batch, bits[:t])
        costs.append((1 / precision + bits[t]) / risk)
    return tuple(costs)


def path_lp(batches, targets, certify=False):
    """Enumerate 2^H schedules. The last mask has no benefit, so fix it to 0."""
    validate(batches, targets)
    stages = len(batches)
    paths = [p + (0,) for p in product((0, 1), repeat=stages - 1)]
    cols = [objective_column(batches, targets, p) for p in paths]
    a = np.array(cols, dtype=float).T
    count = len(cols)
    res = linprog(np.r_[np.zeros(count), 1],
                  A_ub=np.c_[a, -np.ones(stages)], b_ub=np.zeros(stages),
                  A_eq=[np.r_[np.ones(count), 0]], b_eq=[1.], method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    assert abs(res.x[:-1].sum()-1) < 1e-7
    assert abs(max(a @ res.x[:-1])-res.fun) < 1e-7
    if certify:
        # Reconstruct small exact witnesses. If unsuccessful, abort rather
        # than calling a numerical tolerance an exact certificate.
        def rat(x):
            return F(float(x)).limit_denominator(10**6)
        primal = tuple(map(rat, res.x[:-1]))
        dual = tuple(map(rat, -res.ineqlin.marginals))
        assert min(primal + dual) >= 0 and sum(primal) == sum(dual) == 1
        upper = max(sum(p * v for p, v in zip(primal, row)) for row in zip(*cols))
        lower = min(sum(w * v for w, v in zip(dual, col)) for col in cols)
        assert upper == lower and abs(res.fun-float(upper)) < 1e-8
        print("  exact value", upper, "  dual", [str(x) for x in dual])
        print("  primal", {''.join(map(str, p)): str(x)
                            for p, x in zip(paths, primal) if x})
    return res.fun


def flow_lp(batches, targets):
    """Uniform replay conditional on each metadata outcome, finite horizon H.

    A state after observing batch t is (m, ell), with m the number of
    unmasked releases before t and grid[ell] the rounded cumulative precision.
    A flow variable is the probability of occupying the state and taking b_t.
    """
    validate(batches, targets)
    stages = len(targets)
    for _, rows in batches:
        if any(len(set(row[1:])) > 1 for row in rows):
            raise ValueError("This solver requires uniform conditional replay")
    ratio = 1 + F(1, stages)
    grid = [F(1)]
    limit = 1 + sum(n for n, _ in batches)
    while grid[-1] <= limit:
        grid.append(grid[-1] * ratio)

    def down(x):
        return bisect_right(grid, x) - 1

    start = (0, down(1 + increment(batches[0], ())))
    current = {start: 0}
    nodes = 1
    # Sparse matrix triples, using outflow - inflow = initial supply.
    balance, costs = [], []
    edges = 0
    for t in range(stages):
        nxt = {}
        if t + 1 < stages:
            gains = [increment(batches[t+1], (0,)*m + (1,)*(t+1-m))
                     for m in range(t+2)]
        for (m, ell), node in current.items():
            for b in ((0, 1) if t+1 < stages else (0,)):
                balance.append((node, edges, 1.))
                costs.append((t, edges, float((1/grid[ell] + b) / targets[t])))
                if t+1 < stages:
                    m2 = m + 1 - b
                    key = (m2, down(grid[ell] + gains[m2]))
                    if key not in nxt:
                        nxt[key] = nodes
                        nodes += 1
                    balance.append((nxt[key], edges, -1.))
                edges += 1
        current = nxt
    costs.extend((t, edges, -1.) for t in range(stages))

    def sparse(triples, nrows):
        r, c, data = zip(*triples)
        return coo_matrix((data, (r, c)), shape=(nrows, edges+1)).tocsr()

    res = linprog(np.r_[np.zeros(edges), 1.],
                  A_eq=sparse(balance, nodes), b_eq=np.r_[1., np.zeros(nodes-1)],
                  A_ub=sparse(costs, stages), b_ub=np.zeros(stages), method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    assert max(abs(res.eqlin.residual)) < 1e-7 and min(res.slack) >= -1e-7
    return res.fun, nodes, edges


def score_check(rows, p, previous, bits):
    """Direct enumeration of metadata, latent source and observed symbol.

    Z=beta/(beta+u) times (one_hot(X) - sum_j gamma_j q_j), with gamma
    posterior synthetic source probabilities. Z=0 for zero numerator.
    Compare mean, conditional variance and unconditional variance exactly.
    """
    k = len(p)
    vertex = (F(1),) + (F(0),)*(k-1)
    q = [vertex if b else x for x, b in zip(previous, bits)]
    gain = increment((1, rows), bits)
    first = [F(0)]*k
    second = F(0)
    conditional_trace = F(0)
    for row in rows:
        mass = F(sum(row))
        post = [x/mass for x in row]
        beta = post[0]
        u = sum(x for x, b in zip(post[1:], bits) if not b)
        w = beta/(beta+u) if beta else F(0)
        offset = [sum(s*v[j] for s, v in zip(post[1:], q)) for j in range(k)]
        mix = [beta*x + y for x, y in zip(p, offset)]
        assert sum(mix) == 1
        var_row = w*w*(1 - sum(x*x for x in mix))
        assert var_row <= 2*w*beta
        conditional_trace += mass*var_row
        for joint, law in zip(row, [p]+q):
            for x, px in enumerate(law):
                prob = joint * px
                z = [w*(int(x == j)-offset[j]) for j in range(k)]
                for j in range(k):
                    first[j] += prob*z[j]
                second += prob*sum(y*y for y in z)
    assert first == [gain*x for x in p]
    var = second - sum(x*x for x in first)
    assert conditional_trace <= var <= 3*gain
    return gain, conditional_trace, var


def demo():
    pure = (1, [(F(1),)])
    half = (4, [(F(1,2), F(1,2))])
    # The first two outcomes favour different sources. The third has beta=0.
    age = [(F(1,8), F(1,4), F(0)), (F(1,8), F(0), F(1,8)),
           (F(0), F(1,8), F(1,4))]
    # This age label leaves beta unchanged at 1/4, but identifies the
    # synthetic parent whenever a sample is synthetic.
    split = [(F(1,8), F(3,8), F(0)), (F(1,8), F(0), F(3,8))]
    pooled = [(F(1,4), F(3,8), F(3,8))]
    pure2 = [(F(1), F(0), F(0))]
    synth = [(F(0), F(1,2), F(1,2))]
    oracle = [(F(1,4), F(0), F(0)), (F(0), F(3,8), F(3,8))]
    print("Exact checks of the estimator increment V (mean and variance), masked releases equal to vertex 1")
    print("bits    gain     E[conditional trace]    total trace")
    previous = [(F(1,4), F(1,4), F(1,2)), (F(1,8), F(1,2), F(3,8))]
    interior = (F(1,6), F(1,3), F(1,2))
    laws = [interior, (F(1), F(0), F(0)), (F(0), F(1), F(0))]
    # In order 00, 01, 10, 11: age gains are 1/24+1/16, 1/24+1/8,
    # 1/8+1/16, 1/8+1/8. With hidden age the gain is (1/4)^2
    # divided by 1, 5/8, 5/8 or 1/4.
    expected = [(age, [F(5,48), F(1,6), F(3,16), F(1,4)]),
                (pooled, [F(1,16), F(1,10), F(1,10), F(1,4)]),
                (split, [F(1,16), F(5,32), F(5,32), F(1,4)]),
                (pure2, [F(1)]*4), (synth, [F(0)]*4), (oracle, [F(1,4)]*4)]
    count = 0
    for rows, values in expected:
        validate([pure, half, (1, rows)], [1, 1, 1])
        for bits, want in zip(product((0, 1), repeat=2), values):
            for law in laws:
                got = score_check(rows, law, previous, bits)
                assert got[0] == want
                if rows == age and law == interior:
                    print("".join(map(str, bits)), *(str(x) for x in got))
                count += 1
    print(count, "rational estimator-increment cases passed")
    print("LP certificates, bits in chronological order including final zero")
    # H=1 balance 1+2x = 4/3-x/3 gives x=1/7 and objective 9/7.
    print("H=1, blind")
    assert abs(path_lp([pure, half], [F(1,2), F(1,4)], True)-9/7) < 1e-10
    vals = []
    for name, rows in [("pooled", pooled), ("age only, fixed beta", split),
                       ("age and changing beta", age), ("oracle", oracle)]:
        print("H=2,", name)
        vals.append(path_lp([pure, half, (16, rows)], [F(1,2), F(1,4), F(1,8)], True))
    assert vals[0] > vals[1] > vals[3] and vals[0] > vals[2] > vals[3]
    print("Uniform replay, n_t=4^t, alpha_t=2^(-t), r_t=(t+2)^(-2)")
    print("H     path LP       flow LP       ratio     nodes   edges")
    for horizon in (4, 8, 10, 24):
        design = [pure]
        for t in range(1, horizon+1):
            alpha = F(1, 2**t)
            design.append((4**t, [(alpha,)+((1-alpha)/t,)*t]))
        targets = [F(1, (t+2)**2) for t in range(horizon+1)]
        approx, nodes, edges = flow_lp(design, targets)
        if horizon <= 10:
            exact = path_lp(design, targets)
            ratio = approx/exact
            assert 1-1e-8 <= ratio <= (1+1/(horizon+1))**(horizon+1)+1e-8 < e
            print(f"{horizon:2} {exact:12.6g} {approx:12.6g} {ratio:10.5g} {nodes:7} {edges:7}")
        else:
            print(f"{horizon:2} {'-':>12} {approx:12.6g} {'-':>10} {nodes:7} {edges:7}")
    print("All checks passed. Flow values and larger path LPs use floating point.")


if __name__ == "__main__":
    import sys
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("Run without -O: the certificates are assertions.")
    demo()
