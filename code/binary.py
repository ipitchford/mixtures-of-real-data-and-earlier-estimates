"""Finite risk comparison, exact arithmetic. Python 3.10+.

For each mask choose a fair atom independently. Ignore unselected batches,
and use all initial and selected corrected counts as in Section 9.
The conditional mean of each corrected indicator is alpha*p, independently
of the selected atom. Averaging over the atom, variance is
alpha/2 - alpha**2 * (p**2 + (1-p)**2)/2.
It is maximised at 1/2, as is the variance of the initial counts. Thus
the conditional worst raw risk can be computed exactly before clipping.
A no-mask branch lower-bounds actual clipped risk at p=1/2.
"""
from fractions import Fraction as F
from math import comb

def report(initial, n, a, h):
    assert 0 < a <= 1 and n >= 1 and initial >= 1 and h >= 2
    p0 = F(h-1,h)**h
    def upper(k):
        # multiplier two accounts for the two probability coordinates
        return 2*(F(initial,4)+k*n*(a/2-a*a/4))/(initial+k*n*a)**2
    probs = [F(comb(h,k)*(h-1)**(h-k),h**h) for k in range(h+1)]
    assert sum(probs)==1 and probs[0]==p0
    independent_upper=sum(v*upper(k) for k,v in enumerate(probs))
    independent_lower=p0*F(1,2*initial)
    single_upper=upper(1)
    manuscript_bound=2*(F(initial,4)+n*a/2)/(initial+n*a)**2
    assert single_upper<=manuscript_bound and independent_lower<=independent_upper
    print(f"pure={initial}, n={n}, alpha={a}, horizon={h}")
    for label,x in [('independent lower',independent_lower),
                    ('independent upper',independent_upper),
                    ('balanced upper',single_upper),
                    ('balanced upper as printed',manuscript_bound),
                    ('risk ratio lower as printed',independent_lower/manuscript_bound)]:
        print(label, x, f"({float(x):.10g})")
    return independent_lower/manuscript_bound

if __name__ == '__main__':
    import sys
    if not __debug__ or sys.flags.optimize:
        raise RuntimeError("Run without -O: the checks are assertions.")
    assert report(100,10**6,F(1,1000),20)>2
    print("Sensitivity of the bound to the fresh fraction")
    for a in [F(1,5000), F(1,2000), F(1,500)]:
        report(100,10**6,a,20)
    print("A ratio bound below 1 leaves the ordering undetermined.")

