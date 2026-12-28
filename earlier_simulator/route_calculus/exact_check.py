"""Accurate recomputation, on the routes logged by the arm exact_criterion_log of
run.py, of the product of the per-hop marginals (200-node Gauss-Hermite rule) and of
the exact delivery criterion (randomized quasi-Monte Carlo, 16384 points in eight
scramblings); compares the two on routes that pass or fail the sign test (SM B.3).

Usage: python3 run.py results/exact_log.csv 30 exact_criterion_log
       python3 exact_check.py
"""
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]
import netsim as N  # noqa: E402

X, W = np.polynomial.hermite_e.hermegauss(200)
W = W / W.sum()
K, R_MIN = 4, 0.70


def main():
    rows = []
    for f in sorted(glob.glob(os.path.join(HERE, 'logs', 'exact_criterion_log_*.pkl'))):
        with open(f, 'rb') as g:
            for r in pickle.load(g):
                m, s, C = (np.array(r[k]) for k in 'msC')
                prod = float(np.prod(((1 - N.pout_K(m[:, None] + s[:, None] * X, K)) * W).sum(1)))
                exact, se = N.exact_pred(m, C, K, n=16384, reps=8) if len(m) > 1 else (prod, 0.0)
                rows.append(dict(assoc=r['assoc'], prod=prod, exact=exact, se=se, value=r['value'], true=r['true']))
    d = pd.DataFrame(rows)
    print(f'{len(d)} routes; standard error at the 99th percentile {d.se.quantile(0.99):.1e}')
    a, f = d[d.assoc == 1], d[d.assoc == 0]
    print(f'pass the sign test: {len(a)}, largest product - exact {(a["prod"] - a.exact).max():.1e}')
    e = f['prod'] - f.exact
    print(f'fail the sign test: {len(f)}, product above exact on {100 * (e > 0).mean():.1f}%, by at most {e.max():.1e}; '
          f'decisions changed {int(((f["prod"] >= R_MIN) != (f.exact >= R_MIN)).sum())}')
    c = d[d.value >= R_MIN]
    print('certified routes on which it exceeds the realized probability: '
          + ', '.join(f'{k} {100 * (c[k] > c.true).mean():.2f}%' for k in ('exact', 'prod', 'value')))


if __name__ == '__main__':
    main()
