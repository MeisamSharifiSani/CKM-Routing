"""Summary of the ray-tracing convergence runs of rt_convergence.py (SM Appendix D.9).

For each setting, the change of the excess loss relative to the table setting
(depth 3, 1e5 rays per source) and the share of links whose usability flips
at the reference outage threshold (20 dBm, -95 dBm noise, 8 dB, no fading).
The last row gives the effect of a smaller buffer of candidate paths, 2e4 per source
instead of the 2e6 of the tables.

Usage: python3 summarize_convergence.py
"""
import glob
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REF = 'x_d3_s100000'
BUDGET = 20.0 + 95.0 - 8.0          # largest usable path loss, dB


def fspl(d):
    return 20 * np.log10(d) + 20 * np.log10(2.4e9) - 147.55


def usable(df, col):
    return fspl(df.dist) + df[col] <= BUDGET


def report(a, col, ref=REF, b=None):
    b = a if b is None else b
    dx = (a[col] - b[ref]).abs()
    flips = (usable(a, col) != usable(b, ref)).mean()
    return dict(links=len(a), median_abs_db=dx.median(), p95_abs_db=dx.quantile(0.95),
                flips_pct=100 * flips)


def main():
    new = pd.concat(pd.read_csv(f) for f in
                    sorted(glob.glob(os.path.join(HERE, 'results', 'convergence_1????.csv'))))
    small = pd.concat(pd.read_csv(f) for f in
                    sorted(glob.glob(os.path.join(HERE, 'results', 'convergence_smallbuffer_*.csv'))))
    rows = {c: report(new, c) for c in new.columns if c.startswith('x_') and c != REF}
    key = ['seed', 'src', 'dst']
    m = small.merge(new, on=key, suffixes=('_small', ''))
    rows['buffer 2e4 against 2e6'] = report(m, REF + '_small', REF, m)
    print(pd.DataFrame(rows).T.round(2).to_string())


if __name__ == '__main__':
    main()
