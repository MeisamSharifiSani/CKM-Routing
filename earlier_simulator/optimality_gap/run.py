"""Optimality gap of the chosen route: the route-level relaxation of (P1), one
packet on one route under the hop budget, is solved by branch and bound at
sampled decisions and compared with the route the framework chooses. Mode n20
uses 20 nodes.

Usage: python3 run.py <n50,n20> 30 results/evaluation.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
def job(a):
    import netsim as N, scenario as S
    mode, seed = a
    cfg = dict(S.BASE, rho=0.5, use_text=True, _seed=seed, gap_log=[], gap_every=8)
    if mode == 'n20':
        cfg.update(N=20, gap_cap=300000)
    t0 = time.time(); r = N.run_episode(cfg, seed, N.make_policy('proposed'))
    rows = [dict(mode=mode, **d) for d in cfg['gap_log']]
    return rows, mode, seed, round(time.time() - t0, 1), r['pdr']
if __name__ == '__main__':
    modes = sys.argv[1].split(','); n = int(sys.argv[2]); out = sys.argv[3]
    T = [(m, 11000 + s) for m in modes for s in range(n)]
    if os.environ.get('SEEDS'): T = [(modes[0], int(x)) for x in os.environ['SEEDS'].split(',')]
    hdr = not os.path.exists(out)
    F = open(out, 'a', newline=''); w = None
    with Pool(int(os.environ.get('NP', 2))) as p:
        for rows, m, s, secs, pdr in p.imap_unordered(job, T):
            for row in rows:
                if w is None:
                    w = csv.DictWriter(F, fieldnames=list(row))
                    if hdr: w.writeheader()
                w.writerow(row)
            F.flush(); print(m, s, len(rows), secs, round(pdr, 4), flush=True)
    print('DONE', flush=True)
