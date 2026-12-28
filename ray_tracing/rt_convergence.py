"""Convergence of the ray-traced excess-loss tables in tracing depth and rays.

For one scene, traces the links from a random subset of corridor grid points
with the settings of rt_table.py (depth 3, 1e5 rays per source) and with
deeper tracing or more rays, and reports how much the excess loss of each link
changes and how often the change moves the link across the outage threshold
of the reference configuration (no fading, 20 dBm, -95 dBm noise, 8 dB).
Requires Sionna RT.

Usage: python3 rt_convergence.py <seed> <n_sources> <out.csv>
       settings are DEPTH:SPP pairs in the environment variable SETTINGS,
       default "3:100000,4:100000,5:100000,3:1000000".
"""
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulator'))
import netsim as N
from rtscene import build
from sionna.rt import Transmitter, Receiver, PathSolver

RMAX = 520.0
SETTINGS = [tuple(int(v) for v in s.split(':')) for s in
            os.environ.get('SETTINGS', '3:100000,4:100000,5:100000,3:1000000').split(',')]


def fspl(d):
    return 20 * np.log10(d) + 20 * np.log10(2.4e9) - 147.55


def main(seed, n_src, out):
    pre = N.gen_buildings(np.random.default_rng(seed))
    post = N.obsolesce(pre, 0.5, np.random.default_rng(seed + 777), 'new')
    sc = build(post)
    g = (np.arange(N.GRID) + 0.5) * N.CELL
    P = np.array([(x, y) for x in g for y in g])
    src = np.random.default_rng(seed + 5).choice(len(P), n_src, replace=False)
    ps = PathSolver()
    rows = []
    for i in src:
        d = np.hypot(*(P - P[i]).T)
        sel = np.where((d > 0) & (d <= RMAX))[0]
        for nm in list(sc.transmitters): sc.remove(nm)
        for nm in list(sc.receivers): sc.remove(nm)
        sc.add(Transmitter('tx', position=[float(P[i, 0]), float(P[i, 1]), N.Z_CORR]))
        for k, j in enumerate(sel):
            sc.add(Receiver(f'r{k}', position=[float(P[j, 0]), float(P[j, 1]), N.Z_CORR]))
        res = {}
        for depth, spp in SETTINGS:
            t0 = time.time()
            p = ps(sc, max_depth=depth, los=True, specular_reflection=True, refraction=True,
                   diffraction=True, edge_diffraction=True, samples_per_src=spp,
                   max_num_paths_per_src=int(os.environ.get("MAXP", 2000000)), seed=1)
            ar = np.array(p.a[0]); ai = np.array(p.a[1])
            pg = (ar ** 2 + ai ** 2)
            pg = pg.reshape(pg.shape[0], -1).sum(axis=1)
            res[(depth, spp)] = (-10 * np.log10(pg + 1e-30) - fspl(d[sel]), time.time() - t0)
        for k, j in enumerate(sel):
            row = dict(seed=seed, src=int(i), dst=int(j), dist=float(d[j]))
            for (depth, spp), (x, secs) in res.items():
                row[f'x_d{depth}_s{spp}'] = float(x[k])
                row[f'secs_d{depth}_s{spp}'] = round(secs, 2)
            rows.append(row)
        print(seed, i, {f'{a}:{b}': round(v[1], 1) for (a, b), v in res.items()}, flush=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('DONE', len(rows), 'links')


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
