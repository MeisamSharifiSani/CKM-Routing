"""Ray-traced excess-loss table between corridor grid points for one scene.

The scene is the post-survey building set of the reference configuration;
buildings are concrete boxes over dry ground. Requires Sionna RT.

Usage: python3 rt_table.py <seed> tables/rt_<seed>.npz
"""
import os
import sys
import time
from importlib.metadata import PackageNotFoundError, version

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulator'))
import netsim as N
from rtscene import build
from sionna.rt import Transmitter, Receiver, PathSolver

RMAX, SPP = 520.0, int(os.environ.get('SPP', 100000))
MAX_DEPTH = int(os.environ.get('MAX_DEPTH', '3'))
# Candidate-path buffer per source; a smaller buffer drops paths when a source has
# many receivers (see rt_convergence.py).
MAX_PATHS = int(os.environ.get('MAX_PATHS', '2000000'))
def _version(*names):
    for name in names:
        try:
            return version(name)
        except PackageNotFoundError:
            pass
    return 'unknown'
SIONNA_VERSION = _version('sionna-rt', 'sionna')
MITSUBA_VERSION = _version('mitsuba')
def fspl(d): return 20 * np.log10(d) + 20 * np.log10(2.4e9) - 147.55

def main(seed, out):
    rng_world = np.random.default_rng(seed)
    pre = N.gen_buildings(rng_world)
    post = N.obsolesce(pre, 0.5, np.random.default_rng(seed + 777), 'new')
    sc = build(post)
    g = (np.arange(N.GRID) + 0.5) * N.CELL
    P = np.array([(x, y) for x in g for y in g])       # index = ix*GRID + iy
    M = len(P)
    X = np.full((M, M), np.nan, np.float32)
    done = np.zeros(M, dtype=bool)
    partial = out + '.partial.npz'
    if os.path.exists(partial):
        with np.load(partial) as z:
            required = ('X', 'P', 'done', 'depth', 'spp', 'seed', 'rmax', 'frequency_hz',
                        'sionna_version', 'mitsuba_version')
            if any(k not in z for k in required):
                raise RuntimeError(f'Cannot safely resume the partial table {partial}; move it aside and restart')
            checks = {'depth': MAX_DEPTH, 'spp': SPP, 'seed': seed,
                      'rmax': RMAX, 'frequency_hz': 2.4e9}
            for key, expected in checks.items():
                if not np.isclose(float(z[key]), float(expected)):
                    raise RuntimeError(f'Partial table {partial} has mismatched {key}: {z[key]} != {expected}')
            if str(z['sionna_version']) != SIONNA_VERSION or str(z['mitsuba_version']) != MITSUBA_VERSION:
                raise RuntimeError('Partial table was produced by a different Sionna/Mitsuba version')
            if not np.allclose(np.asarray(z['P']), P):
                raise RuntimeError(f'Partial table {partial} has a different grid')
            X = np.asarray(z['X'], dtype=np.float32).copy()
            done = np.asarray(z['done'], dtype=bool).copy()
    ps = PathSolver()
    t0 = time.time()
    for i in range(M):
        if done[i]:
            continue
        d = np.hypot(*(P - P[i]).T)
        sel = np.where((np.arange(M) > i) & (d <= RMAX))[0]
        if len(sel) == 0:
            X[i, i] = 0.0
            done[i] = True
            if i % 32 == 0:
                np.savez_compressed(partial, X=X, P=P, done=done, depth=MAX_DEPTH, spp=SPP, seed=seed, rmax=RMAX, frequency_hz=2.4e9,
                                    sionna_version=SIONNA_VERSION, mitsuba_version=MITSUBA_VERSION)
            continue
        for nm in list(sc.transmitters): sc.remove(nm)
        for nm in list(sc.receivers): sc.remove(nm)
        sc.add(Transmitter('tx', position=[float(P[i, 0]), float(P[i, 1]), N.Z_CORR]))
        for k, j in enumerate(sel):
            sc.add(Receiver(f'r{k}', position=[float(P[j, 0]), float(P[j, 1]), N.Z_CORR]))
        p = ps(sc, max_depth=MAX_DEPTH, los=True, specular_reflection=True, refraction=True,
               diffraction=True, edge_diffraction=True, samples_per_src=SPP,
               max_num_paths_per_src=MAX_PATHS)
        ar = np.array(p.a[0]); ai = np.array(p.a[1])
        pg = (ar ** 2 + ai ** 2)
        pg = pg.reshape(pg.shape[0], -1).sum(axis=1)
        x = -10 * np.log10(pg + 1e-30) - fspl(d[sel])
        X[i, sel] = x; X[sel, i] = x
        X[i, i] = 0.0
        done[i] = True
        if i % 32 == 0:
            np.savez_compressed(partial, X=X, P=P, done=done, depth=MAX_DEPTH, spp=SPP, seed=seed, rmax=RMAX, frequency_hz=2.4e9,
                                sionna_version=SIONNA_VERSION, mitsuba_version=MITSUBA_VERSION)
            print(seed, i, round(time.time() - t0, 1), np.nanpercentile(x, [10, 50, 90]).round(1), flush=True)
    X[M - 1, M - 1] = 0.0
    done[:] = True
    np.savez_compressed(out, X=X, P=P, depth=MAX_DEPTH, spp=SPP, seed=seed, max_paths=MAX_PATHS,
                        rmax=RMAX, frequency_hz=2.4e9,
                        sionna_version=SIONNA_VERSION, mitsuba_version=MITSUBA_VERSION)
    print('DONE', seed, 'depth', MAX_DEPTH, 'spp', SPP,
          'Sionna', SIONNA_VERSION, 'Mitsuba', MITSUBA_VERSION,
          round(time.time() - t0, 1), flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), sys.argv[2])
