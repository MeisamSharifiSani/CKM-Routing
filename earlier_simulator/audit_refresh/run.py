"""Audit-triggered belief refresh against fixed refresh intervals, at the
reference point and in the change scenario. BASE_SEED selects the held-out
(12000) or evaluation (11000) scenes. Resumable.

Usage: python3 run.py <arm,...> <ref,change> 30 results/evaluation.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
ARMS = {'fix15': dict(tau_refresh=15), 'fix30': dict(tau_refresh=30), 'fix60': dict(tau_refresh=60),
        'event': dict(refresh='event', tau_min=10, tau_max=60, alpha_ref=0.01, check_every=5)}
for _thr in (2, 4, 8, 16):
    ARMS['ev%d' % _thr] = dict(refresh='event', tau_min=10, tau_max=60, alpha_ref=0.01, check_every=5, info_thr=float(_thr))
for _thr in (0.1, 0.25, 0.5, 1.0, 2.0):
    ARMS['vr%g' % _thr] = dict(refresh='event', tau_min=10, tau_max=60, alpha_ref=0.01, check_every=5, voi_route_thr=_thr)
BASE_SEED = int(os.environ.get('BASE_SEED', '11000'))
def job(a):
    import netsim as N, scenario as S
    arm, scen, seed = a
    cfg = dict(S.BASE, rho=0.5, use_text=True)
    if scen == 'change':
        cfg.update(rho=0.2, event_t=700, event_rho=1.0, event_lag=0)
    cfg.update(ARMS[arm])
    t0 = time.time(); r = N.run_episode(cfg, seed, N.make_policy('proposed'))
    row = dict(arm=arm, scen=scen, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    return row
if __name__ == '__main__':
    arms = sys.argv[1].split(','); scens = sys.argv[2].split(','); n = int(sys.argv[3]); out = sys.argv[4]
    done = set()
    if os.path.exists(out):
        done = {(r['arm'], r['scen'], int(r['seed'])) for r in csv.DictReader(open(out))}
    T = [(a, sc, BASE_SEED + s) for s in range(n) for sc in scens for a in arms if (a, sc, BASE_SEED + s) not in done]
    he = os.path.exists(out); F = open(out, 'a', newline=''); w = None
    with Pool(2) as p:
        for row in p.imap_unordered(job, T):
            if w is None:
                cols = next(csv.reader(open(out))) if he else list(row)
                w = csv.DictWriter(F, fieldnames=cols, extrasaction='ignore')
                if not he: w.writeheader()
            w.writerow(row); F.flush()
            print(row['arm'], row['scen'], row['seed'], round(row['pdr'], 4), row['n_refresh'], row.get('by_info'), row.get('by_surprise'), row['secs'], flush=True)
    print('DONE', flush=True)
