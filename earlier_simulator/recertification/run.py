"""Break rate of certified routes and re-certification at the relay that holds a
packet whose route breaks, at the reference point, at higher speed, with a
longer refresh interval, and in the change scenario. Resumable.

Usage: python3 run.py <base,recert,local> <ref,fast,slow30,change> 30 results/evaluation.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
ARMS = {'base': {}, 'recert': dict(recert=True), 'local': dict(recert2=True)}
SCEN = {'ref': {}, 'fast': dict(speed=(25., 40.)), 'slow30': dict(tau_m=60), 'change': dict(rho=0.2, event_t=700, event_rho=1.0, event_lag=0)}
BASE_SEED = int(os.environ.get('BASE_SEED', '11000'))
def job(a):
    import netsim as N, scenario as S
    arm, scen, seed = a
    cfg = dict(S.BASE, rho=0.5, use_text=True); cfg.update(SCEN[scen]); cfg.update(ARMS[arm])
    N.RECERT_LOG.clear()
    t0 = time.time(); r = N.run_episode(cfg, seed, N.make_policy('proposed'))
    row = dict(arm=arm, scen=scen, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    L = N.RECERT_LOG
    row['rc_n'] = len(L); row['rc_bad'] = sum(1 for b, t in L if t < cfg['Rmin']); row['rc_bound'] = sum(b for b, t in L); row['rc_true'] = sum(t for b, t in L)
    return row
if __name__ == '__main__':
    arms = sys.argv[1].split(','); scens = sys.argv[2].split(','); n = int(sys.argv[3]); out = sys.argv[4]
    done = set()
    if os.path.exists(out):
        done = {(r['arm'], r['scen'], int(r['seed'])) for r in csv.DictReader(open(out))}
    T = [(a, sc, BASE_SEED + s) for s in range(n) for sc in scens for a in arms if (a, sc, BASE_SEED + s) not in done]
    he = os.path.exists(out); F = open(out, 'a', newline=''); w = None
    with Pool(int(os.environ.get('NPROC', '2'))) as p:
        for row in p.imap_unordered(job, T):
            if w is None:
                cols = next(csv.reader(open(out))) if he else list(row)
                w = csv.DictWriter(F, fieldnames=cols, extrasaction='ignore')
                if not he: w.writeheader()
            w.writerow(row); F.flush()
            print(row['arm'], row['scen'], row['seed'], round(row['pdr'], 4), round(row['brk_rate'], 4), round(row['deliv_brk'], 3), round(row['deliv_nobrk'], 3), flush=True)
    print('DONE', flush=True)
