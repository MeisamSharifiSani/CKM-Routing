"""Queue-aware link cost and joint choice of the second route, at the reference
point, with 70 nodes, at doubled arrivals, and at rho_obs = 0.8. BASE_SEED
selects the held-out or evaluation scenes. Resumable.

Usage: python3 run.py <arm,...> <ref,n70,load,obs> 30 results/evaluation.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
ARMS = {'base': {}, 'joint': dict(dup_select='joint')}
for lq in (0.5, 1, 2, 4):
    ARMS['q%g' % lq] = dict(lam_q=float(lq))
    ARMS['jq%g' % lq] = dict(lam_q=float(lq), dup_select='joint')
SCEN = {'ref': {}, 'n70': dict(N=70), 'load': dict(lam=0.02), 'obs': dict(rho=0.8)}
BASE_SEED = int(os.environ.get('BASE_SEED', '11000'))
def job(a):
    import netsim as N, scenario as S
    arm, scen, seed = a
    cfg = dict(S.BASE, rho=0.5, use_text=True); cfg.update(SCEN[scen]); cfg.update(ARMS[arm])
    N.JLOG.clear()
    t0 = time.time(); r = N.run_episode(cfg, seed, N.make_policy('proposed'))
    row = dict(arm=arm, scen=scen, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    J = N.JLOG
    row['j_calls'] = len(J); row['j_switch'] = sum(x[1] for x in J)
    row['j_gain'] = sum(x[3] - x[2] for x in J if x[0] > 1) / max(1, sum(1 for x in J if x[0] > 1))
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
            print(row['arm'], row['scen'], row['seed'], round(row['pdr'], 4), row['j_switch'], round(row['j_gain'], 4), row['secs'], flush=True)
    print('DONE', flush=True)
