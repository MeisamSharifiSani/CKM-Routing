"""Non-negative attenuation field: the belief as is, a non-negative MAP estimate,
and a clipped posterior mean. Writes <out>_ep.csv and <out>_cal.csv.

Usage: python3 run.py base,nnmap,clip 30 results/out
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
ARMS = {'base': {}, 'nnmap': dict(nn_map=True), 'clip': dict(nn_clip=True)}
def job(a):
    import netsim as N, scenario as S
    arm, seed = a
    cfg = dict(S.BASE, rho=0.5, use_text=True); cfg.update(ARMS[arm])
    N.CALIB_ALL = []; N.DELIVERED = set()
    t0 = time.time(); r = N.run_episode(cfg, seed, N.make_policy('proposed'))
    row = dict(arm=arm, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    cal = [(arm, d['seed'], d['pid'], d['cert'], d['bound'], d['true_prob'], int((d['seed'], d['pid']) in N.DELIVERED)) for d in N.CALIB_ALL]
    return row, cal
if __name__ == '__main__':
    arms = sys.argv[1].split(','); n = int(sys.argv[2]); out = sys.argv[3]
    T = [(a, 11000 + s) for s in range(n) for a in arms]
    F = open(out + '_ep.csv', 'w', newline=''); G = open(out + '_cal.csv', 'w', newline=''); w = None; g = csv.writer(G)
    with Pool(int(os.environ.get('NP', 2))) as p:
        for row, cal in p.imap_unordered(job, T):
            if w is None:
                w = csv.DictWriter(F, fieldnames=list(row), extrasaction='ignore'); w.writeheader(); g.writerow(['arm', 'seed', 'pid', 'cert', 'bound', 'true_prob', 'delivered'])
            w.writerow(row); F.flush(); g.writerows(cal); G.flush()
            print(row['arm'], row['seed'], round(row['pdr'], 4), round(row['false_cert'], 4), row['secs'], flush=True)
    print('DONE', flush=True)
