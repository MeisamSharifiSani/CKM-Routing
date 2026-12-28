"""Joint residual model: the posterior uses the shadowing covariance of the
measurement residuals, and the shadowing of a candidate link is kriged from the
observed residuals. SHADOW_EXP=1 draws the true shadowing from an exponential
kernel of the same decorrelation distance instead of the Gaussian one. Writes
<out>_ep.csv and the per-decision records <out>_cal.csv; resumable.

Usage: [SHADOW_EXP=1] python3 run.py <arm,arm,...> 30 results/<out>
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
WF = 2.31 ** 2           # residual fading variance after burst averaging, dB^2
ARMS = {'proposed_ind': ('proposed', None), 'pe_dar_ind': ('pe_dar', None), 'pe_dar_corr': ('pe_dar', 4.0), 'proposed_corr': ('proposed', 4.0), 'proposed_corr_full': ('proposed', 4.0 + WF), 'point_corr': ('lcb', 4.0)}
def job(a):
    import netsim as N, scenario as S
    N.SHADOW_EXP = bool(int(os.environ.get('SHADOW_EXP', '0')))
    arm, seed = a; kind, w2 = ARMS[arm]
    cfg = dict(S.BASE, rho=0.5, use_text=True, corr_noise=w2 is not None, corr_white2=w2)
    if kind == 'lcb': cfg['lcb_k'] = 0.0
    if kind == 'pe_dar': cfg['use_text'] = False
    N.CALIB_ALL = []; N.DELIVERED = set()
    t0 = time.time(); pol = N.make_baseline(kind) if kind == 'pe_dar' else N.make_policy(kind)
    r = N.run_episode(cfg, seed, pol)
    row = dict(arm=arm, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    recs = [dict(d, arm=arm, delivered=int((d['seed'], d['pid']) in N.DELIVERED)) for d in N.CALIB_ALL]
    return row, recs
if __name__ == '__main__':
    arms = sys.argv[1].split(','); n = int(sys.argv[2]); out = sys.argv[3]
    done = set()
    if os.path.exists(out + '_ep.csv'):
        done = {(r['arm'], int(r['seed'])) for r in csv.DictReader(open(out + '_ep.csv'))}
    T = [(a, 11000 + s) for s in range(n) for a in arms if (a, 11000 + s) not in done]
    he = os.path.exists(out + '_ep.csv')
    F = open(out + '_ep.csv', 'a', newline=''); G = open(out + '_cal.csv', 'a', newline='')
    we = wc = None
    with Pool(int(os.environ.get('NP', 2))) as p:
        for row, recs in p.imap_unordered(job, T):
            if we is None:
                cols = next(csv.reader(open(out + '_ep.csv'))) if he else list(row)
                we = csv.DictWriter(F, fieldnames=cols, extrasaction='ignore')
                if not he: we.writeheader()
                wc = csv.DictWriter(G, fieldnames=['arm','seed','pid','t','cert','dup','bound','true_prob','hops','delivered'], extrasaction='ignore')
                if not he: wc.writeheader()
            we.writerow(row); F.flush()
            for r in recs: wc.writerow(r)
            G.flush(); print(row['arm'], row['seed'], round(row['pdr'], 4), row['secs'], flush=True)
    print('DONE', flush=True)
