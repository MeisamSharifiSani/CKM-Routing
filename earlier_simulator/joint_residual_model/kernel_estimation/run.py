"""Joint residual model with a variance inflation chosen on held-out scenes, or
with the shadowing kernel fitted to the residuals at each refresh (Gaussian
semivariogram with nugget), under a Gaussian (exp = 0) or exponential (exp = 1)
true kernel. Resumable.

Usage: python3 run.py spec_tuning.json results/tuning.csv
       python3 run.py spec_evaluation.json results/evaluation.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '../..'))]
import sys, os, csv, json, time
from multiprocessing import Pool
WF = 2.31 ** 2
def job(a):
    import netsim as N, scenario as S
    tag, seed, ex, over, arm = a
    N.SHADOW_EXP = bool(ex); N.KS2, N.KD = N.SIG_SH ** 2, 110.0; N.KLOG.clear()
    cfg = dict(S.BASE, rho=0.5, use_text=True)
    if arm == 'joint':
        cfg.update(corr_noise=True, corr_white2=4.0 + WF)
    cfg.update(over)
    pol = N.make_policy('proposed')
    t0 = time.time(); r = N.run_episode(cfg, seed, pol)
    row = dict(tag=tag, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    if N.KLOG:
        k = list(zip(*N.KLOG)); row['ks2'] = float(sum(k[0]) / len(k[0])); row['kd'] = float(sum(k[1]) / len(k[1]))
    return row
if __name__ == '__main__':
    spec = json.load(open(sys.argv[1])); out = sys.argv[2]
    T = [(s['tag'], sd, s.get('exp', 0), s.get('cfg', {}), s.get('arm', 'joint')) for s in spec for sd in s['seeds'][:int(os.environ.get('SCENES', 0)) or None]]
    done = set()
    if os.path.exists(out):
        done = {(r['tag'], int(r['seed'])) for r in csv.DictReader(open(out))}
    T = [x for x in T if (x[0], x[1]) not in done]
    F = open(out, 'a', newline=''); w = None
    with Pool(int(os.environ.get('NP', 2))) as p:
        for row in p.imap_unordered(job, T):
            if w is None:
                w = csv.DictWriter(F, fieldnames=['tag','seed','secs','pdr','crit_pdr','cert_rate','false_cert','dup_rate','delay','energy_per_del','offered','critical_offered','n_delivered','energy_J','sum_delay','ctrl_bytes','ks2','kd'], extrasaction='ignore')
                if F.tell() == 0: w.writeheader()
            w.writerow(row); F.flush()
            print(row['tag'], row['seed'], round(row['pdr'], 4), round(row['cert_rate'], 3), round(row['false_cert'], 4), row.get('ks2'), row.get('kd'), row['secs'], flush=True)
    print('DONE', flush=True)
