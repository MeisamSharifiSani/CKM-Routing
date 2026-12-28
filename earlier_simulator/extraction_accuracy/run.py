"""Report extraction at the accuracy measured on the paraphrased notices (ext_*)
against the reference extractor (tmpl_*), in the static scenes and with a change
during the mission. Resumable.

Usage: python3 run.py all 30 results/evaluation.csv
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_HERE, _os.path.normpath(_os.path.join(_HERE, '..'))]
import sys, os, csv, time
from multiprocessing import Pool
CHANGE = dict(rho=0.2, event_t=700, event_rho=1.0, event_lag=0)
def arms():
    A = {}
    for sc, extra in (('ref', {}), ('change', CHANGE)):
        A['tmpl_' + sc] = ('proposed', dict(extra), None)
        A['ext_' + sc] = ('proposed', dict(extra), dict(recall=0.917, precision=0.917))
    return A
ARMS = arms()
BASE_SEED = int(os.environ.get('BASE_SEED', '11000'))
def job(a):
    import netsim as N, scenario as S
    arm, seed = a
    pol, extra, llm = ARMS[arm]
    saved = dict(N.LLM)
    if llm: N.LLM.update(llm)
    cfg = dict(S.BASE, rho=0.5, use_text=True); cfg.update(extra)
    P = N.make_policy('proposed') if pol == 'proposed' else N.make_baseline(pol)
    t0 = time.time()
    try:
        r = N.run_episode(cfg, seed, P)
    finally:
        N.LLM.clear(); N.LLM.update(saved)
    row = dict(arm=arm, seed=seed, secs=round(time.time() - t0, 1))
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    return row
if __name__ == '__main__':
    arms_ = sys.argv[1].split(',') if sys.argv[1] != 'all' else list(ARMS); n = int(sys.argv[2]); out = sys.argv[3]
    done = set()
    if os.path.exists(out):
        done = {(r['arm'], int(r['seed'])) for r in csv.DictReader(open(out))}
    T = [(a, BASE_SEED + s) for s in range(n) for a in arms_ if (a, BASE_SEED + s) not in done]
    he = os.path.exists(out); F = open(out, 'a', newline=''); w = None
    with Pool(int(os.environ.get('NPROC', '2'))) as p:
        for row in p.imap_unordered(job, T):
            if w is None:
                cols = next(csv.reader(open(out))) if he else list(row)
                w = csv.DictWriter(F, fieldnames=cols, extrasaction='ignore')
                if not he: w.writeheader()
            w.writerow(row); F.flush()
            print(row['arm'], row['seed'], round(row['pdr'], 4), round(row['false_cert'], 4), round(row['cert_rate'], 3), flush=True)
    print('DONE', flush=True)
