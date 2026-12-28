"""Exact criterion, Hunter's bound, the sign test without kernel knowledge, pilots
that stop at the first success, and scaled predictive spreads (SM Appendices B.3,
D.8, and D.12). The arms are listed in arms.json. Resumable.

Usage: python3 run.py results/<out>.csv [scenes] [tag ...]

The arm exact_criterion_log writes its routes to logs/, which exact_check.py reads;
heldout_innovations writes the standardized innovations to logs/.
"""
import csv
import json
import os
import pickle
import sys
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..')]


def dump(name, data):
    os.makedirs(os.path.join(HERE, 'logs'), exist_ok=True)
    with open(os.path.join(HERE, 'logs', name + '.pkl'), 'wb') as f:
        pickle.dump(data, f)


def job(task):
    import netsim as N
    import scenario as S
    a, seed = task
    cfg = dict(S.BASE, use_text=True, **{k: v for k, v in a['cfg'].items() if k not in S.BASE})
    cfg.update(a['cfg'])
    if a['log']:
        cfg['_log_routes'] = []
    r = N.run_episode(cfg, seed, N.make_policy(a['arm']))
    if a['log']:
        dump(f'{a["tag"]}_{seed}', cfg['_log_routes'])
    if cfg.get('log_innov'):
        dump(f'{a["tag"]}_{seed}', cfg['_inn']['z'])
    row = dict(tag=a['tag'], arm=a['arm'], seed=seed)
    row.update({k: v for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})
    return row


if __name__ == '__main__':
    out, scenes, tags = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None, sys.argv[3:]
    arms = [a for a in json.load(open(os.path.join(HERE, 'arms.json'))) if not tags or a['tag'] in tags]
    done = set()
    if os.path.exists(out):
        done = {(r['tag'], int(r['seed'])) for r in csv.DictReader(open(out))}
    todo = [(a, s) for a in arms for s in list(range(a['seeds'][0], a['seeds'][1] + 1))[:scenes]
            if (a['tag'], s) not in done]
    with Pool(int(os.environ.get('NP', os.cpu_count()))) as pool, open(out, 'a', newline='') as f:
        w = None
        for row in pool.imap_unordered(job, todo):
            if w is None:
                w = csv.DictWriter(f, fieldnames=list(row), extrasaction='ignore')
                if not done:
                    w.writeheader()
            w.writerow(row)
            f.flush()
            print(row['tag'], row['seed'], round(row['pdr'], 4), flush=True)
