"""Decision-level records behind Figs. 5 and 6 and SM Appendices B.7 and D.14.

Usage: python3 records.py calibration|change|link_history [--scenes n] [--jobs n]

  calibration   one row per mission-critical decision of the proposed framework
                and of the point estimate on the same belief, over 60 scenes, and
                one row per route evaluated by the proposed framework
  change        one row per decision while structures appear at slot 700
  link_history  one row per certified route: earlier pilots on each of its hops

Writes runs/<name>_*.csv. The released records are in ../results.
"""
import argparse
import csv
import os
from multiprocessing import Pool

from run import HERE, arms

SPEC = {'calibration': (['proposed', 'point_estimate'], list(range(11000, 11060))),
        'change': (['agent_reports', 'no_reports', 'point_estimate', 'pe_dar'], arms.EVALUATION),
        'link_history': (['proposed', 'link_effect'], arms.EVALUATION)}
DECISION = ['arm', 'seed', 'pid', 't', 'cert', 'dup', 'bound', 'true_prob', 'hops', 'delivered']
ROUTE = ['seed', 't', 'H', 'assoc', 'prod', 'union', 'value', 'true']
HISTORY = ['arm', 'seed', 'pid', 'slot', 'n_hops', 'min_prior_measurements', 'route_violated',
           'true_route_reliability', 'certified_lower_bound']


def job(task):
    import netsim as N
    name, arm, seed = task
    if name == 'change':
        scheme, over = next((s, o) for t, s, o in arms.GROUPS['change'][0] if t == arm)
    elif arm == 'link_effect':
        scheme, over = 'proposed', dict(link_effect_model=True, link_effect_window=30)
    else:
        scheme, over = arm, {}
    cfg, policy = arms.build(scheme, over, seed, N)
    if name == 'link_history':
        cfg['record_link_history'] = True
    if name == 'calibration' and arm == 'proposed':
        cfg['_log_routes'] = []
    N.CALIB_ALL, N.DELIVERED = [], set()
    r = N.run_episode(cfg, seed, policy)
    if name == 'link_history':
        return {'': [dict(d, arm=arm) for d in r['link_history_decisions']]}
    out = {'decisions': [dict(d, arm=arm, delivered=int((d['seed'], d['pid']) in N.DELIVERED))
                         for d in N.CALIB_ALL]}
    if cfg.get('_log_routes'):
        out['routes'] = [dict(x, seed=seed) for x in cfg['_log_routes']]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name', choices=SPEC)
    ap.add_argument('--scenes', type=int)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    arm_list, seeds = SPEC[a.name]
    os.makedirs(os.path.join(HERE, 'runs'), exist_ok=True)
    files = {}
    with Pool(a.jobs) as pool:
        for out in pool.imap(job, [(a.name, x, s) for x in arm_list for s in seeds[:a.scenes]]):
            for kind, rows in out.items():
                if kind not in files:
                    f = open(os.path.join(HERE, 'runs', a.name + ('_' + kind if kind else '') + '.csv'), 'w', newline='')
                    w = csv.DictWriter(f, {'decisions': DECISION, 'routes': ROUTE, '': HISTORY}[kind],
                                       extrasaction='ignore', lineterminator='\n')
                    w.writeheader()
                    files[kind] = (f, w)
                files[kind][1].writerows(rows)
                files[kind][0].flush()
    for f, _ in files.values():
        print('wrote', os.path.relpath(f.name))


if __name__ == '__main__':
    main()
