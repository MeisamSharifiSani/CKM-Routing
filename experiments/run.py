"""Run the simulated arms of the paper (arms.py) and write one row per episode.

Usage:
  python3 run.py --list                      groups, arms, and number of episodes
  python3 run.py reference                   one group on all of its scenes
  python3 run.py reference --scenes 2        the first two scenes only
  python3 run.py all --jobs 8                everything, on eight processes

Rows go to runs/<group>.csv; a stopped run resumes where it ended. The rows used
in the paper are in ../results and are never overwritten. One episode takes about
ten seconds on one core.
"""
import argparse
import csv
import os
import sys
from multiprocessing import Pool

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, '..', 'simulator')]

import arms  # noqa: E402

COLUMNS = ['tag', 'seed', 'pdr', 'crit_pdr', 'cert_rate', 'false_cert', 'false_cert_i', 'cert_undeliv',
           'dup_rate', 'delay', 'sum_delay', 'energy_J', 'n_delivered', 'offered', 'critical_offered',
           'ctrl_bytes', 'map_ctrl_bytes', 'pilot_upload_bytes', 'ctrl_airtime_s', 'imbalance',
           'n_tx', 'n_copies', 'hops_total', 'n_meas']


def episode(task):
    group, tag, scheme, overrides, seed = task
    import netsim as N
    cfg, policy = arms.build(scheme, overrides, seed, N)
    r = N.run_episode(cfg, seed, policy)
    if not cfg.get('intf'):
        r['false_cert_i'] = ''         # defined under co-channel interference only
    return dict({k: r[k] for k in COLUMNS if k in r}, tag=tag, seed=seed)


def tasks(group, scenes=None, done=()):
    arm_list, seeds = arms.GROUPS[group]
    return [(group, t, s, o, seed) for seed in seeds[:scenes] for t, s, o in arm_list if (t, seed) not in done]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('groups', nargs='*', help='group names, or "all"')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--scenes', type=int, help='use only the first SCENES scenes')
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    ap.add_argument('--out', default=os.path.join(HERE, 'runs'))
    a = ap.parse_args()
    if a.list or not a.groups:
        for g, (arm_list, seeds) in arms.GROUPS.items():
            print(f'{g} ({len(arm_list)} arms x {len(seeds)} scenes): ' + ', '.join(x[0] for x in arm_list))
        return
    groups = list(arms.GROUPS) if a.groups == ['all'] else a.groups
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.jobs) as pool:
        for g in groups:
            path = os.path.join(a.out, f'{g}.csv')
            done = set()
            if os.path.exists(path):
                with open(path, newline='') as f:
                    done = {(r['tag'], int(r['seed'])) for r in csv.DictReader(f)}
            todo = tasks(g, a.scenes, done)
            new = not os.path.exists(path)
            with open(path, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=COLUMNS)
                if new:
                    w.writeheader()
                for i, row in enumerate(pool.imap_unordered(episode, todo), 1):
                    w.writerow(row)
                    f.flush()
                    print(f'{g} {i}/{len(todo)}  {row["tag"]}  scene {row["seed"]}  PDR {row["pdr"]:.3f}', flush=True)


if __name__ == '__main__':
    main()
