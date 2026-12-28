"""Check that the simulator reproduces the released results.

Reruns the first scenes of each group and compares every metric with the rows in
../results; a difference above 1e-9 in relative terms is reported.

Usage:
  python3 verify.py                          one scene of every group
  python3 verify.py reference change         one scene of the named groups
  python3 verify.py reference --scenes 30    all scenes
"""
import argparse
import csv
import math
import os
from multiprocessing import Pool

from run import HERE, arms, episode, tasks


def same(a, b):
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('groups', nargs='*')
    ap.add_argument('--scenes', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    bad = total = 0
    with Pool(a.jobs) as pool:
        for g in a.groups or arms.GROUPS:
            with open(os.path.join(HERE, '..', 'results', f'{g}.csv'), newline='') as f:
                ref = {(r['tag'], int(r['seed'])): r for r in csv.DictReader(f)}
            n = wrong = 0
            for row in pool.imap_unordered(episode, tasks(g, a.scenes)):
                r = ref[(row['tag'], row['seed'])]
                diff = [k for k, v in r.items() if k not in ('tag', 'seed') and v != '' and not same(row[k], v)]
                n += 1
                if diff:
                    wrong += 1
                    print(f'  DIFFERENT {g} {row["tag"]} scene {row["seed"]}: '
                          + ', '.join(f'{k} {row[k]} vs {r[k]}' for k in diff[:4]), flush=True)
            print(f'{g}: {n - wrong} of {n} episodes reproduced', flush=True)
            bad += wrong
            total += n
    print(f'TOTAL: {total - bad} of {total} episodes reproduced')
    raise SystemExit(bad > 0)


if __name__ == '__main__':
    main()
