"""Print the statistics of the Supplementary Material that come from the studies in
this folder, from their results/ files.

Usage: python3 summarize.py
"""
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'analysis'))
from stats import arm, compare, table, title, ttest  # noqa: E402

COLS = ['pdr', 'cert', 'false_pct', 'unw_pct', 'mJ']


def load(path, key='arm', scen=None):
    d = pd.read_csv(os.path.join(HERE, path))
    if key != 'tag' and key in d:
        d['tag'] = d[key] if scen is None else d[scen] + '_' + d[key]
    return d


def tags(d):
    return list(dict.fromkeys(d.tag))


def main():
    pd.set_option('display.width', 200)
    title('B.3, D.8 (last paragraph), D.12: route_calculus')
    d = load('route_calculus/results/evaluation.csv', 'tag')
    print(table(d, tags(d), COLS))
    for t in ('pilots_per_attempt', 'sign_test_without_kernel', 'spread0.55'):
        compare(f'{t} - reference', arm(d, t), arm(d, 'reference'))

    title('B.6: shortest path against the best route (optimality_gap)')
    d = pd.read_csv(os.path.join(HERE, 'optimality_gap/results/evaluation.csv'))
    for m, g in d.groupby('mode'):
        gap, same = 100 * (g.best_exact - g.p1_exact), 100 * (g.bestH_exact - g.p1_exact)
        print(f'  {m}: {len(g)} decisions, {g.seed.nunique()} scenes, exhaustive {100 * g.exhaustive.mean():.1f}%, '
              f'optimal {100 * (gap < 1e-4).mean():.1f}%, gap mean {gap.mean():.2f} median {gap.median():.2f} '
              f'p90 {gap.quantile(0.9):.2f} max {gap.max():.2f}, uncapped mean {gap[g.exhaustive == 1].mean():.2f}, '
              f'hops {g.p1_h.mean():.2f}/{g.best_h.mean():.2f}; same hop count: optimal {100 * (same < 1e-4).mean():.1f}%, '
              f'max {same.max():.2f}; realized {100 * (g.best_true - g.p1_true).mean():.2f}')

    title('D.1: joint residual model')
    d = load('joint_residual_model/kernel_estimation/results/evaluation.csv', 'tag')
    print(table(d, tags(d), COLS))
    for k in 'ge':
        compare(f'{k}: joint - independent', arm(d, f'{k}_joint'), arm(d, f'{k}_indep'))
    for k in ('gaussian', 'exponential'):
        d = load(f'joint_residual_model/results/episodes_{k}.csv')
        print(k)
        print(table(d, tags(d), COLS))

    d = pd.read_csv(os.path.join(HERE, 'joint_residual_model/results/records_gaussian.csv'))
    d = d[(d.arm == 'proposed_corr_full') & (d.cert == 1)]
    t = d.groupby(pd.cut(d.bound, [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0001], right=False), observed=True)
    err = (t.size() * (t.true_prob.mean() - t.bound.mean()).abs()).sum() / len(d)
    print(f'calibration error of the joint model, Gaussian kernel: {err:.4f}')

    title('D.2: claims at the measured extraction accuracy')
    d = load('extraction_accuracy/results/evaluation.csv')
    for s in ('ref', 'change'):
        compare(f'{s}: measured - reference extractor', arm(d, f'ext_{s}'), arm(d, f'tmpl_{s}'), ('pdr',))

    title('D.4: queue-aware cost and joint choice of the second route')
    d = load('queue_aware_routing/results/evaluation.csv', scen='scen')
    for s in ('ref', 'n70', 'load', 'obs'):
        for v in ('q0.5', 'joint'):
            compare(f'{s}: {v} - base', arm(d, f'{s}_{v}'), arm(d, f'{s}_base'), ('pdr', 'cert_rate'))
        print(f'     delay {table(d, [f"{s}_base", f"{s}_q0.5"], ["pdr", "delay"])}')

    title('D.5: audit-triggered refresh')
    d = load('audit_refresh/results/evaluation.csv', scen='scen')
    for s in ('ref', 'change'):
        for v in ('fix30', 'fix15'):
            compare(f'{s}: triggered - {v}', arm(d, f'{s}_vr0.5'), arm(d, f'{s}_{v}'), ('pdr', 'false_cert'))
        n = arm(d, f'{s}_vr0.5').n_refresh.mean() / arm(d, f'{s}_fix15').n_refresh.mean()
        print(f'     refreshes against the 15-slot interval: {100 * (n - 1):+.0f}%')

    title('D.6: re-certification at a break')
    d = load('recertification/results/evaluation.csv', scen='scen')
    for s in ('ref', 'fast', 'slow30', 'change'):
        b, r = arm(d, f'{s}_base'), arm(d, f'{s}_local')
        p = ttest(r, b, 'deliv_brk')[4]
        print(f'  {s}: breaks {100 * b.brk_rate.mean():.1f}% of certified routes, delivery of their packets '
              f'{100 * b.deliv_brk.mean():.0f} -> {100 * r.deliv_brk.mean():.0f}% (scene means), p={p:.1e}')
        compare(f'{s}: re-certification - base', r, b, ('pdr',))

    r = d[d.arm == 'local']
    print(f'  reissued guarantees {r.rc_n.sum():.0f}, unwarranted {100 * r.rc_bad.sum() / r.rc_n.sum():.1f}%')

    title('D.7: non-negative field')
    d = load('nonnegative_field/results/episodes.csv')
    print(table(d, tags(d), COLS))
    for v in ('nnmap', 'clip'):
        compare(f'{v} - base', arm(d, v), arm(d, 'base'))
    r = pd.read_csv(os.path.join(HERE, 'nonnegative_field/results/records.csv'))
    c = r[(r.cert == 1)]
    print('  certified routes below their bound (%):', (100 * (c.true_prob < c.bound).groupby(c.arm).mean()).round(2).to_dict())


if __name__ == '__main__':
    main()
