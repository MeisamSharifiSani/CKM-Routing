"""Print the tables and statistics of the Supplementary Material that come from the
final simulator. Appendices B.3, B.5, B.6, D.1, D.2, D.4 to D.7, D.12, and the last
paragraph of D.8 come from ../earlier_simulator (see its README).

Usage: python3 supplementary.py [b4 b7 c2 c4 c5 locations d3 d10 d11 d14]
"""
import sys

import pandas as pd

from stats import arm, compare, load, share_difference, table, title

COLS = ['pdr', 'cert', 'false_pct', 'unw_pct', 'dup', 'mJ']


def tags(d):
    return list(dict.fromkeys(d.tag))


def proposed():
    return arm(load('reference'), 'proposed')


def b4():
    title('B.4: per-hop penalty')
    for name in ('hop_penalty_heldout', 'hop_penalty'):
        d = load(name)
        print(name)
        print(table(d, tags(d), ['pdr', 'cert', 'mJ']))
        print('transmissions per packet:', {t: round(float((arm(d, t).n_tx / arm(d, t).offered).mean()), 2) for t in tags(d)})


def b7():
    title('B.7: signaling of certification (30 evaluation scenes)')
    r = load('calibration_routes')
    r = r[r.seed < 11030]
    needs = (r[['prod', 'union']].max(axis=1) >= 0.70) & (r.union < 0.70)
    g = proposed()
    print(f'{len(r)} route evaluations; the source asks for the sign test in {needs.sum()} ({100 * needs.mean():.1f}%), '
          f'which certifies {(needs & (r.assoc == 1)).sum()}; {needs.sum() * 96 / g.offered.sum():.1f} B per packet')
    for name in ('proposed', 'pe_dar'):
        x = arm(load('reference'), name)
        print(f'  {name}: map dissemination {x.map_ctrl_bytes.sum() / x.offered.sum():.1f}, '
              f'pilot reports {x.pilot_upload_bytes.sum() / x.offered.sum():.1f} B per packet')


def c2():
    title('C.2: sensitivity to the method parameters')
    d = load('sensitivity')
    for t in tags(d):
        compare(t, arm(d, t), proposed())


def c4():
    title('C.4: reliability target')
    d = pd.concat([load('reliability_target'), load('reference'), load('risk_coverage')])
    print(table(d, ['proposed', 'proposed_R0.9', 'proposed_R0.95',
                    'pe_dar_copy_t0.7', 'pe_dar_copy_R0.9', 'pe_dar_copy_R0.95'], COLS))
    for a, b in (('proposed', 'pe_dar_copy_t0.7'), ('proposed_R0.9', 'pe_dar_copy_R0.9'), ('proposed_R0.95', 'pe_dar_copy_R0.95')):
        print(f'  {b} - {a}: %.1f [%.1f, %.1f] points' % share_difference(arm(d, b), arm(d, a)))


def c5():
    title('C.5: certification layer on the routes of other schemes')
    d = load('certification_layer')
    print(table(d, tags(d), COLS))
    compare('layer on PE-DAR - proposed', arm(d, 'layer_pe_dar'), proposed())


def locations():
    title('Section V-A: location error of the claims (standard deviation per axis, m; reference 15)')
    d, ref = load('location_error'), {'static': proposed(), 'change': arm(load('ablation'), 'change_proposed')}
    for t in tags(d):
        compare(t, arm(d, t), ref[t.split('_')[0]])


def d3():
    title('D.3: external interference, proposed - PE-DAR')
    d = load('robustness')
    for t in tags(d):
        if t.startswith('interference') and t.endswith('proposed'):
            compare(t[:-9], arm(d, t), arm(d, t[:-8] + 'pe_dar'), ('pdr',))
    title('D.8: correlated fading, proposed - PE-DAR')
    for r in ('0.15', '0.9'):
        compare(r, arm(d, f'fading{r}_proposed'), arm(d, f'fading{r}_pe_dar'), ('pdr',))


def d10():
    title('D.10: mixed traffic')
    d = load('robustness')
    for p in ('0.5', '0.2'):
        x, y = arm(d, f'mixed{p}_proposed'), arm(d, f'mixed{p}_pe_dar')
        print(table(d, [f'mixed{p}_proposed'], ['mJ', 'delay']))
        compare(f'critical delivery, {p}', x, y, ('crit_pdr',))


def d11():
    title('D.11: forgetting over a longer mission')
    for name in ('forgetting_heldout', 'forgetting'):
        d = load(name)
        print(table(d, tags(d), ['pdr', 'cert', 'unw_pct', 'mJ']))
    x, y, z = (arm(d, t) for t in ('gamma0.9', 'gamma1.0', 'pe_dar'))
    print('  share, 0.9 - 1.0: %.2f [%.2f, %.2f] points' % share_difference(x, y))
    compare('gamma 0.9 - 1.0', x, y)
    compare('gamma 0.9 - PE-DAR', x, z, ('pdr',))


def d14():
    title('D.14: mobility, censored pilots, and repeated measurements')
    m = load('mobility')
    for k in ('smooth_gm', 'waypoint'):
        compare(f'{k}, proposed - PE-DAR', arm(m, f'{k}_proposed'), arm(m, f'{k}_pe_dar'), ('pdr',))
    p = load('pilots')
    for t in tags(p):
        compare(f'{t} - reference', arm(p, t), proposed())
    h = load('link_history')
    for name, g in h.groupby('arm', sort=False):
        low = g.min_prior_measurements < 5
        print(f'  {name}: unwarranted {100 * g[low].route_violated.mean():.2f}% with a hop measured fewer than five times, '
              f'{100 * g[~low].route_violated.mean():.2f}% otherwise; the former carry {100 * low[g.route_violated == 1].mean():.1f}% of the violations')


SECTIONS = dict(b4=b4, b7=b7, c2=c2, c4=c4, c5=c5, locations=locations, d3=d3, d10=d10, d11=d11, d14=d14)

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    for s in sys.argv[1:] or SECTIONS:
        SECTIONS[s]()
