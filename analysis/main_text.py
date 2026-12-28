"""Print every table and statistic of Section V of the paper from ../results.

Usage: python3 main_text.py [table3 table4 sweeps change calibration
                             risk_coverage table5 table6 contention]
"""
import sys

import numpy as np
import pandas as pd

from stats import arm, compare, load, share, share_difference, table, title, ttest

R_MIN = 0.70


def holm(pvalues):
    """Holm-adjusted p values."""
    order = np.argsort(pvalues)
    adj, run = np.empty(len(pvalues)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(pvalues) - k) * pvalues[i])
        adj[i] = min(run, 1.0)
    return adj


def table3():
    title('Table III: reference operating point')
    d = load('reference')
    tags = list(dict.fromkeys(d.tag))
    print(table(d, tags))
    print('(GPSR, AODV, OLSR, and SLS issue no guarantee; their guarantee columns are not reported)')
    ours = arm(d, 'proposed')
    diff, lo, hi, t, p, dz = ttest(ours, arm(d, 'pe_dar'))
    wins = int((ours.pdr > arm(d, 'pe_dar').pdr).sum())
    print(f'proposed - pe_dar: {diff:.1f} [{lo:.1f}, {hi:.1f}] points, t(29)={t:.2f}, p={p:.2g}, '
          f'd_z={dz:.2f}, higher in {wins} of 30 scenes')
    fam = []
    for tag in tags:
        if tag == 'proposed':
            continue
        fam.append((tag, 'pdr', *ttest(ours, arm(d, tag))[0:5:4]))
        if tag not in ('gpsr', 'aodv', 'olsr', 'sls', 'etx'):
            fam.append((tag, 'false_cert', *ttest(ours, arm(d, tag), 'false_cert')[0:5:4]))
    adj = holm(np.array([x[3] for x in fam]))
    print(f'family of {len(fam)} tests (proposed minus scheme, points; p; Holm-adjusted p)')
    for x, q in zip(fam, adj):
        print(f'  {x[0]:18s} {x[1]:10s} {x[2]:+7.2f}  p={x[3]:.2g}  {q:.2g}')
    compare('measurement_only - pe_dar', arm(d, 'measurement_only'), arm(d, 'pe_dar'))
    compare('self_evaluated - measurement_only', arm(d, 'self_evaluated'), arm(d, 'measurement_only'))
    compare('proposed - self_evaluated', ours, arm(d, 'self_evaluated'))
    compare('lost guarantees, proposed - pe_dar', ours, arm(d, 'pe_dar'), ('cert_undeliv',))
    f = load('factorial')
    compare('second copy of the proposed framework', ours, arm(f, 'route_predictive_cert_predictive_nocopy'))
    compare('second copy of PE-DAR', arm(load('risk_coverage'), 'pe_dar_copy_t0.7'), arm(d, 'pe_dar'))


def table4():
    title('Table IV(a): route metric x certificate')
    f = load('factorial')
    print(table(f, list(dict.fromkeys(f.tag)), ['pdr', 'cert', 'unw_pct', 'mJ']))
    c = {k: arm(f, f'route_{k[0]}_cert_{k[1]}_copy') for k in
         (('predictive', 'predictive'), ('point', 'predictive'), ('predictive', 'point'), ('point', 'point'))}
    pp, mp, pm, mm = c.values()
    compare('certificate, predictive route', pp, pm)
    compare('certificate, point route', mp, mm)
    compare('route metric, predictive certificate', pp, mp)
    compare('copy, point route', mp, arm(f, 'route_point_cert_predictive_nocopy'), ('pdr',))
    title('Table IV(b): removal of one capability')
    a, ours = load('ablation'), arm(load('reference'), 'proposed')
    for tag in ('no_reports', 'uninformative_prior', 'frozen_record', 'no_audit', 'point_estimate_probing'):
        compare(tag, arm(a, tag), ours)
    compare('no reports, mid-mission change', arm(a, 'change_no_reports'), arm(a, 'change_proposed'))


def sweeps():
    ref = load('reference')
    for name, base, suffix in (('obsolescence', 0.5, 'rho'), ('arq', 4, 'K'), ('swarm_size', 50, 'N')):
        title({'obsolescence': 'Fig. 3: map obsolescence', 'arq': 'Fig. 4: attempts per hop',
               'swarm_size': 'Section V-D: swarm size'}[name])
        d = load(name)
        d[['scheme', 'x']] = d.tag.str.rsplit('_', n=1, expand=True)
        d['x'] = d.x.str.replace(suffix, '').astype(float)
        m = ref[ref.tag.isin(d.scheme.unique())].copy()
        m['scheme'], m['x'] = m.tag, float(base)
        d = pd.concat([d, m])
        for col, scale in (('pdr', 1), ('false_cert', 100), ('cert_rate', 1)):
            print(col, '(%)' if scale == 100 else '')
            print((scale * d.pivot_table(index='x', columns='scheme', values=col)).round(3).to_string())
        t = d.groupby(['x', 'scheme'])[['sum_delay', 'n_delivered']].sum()
        print('delay (slots)')
        print((t.sum_delay / t.n_delivered).unstack().round(1).to_string())
        for x, g in d.groupby('x'):
            best = max(('pe_gr', 'pe_dar', 'pe_bn'), key=lambda s: g[g.scheme == s].pdr.mean())
            pick = lambda s: g[g.scheme == s].sort_values('seed').reset_index(drop=True)
            for s in dict.fromkeys((best, 'pe_dar')):
                compare(f'{suffix}={x:g}, proposed - {s}', pick('proposed'), pick(s), ('pdr',))


def change():
    title('Section V-F: structures that appear at slot 700')
    d = load('change')
    ours = arm(d, 'agent_reports')
    for tag in dict.fromkeys(d.tag):
        g = arm(d, tag)
        print(f'  {tag:24s} PDR {g.pdr.mean():.3f}  false cert. {100 * g.false_cert.mean():.2f}%  unwarranted {share(g):.2f}%')
    for tag in ('pe_dar', 'point_estimate', 'no_reports'):
        compare(f'agent_reports - {tag}', ours, arm(d, tag), ('pdr', 'false_cert'))
    compare('statistical_reports - no_reports', arm(d, 'statistical_reports'), arm(d, 'no_reports'), ('false_cert',))
    compare('agent_reports_delay400 - no_reports', arm(d, 'agent_reports_delay400'), arm(d, 'no_reports'), ('false_cert',))
    r = load('change_decisions')
    r['bad'] = 100.0 * ((r.cert == 1) & (r.true_prob < R_MIN))
    r['window'] = r.t // 100 * 100
    print('unwarranted guarantees per mission-critical packet (%), by window of 100 slots')
    print(r[(r.t >= 600) & (r.t < 1500)].pivot_table(index='window', columns='arm', values='bad').round(1).to_string())


def calibration():
    title('Section V-G: calibration and validity of the bound, 60 scenes')
    d = load('calibration_decisions').dropna(subset=['bound', 'true_prob'])
    edges = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0001]
    for name in ('proposed', 'point_estimate'):
        g = d[(d.arm == name) & (d.cert == 1)].copy()
        g['bin'] = pd.cut(g.bound, edges, right=False)
        t = g.groupby('bin', observed=True).agg(routes=('bound', 'size'), predicted=('bound', 'mean'),
                                                realized=('true_prob', 'mean'), delivered=('delivered', 'mean'))
        err = (t.routes * (t.realized - t.predicted).abs()).sum() / t.routes.sum()
        print(f'{name}: {len(g)} certified routes, coverage {d[d.arm == name].cert.mean():.3f}, calibration error {err:.3f}')
        print(t.round(3).to_string())
    g = d[(d.arm == 'proposed') & (d.cert == 1)]
    bad = g.true_prob < g.bound
    scene = bad.groupby(g.seed).agg(['sum', 'size'])
    idx = np.random.default_rng(20261217).integers(0, len(scene), (20000, len(scene)))
    rate = scene['sum'].to_numpy()[idx].sum(1) / scene['size'].to_numpy()[idx].sum(1)
    per = 100 * scene['sum'] / scene['size']
    print(f'violations {100 * bad.mean():.2f}% [{100 * np.percentile(rate, 2.5):.2f}, {100 * np.percentile(rate, 97.5):.2f}], '
          f'median shortfall {(g.bound - g.true_prob)[bad].median():.2f}, per scene median {per.median():.1f}%, max {per.max():.1f}%, '
          f'unwarranted {100 * (g.true_prob < R_MIN).mean():.2f}%')
    r = load('calibration_routes')
    m = r[r.H > 1]
    cert, prod = m.value >= R_MIN, np.maximum(m['prod'], m.union) >= R_MIN
    print(f'multi-hop routes: sign test holds on {100 * m.assoc.mean():.1f}%, on {100 * m[cert].assoc.mean():.1f}% of the certified; '
          f'certified {100 * cert.mean():.1f}%, with the product on all {100 * prod.mean():.1f}%')
    print('sign test by hop count (%):', (100 * r.groupby('H').assoc.mean()).round(1).to_dict())


SWEEPS = {'lcb': ['lcb_k0.25', 'lcb_k0.5', 'lcb_k0.75', 'lcb_k1.0'],
          'point_estimate': ['point_estimate'] + [f'point_estimate_t{t}' for t in (0.8, 0.9, 0.95, 0.97, 0.99)],
          'pe_dar_copy': [f'pe_dar_copy_t{t}' for t in (0.7, 0.8, 0.9, 0.97)],
          'etx_copy': ['etx_copy_t0.8', 'etx_copy_t0.9', 'etx_copy_t0.97']}


def curves(channel):
    """Operating points of Fig. 7 on one channel."""
    if channel == 'synthetic':
        d = pd.concat([load('reference'), load('risk_coverage'), load('ablation').query("tag == 'point_estimate'")])
        first = 'etx_copy'
    else:
        d = pd.concat([load('ray_traced'), load('ray_traced_risk_coverage')])
        first = 'etx_copy_t0.7'
    return d, dict(SWEEPS, etx_copy=[first] + SWEEPS['etx_copy'])


def risk_coverage(boot=10000):
    for channel in ('synthetic', 'ray-traced'):
        title(f'Fig. 7: risk-coverage, {channel} channel')
        d, families = curves(channel)
        idx = np.vstack([np.arange(30), np.random.default_rng(20261212).integers(0, 30, (boot, 30))])

        def pooled(tag):
            g = arm(d, tag)
            c = g.critical_offered.to_numpy()
            cert = (g.cert_rate.to_numpy() * c)[idx].sum(1)
            return cert / c[idx].sum(1), 100 * (g.false_cert.to_numpy() * c)[idx].sum(1) / cert
        cov0, unw0 = pooled('proposed')
        print('  proposed sweep:', ', '.join(
            f'{t}: {pooled(t)[0][0]:.3f}, {pooled(t)[1][0]:.2f}%' for t in
            ['proposed_t0.65', 'proposed'] + [f'proposed_t{x}' for x in (0.75, 0.8, 0.85, 0.9)]))
        for name, tags in families.items():
            pts = [pooled(t) for t in tags]
            print(f'  {name}: ' + ', '.join(f'{t}: {p[0][0]:.3f}, {p[1][0]:.2f}%' for t, p in zip(tags, pts)))
            cov, unw = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            diff = np.full(boot + 1, np.nan)
            for b in range(boot + 1):     # log-linear interpolation at the coverage of the proposed rule
                o = np.argsort(cov[:, b])
                x, y = cov[o, b], np.log(np.maximum(unw[o, b], 1e-6))
                if x[0] <= cov0[b] <= x[-1]:
                    diff[b] = unw0[b] - np.exp(np.interp(cov0[b], x, y))
            ok = diff[1:][~np.isnan(diff[1:])]
            if np.isnan(diff[0]) or len(ok) < 0.95 * boot:
                print('     does not reach the coverage of the proposed rule')
            else:
                print(f'     at coverage {cov0[0]:.3f}: {unw0[0] - diff[0]:.2f}% against {unw0[0]:.2f}%, difference '
                      f'{diff[0]:+.2f} [{np.percentile(ok, 2.5):+.2f}, {np.percentile(ok, 97.5):+.2f}] points')


def table5():
    title('Table V: ray-traced channel (synthetic columns: Tables III and IV)')
    d = load('ray_traced')
    print(table(d, list(dict.fromkeys(d.tag)), ['pdr', 'cert', 'unw_pct', 'mJ']))
    for tag in ('pe_dar', 'etx'):
        compare(f'proposed - {tag}', arm(d, 'proposed'), arm(d, tag), ('pdr',))


def table6():
    title('Table VI: robustness')
    ref = load('reference')
    d = pd.concat([ref[ref.tag.isin(['proposed', 'pe_dar'])], load('robustness'), load('mobility'), load('pilots')])
    print(table(d, list(dict.fromkeys(d.tag)), ['pdr', 'cert', 'false_pct', 'unw_pct', 'mJ']))
    for tag in ('fading0.15_proposed', 'fading0.9_proposed', 'rician10_proposed', 'mixed0.5_proposed', 'mixed0.2_proposed'):
        compare(f'{tag} - reference', arm(d, tag), arm(ref, 'proposed'))


def contention():
    title('Section V-I and SM Table D.13: contention (scored with interference)')
    d = load('contention')
    for load_ in (0.25, 0.5, 1.0):
        ours = arm(d, f'proposed_load{load_}')
        for name in ('proposed', 'etx_copy', 'etx_copy_t0.99'):
            g = arm(d, f'{name}_load{load_}')
            # delay per episode weighted by deliveries is the ratio of totals
            delay = (g.delay * g.n_delivered).sum() / g.n_delivered.sum()
            print(f'  load {load_:<5g}{name:16s} PDR {g.pdr.mean():.3f}  cert. {g.cert_rate.mean():.2f}  '
                  f'unwarranted {share(g, "false_cert_i"):.1f}%  delay {delay:.1f}')
            if name != 'proposed':
                compare(f'proposed - {name}', ours, g, ('pdr', 'false_cert_i'))
                print('     difference of the unwarranted shares: %+.1f [%+.1f, %+.1f]'
                      % share_difference(ours, g, 'false_cert_i'))


SECTIONS = dict(table3=table3, table4=table4, sweeps=sweeps, change=change, calibration=calibration,
                risk_coverage=risk_coverage, table5=table5, table6=table6, contention=contention)

if __name__ == '__main__':
    pd.set_option('display.width', 200)
    for s in sys.argv[1:] or SECTIONS:
        SECTIONS[s]()
