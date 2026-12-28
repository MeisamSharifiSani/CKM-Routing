"""Conventions of the paper: rates are scene means with 95% t intervals; the
guarantee shares, delay, energy, and control overhead are ratios of totals over
the scenes; comparisons are paired over the scenes."""
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
RESULTS = os.environ.get('RESULTS', os.path.join(ROOT, 'results'))
BOOT = 20000


def load(name):
    return pd.read_csv(os.path.join(RESULTS, name + '.csv'))


def arm(data, tag):
    g = data[data.tag == tag].sort_values('seed').reset_index(drop=True)
    if g.empty:
        raise KeyError(tag)
    return g


def ci(x):
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


def share(g, col='false_cert'):
    """Unwarranted share (%): false certificates over certificates, pooled."""
    issued = (g.cert_rate * g.critical_offered).sum()
    return 100 * (g[col] * g.critical_offered).sum() / issued if issued else np.nan


def summary(g):
    out = dict(pdr=g.pdr.mean(), pdr_ci=ci(g.pdr), cert=g.cert_rate.mean(),
               false_pct=100 * g.false_cert.mean(), false_ci=100 * ci(g.false_cert), unw_pct=share(g))
    if 'cert_undeliv' in g:
        c = g.cert_rate * g.critical_offered
        out['undel_pct'] = 100 * (g.cert_undeliv * c).sum() / c.sum() if c.sum() else np.nan
    if 'dup_rate' in g:
        out['dup'] = g.dup_rate.mean()
    if 'sum_delay' in g and g.sum_delay.notna().all():
        out['delay'] = g.sum_delay.sum() / g.n_delivered.sum()
    if 'ctrl_bytes' in g and g.ctrl_bytes.notna().all():
        out['ctrl'] = g.ctrl_bytes.sum() / g.offered.sum()
    if g.get('energy_J') is not None and g.energy_J.notna().all():
        out['mJ'] = 1000 * g.energy_J.sum() / g.n_delivered.sum()
    return pd.Series(out)


def table(data, tags, columns=None):
    t = pd.DataFrame({k: summary(arm(data, k)) for k in tags}).T
    return (t[columns] if columns else t).round(4).to_string()


def ttest(a, b, col='pdr'):
    """Paired difference a - b in points, t statistic, p value, effect size."""
    d = 100 * (a[col] - b[col])
    t, p = stats.ttest_rel(a[col], b[col])
    return d.mean(), d.mean() - ci(d), d.mean() + ci(d), t, p, d.mean() / d.std(ddof=1)


def compare(label, a, b, cols=('pdr', 'false_cert', 'cert_rate')):
    parts = []
    for c in cols:
        d, lo, hi, _, p, _ = ttest(a, b, c)
        parts.append(f'{c} {d:+.2f} [{lo:+.2f}, {hi:+.2f}] p={p:.2g}')
    print(f'  {label}: ' + '   '.join(parts))


def share_difference(a, b, col='false_cert', seed=1):
    """Difference of the unwarranted shares (points) with a scene-bootstrap interval."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), (BOOT, len(a)))

    def boot(g):
        c = g.critical_offered.to_numpy()
        return 100 * (g[col].to_numpy() * c)[idx].sum(1) / (g.cert_rate.to_numpy() * c)[idx].sum(1)
    d = boot(a) - boot(b)
    return share(a, col) - share(b, col), np.percentile(d, 2.5), np.percentile(d, 97.5)


def title(text):
    print(f'\n=== {text}')
