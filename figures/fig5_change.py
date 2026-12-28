"""Fig. 5: false certifications and delivery per window of 100 slots when new
structures appear at slot 700. Bands: 95% scene-bootstrap intervals."""
import matplotlib.pyplot as plt
import numpy as np

import style as M
from stats import load

RNG = np.random.default_rng(20261120)
W, T0, T1, TE = 100, 300, 1500, 700
# arm, label, marker, color (Okabe-Ito), line style, band
ARMS = [('pe_dar', 'PE-DAR', 's', '#D55E00', '--', False),
        ('point_estimate', 'Point estimate', 'o', '#CC79A7', (0, (4, 2)), False),
        ('no_reports', 'Proposed, no reports', 'D', '#0072B2', '-.', True),
        ('agent_reports', 'Proposed, agent-read reports', '*', 'k', '-', True)]

c = load('change_decisions')
c['bad'] = ((c.cert == 1) & (c.true_prob < 0.70)).astype(float)
c = c[(c.t >= T0) & (c.t < T1)].copy()
c['w'] = ((c.t - T0) // W).astype(int)

fig, axs = plt.subplots(2, 1, figsize=(M.W1, 2.3 * M.H1), sharex=True)
for arm, lab, mk, col, ls, band in ARMS:
    g = c[c.arm == arm]
    for a, m in zip(axs, ('bad', 'delivered')):
        tab = g.groupby(['w', 'seed'])[m].agg(['sum', 'count']).unstack('seed').fillna(0)
        S, Nn = tab['sum'].values, tab['count'].values
        x = T0 + W * (tab.index.values + 0.5)
        y = S.sum(1) / Nn.sum(1)
        a.plot(x, 100 * y, color=col, ls=ls, lw=0.9, marker=mk, mfc='white',
               ms=5.5 if mk == '*' else 3.6, mew=0.8, label=lab, zorder=3)
        if band:
            idx = RNG.integers(0, S.shape[1], (2000, S.shape[1]))
            bs = S[:, idx].sum(2) / np.maximum(Nn[:, idx].sum(2), 1)
            a.fill_between(x, 100 * np.percentile(bs, 2.5, 1), 100 * np.percentile(bs, 97.5, 1),
                           color=col, alpha=0.15, lw=0)
titles = ('(a) False certifications', '(b) Delivery')
for a, t in zip(axs, titles):
    a.axvline(TE, color='0.35', lw=0.8, ls=':')
    a.grid(alpha=0.35, ls=':')
    a.set_title(t, loc='left', fontsize=M.BASE_SIZE, pad=2)
axs[0].set_ylabel('Per packet (%)')
axs[1].set_ylabel('Delivered (%)')
axs[1].set_xlabel('Time (slots)')
axs[1].set_xlim(T0, T1)
axs[1].set_xticks([300, 700, 1100, 1500])
axs[0].set_ylim(0, 30)
axs[0].set_yticks([0, 10, 20, 30])
axs[1].set_ylim(60, 100)
axs[1].set_yticks([60, 70, 80, 90, 100])
h, l = axs[0].get_legend_handles_labels()
fig.subplots_adjust(top=0.855, hspace=0.25)
fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 1.0), bbox_transform=fig.transFigure,
           ncol=M.LEGEND_NCOL, borderaxespad=0.0)
fig.align_ylabels(axs)
M.save(fig, 'fig_event')
