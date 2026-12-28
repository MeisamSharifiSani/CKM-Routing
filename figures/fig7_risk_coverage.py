"""Fig. 7: unwarranted share against coverage as the certification parameter of each
rule is varied, on the synthetic and the ray-traced channel. Filled markers: reference
settings. Error bars: 95% scene-bootstrap intervals."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np

import style as M
from main_text import curves

RNG = np.random.default_rng(20261212)
B = 5000
# label, tags, index of the reference setting, color (Okabe-Ito), marker, line style
SERIES = [
    ('Proposed', ['proposed_t0.65', 'proposed'] + [f'proposed_t{t}' for t in (0.75, 0.8, 0.85, 0.9)],
     1, '#000000', '*', '-'),
    ('LCB rule', [f'lcb_k{k}' for k in (0.25, 0.5, 0.75, 1.0)], 1, '#0072B2', 'D', '--'),
    ('PE-DAR + copy', [f'pe_dar_copy_t{t}' for t in (0.7, 0.8, 0.9, 0.97)], 0, '#D55E00', 's', ':'),
    ('ETX + copy', ['etx_copy'] + [f'etx_copy_t{t}' for t in (0.8, 0.9, 0.97)], 0, '#009E73', '^', '-.'),
    ('Point estimate', ['point_estimate'] + [f'point_estimate_t{t}' for t in (0.8, 0.9, 0.95, 0.97, 0.99)],
     0, '#CC79A7', 'o', (0, (1, 1))),
]
SINGLE = [(r'Conf. $\delta=0.1$', 'confidence_d0.1', '#7F7F7F', 'v')]


def unw_ci(g):
    """Pooled unwarranted share (%) with a scene-bootstrap 95% interval."""
    c = g.critical_offered.to_numpy()
    fc = g.false_cert.to_numpy() * c
    ce = g.cert_rate.to_numpy() * c
    est = 100 * fc.sum() / ce.sum()
    idx = RNG.integers(0, len(g), (B, len(g)))
    bs = 100 * fc[idx].sum(1) / ce[idx].sum(1)
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def point(g):
    u, lo, hi = unw_ci(g)
    return 100 * g.cert_rate.mean(), u, lo, hi


def main():
    syn, rt = curves('synthetic')[0], curves('ray-traced')[0]
    fig, axes = plt.subplots(2, 1, figsize=(M.W1, 2.55 * M.H1), sharex=True)
    for ax, data, k, ymax, step, title in ((axes[0], syn, 1, 18, 4, '(a) Synthetic channel'),
                                           (axes[1], rt, 2, 28, 5, '(b) Ray-traced channel')):
        for ser in SERIES:
            lab, tags, r, col, mk, ls = ser
            P = np.array([point(data[data.tag == t]) for t in (tags if k == 1 else [x if x != 'etx_copy' else 'etx_copy_t0.7' for x in tags])])
            ax.plot(P[:, 0], P[:, 1], color=col, ls=ls, lw=0.9, marker=mk, mfc='white',
                    ms=5.5 if mk == '*' else 3.6, mew=0.8, label=lab, zorder=3)
            ax.errorbar(P[:, 0], P[:, 1], yerr=[P[:, 1] - P[:, 2], P[:, 3] - P[:, 1]],
                        fmt='none', ecolor=col, elinewidth=0.5, capsize=1.5, zorder=2)
            ax.plot(P[r, 0], P[r, 1], ls='none', marker=mk, color=col,
                    ms=7 if mk == '*' else 4.4, mew=0.8, zorder=4)
        for lab, tag, col, mk in SINGLE:
            c, u, lo, hi = point(data[data.tag == tag])
            ax.errorbar([c], [u], yerr=[[u - lo], [hi - u]], fmt=mk, color=col, mfc='white',
                        ms=4.4, mew=0.8, elinewidth=0.5, capsize=1.5, label=lab, zorder=5,
                        clip_on=False)
        ax.set_xlim(0, 100)
        # Room below zero so markers at a share near zero are not cut by the frame.
        ax.set_ylim(-0.06 * ymax, ymax)
        ax.yaxis.set_major_locator(mt.MultipleLocator(step))
        ax.grid(alpha=0.35, ls=':')
        ax.set_ylabel('Unwarranted share (%)')
        ax.set_title(title, loc='left', fontsize=M.BASE_SIZE, pad=2)
    axes[1].set_xlabel('Coverage (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.subplots_adjust(top=0.855, hspace=0.25)
    fig.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, 1.0),
               bbox_transform=fig.transFigure, ncol=M.LEGEND_NCOL, borderaxespad=0.0)
    fig.align_ylabels(axes)
    M.save(fig, 'fig_frontier')


if __name__ == '__main__':
    main()
