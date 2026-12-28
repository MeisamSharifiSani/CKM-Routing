"""Fig. 6: (a) reliability diagram with scene-bootstrap intervals; (b) bound against
realized delivery probability, one marker per certified route, sampled at one rate."""
import matplotlib.pyplot as plt
import numpy as np

import style as M
from stats import load

BINS = [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.0]
BOOT = 2000
SHOW = 3000                      # markers in panel (b), sampled at one rate
RNG = np.random.default_rng(20261109)


def certified(arm):
    """Bound, realized delivery probability, and scene of the certified routes."""
    d = load('calibration_decisions').dropna(subset=['bound', 'true_prob'])
    d = d[(d.arm == arm) & (d.cert == 1)]
    return d.bound.to_numpy(), d.true_prob.to_numpy(), d.seed.to_numpy()


def cluster_boot(stat, seeds, *arrays):
    """95% interval for `stat`, resampling whole scenes with replacement."""
    scenes = np.unique(seeds)
    idx = {s: np.flatnonzero(seeds == s) for s in scenes}
    out = []
    for _ in range(BOOT):
        pick = RNG.choice(scenes, len(scenes), replace=True)
        take = np.concatenate([idx[s] for s in pick])
        out.append(stat(*(a[take] for a in arrays)))
    return np.percentile(out, [2.5, 97.5])


def bins_of(b):
    for u, v in zip(BINS[:-1], BINS[1:]):
        m = (b >= u) & (b < v) if v < 1.0 else (b >= u) & (b <= v)
        if m.sum() >= 30:
            yield m


def main():
    b, p, s = certified('proposed')
    held = p >= b
    fig, axs = plt.subplots(2, 1, figsize=(M.W1, 2.3 * M.H1), sharex=True)

    # ------------------------------------------------ (a) reliability diagram
    a = axs[0]
    a.plot([BINS[0], 1.0], [BINS[0], 1.0], color='0.55', ls='--', lw=0.7)
    xs, ys, el, eh = [], [], [], []
    for m in bins_of(b):
        xs.append(b[m].mean())
        ys.append(p[m].mean())
        q = cluster_boot(lambda x: x.mean(), s[m], p[m])
        el.append(max(ys[-1] - q[0], 0)); eh.append(max(q[1] - ys[-1], 0))
    a.errorbar(xs, ys, yerr=[el, eh], marker='*', color='k', ls='-', lw=0.9,
               mfc='white', mew=0.8, capsize=1.8, elinewidth=0.6,
               label='Proposed', ms=5.5)
    b2, p2, s2 = certified('point_estimate')
    xs2, ys2, el2, eh2 = [], [], [], []
    for m in bins_of(b2):
        xs2.append(b2[m].mean()); ys2.append(p2[m].mean())
        q = cluster_boot(lambda x: x.mean(), s2[m], p2[m])
        el2.append(max(ys2[-1] - q[0], 0)); eh2.append(max(q[1] - ys2[-1], 0))
    a.errorbar(xs2, ys2, yerr=[el2, eh2], marker='o', color='#CC79A7', ls=(0, (4, 2)), lw=0.9,
               mfc='white', ms=3.6, mew=0.8, capsize=1.8, elinewidth=0.6,
               label='Point estimate')
    a.set_ylim(0.5, 1.02); a.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    a.set_ylabel('Realized\nprobability')
    a.set_title('(a) Reliability diagram', loc='left',
                fontsize=M.BASE_SIZE, pad=2)
    a.grid(alpha=0.35, ls=':')

    # ------------------------------------------------ (b) coverage, per route
    c = axs[1]
    take = RNG.choice(len(b), min(SHOW, len(b)), replace=False)
    hb, hp = b[take][held[take]], p[take][held[take]]
    vb, vp = b[take][~held[take]], p[take][~held[take]]
    c.scatter(hb, hp, s=1.4, marker='o', facecolors='none',
              edgecolors='#0072B2', linewidths=0.25, alpha=0.55,
              label='Bound holds')
    c.scatter(vb, vp, s=3.0, marker='x', color='#D55E00', linewidths=0.45,
              label='Bound violated')
    c.plot([BINS[0], 1.0], [BINS[0], 1.0], color='0.55', ls='--', lw=0.7)
    c.set_ylim(-0.03, 1.03); c.set_yticks([0, 0.5, 1.0])
    c.set_ylabel('Realized\nprobability')
    c.set_xlabel('Predicted route reliability'); c.set_xlim(0.69, 1.01); c.set_xticks([0.7, 0.8, 0.9, 1.0])
    c.set_title('(b) Validity of the bound', loc='left',
                fontsize=M.BASE_SIZE, pad=2)
    c.grid(alpha=0.35, ls=':')
    # One legend above both panels, as in the other two-panel figures.
    h0, l0 = a.get_legend_handles_labels()
    h1, l1 = c.get_legend_handles_labels()
    fig.subplots_adjust(top=0.855, hspace=0.25)
    leg = fig.legend(h0 + h1, l0 + l1, loc='upper center', bbox_to_anchor=(0.5, 1.0),
                     bbox_transform=fig.transFigure, ncol=M.LEGEND_NCOL, borderaxespad=0.0)
    for hd in leg.legend_handles[2:]:
        hd.set_sizes([12])
    fig.align_ylabels(axs)
    M.save(fig, 'fig13_calibration')


if __name__ == '__main__':
    main()
