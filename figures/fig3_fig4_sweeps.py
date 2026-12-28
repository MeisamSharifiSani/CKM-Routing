"""Figs. 3 and 4: packet delivery ratio and false certifications against map
obsolescence and against the number of attempts per hop."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

import style as M
from stats import arm, ci, load

LINTHRESH, LINSCALE = 1e-3, 0.22   # symmetric log axis: the reference is exactly zero


def series(group, scheme, suffix, values, reference, metric):
    """Scene mean and 95% interval at every value; the reference point is Table III."""
    d, ref = load(group), load('reference')
    g = [arm(ref, scheme) if v == reference else arm(d, f'{scheme}_{suffix}{v}') for v in values]
    return np.array([x[metric].mean() for x in g]), np.array([ci(x[metric]) for x in g])


def figure(stem, group, suffix, values, reference, xlabel, lowest, log2):
    fig, axs = plt.subplots(2, 1, figsize=(M.W1, 1.62 * M.H1), sharex=True)
    n = len(M.STYLE)
    x0 = np.asarray(values, float)
    for a, metric, ylab in zip(axs, ('pdr', 'false_cert'), ('Packet delivery\nratio', 'False cert.\nper packet')):
        for i, (s, (lab, mk, col, ls)) in enumerate(M.STYLE.items()):
            shift = i - (n - 1) / 2        # small offset so coincident markers stay visible
            x = x0 * 2 ** (0.05 * shift) if log2 else x0 + shift * 0.012 * np.ptp(x0)
            y, e = series(group, s, suffix, values, reference, metric)
            a.errorbar(x, y, yerr=e, marker=mk, color=col, ls=ls, mfc='none', mew=0.9, capsize=1.8,
                       elinewidth=0.6, label=lab, ms=6.0 if mk == '*' else 3.6)
        a.set_ylabel(ylab)
        a.grid(alpha=0.35, ls=':')
        a.margins(x=0.06)
    axs[0].set_ylim(lowest, 1.0)
    axs[0].set_yticks(np.round(np.arange(lowest, 1.0001, 0.1), 1))
    axs[1].set_yscale('symlog', linthresh=LINTHRESH, linscale=LINSCALE)
    axs[1].set_ylim(bottom=-0.45 * LINTHRESH)
    axs[1].set_yticks([0.0, 1e-2, 1e0])
    axs[1].yaxis.set_minor_locator(mticker.NullLocator())
    for a, letter in zip(axs, 'ab'):
        a.set_title(f'({letter})', loc='left', fontsize=M.BASE_SIZE, pad=2)
        if log2:
            a.set_xscale('log', base=2)
            a.set_xticks(values)
            a.xaxis.set_major_formatter(mticker.ScalarFormatter())
            a.xaxis.set_minor_locator(mticker.NullLocator())
    axs[1].set_xlabel(xlabel)
    fig.subplots_adjust(top=0.77, hspace=0.22)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='upper center', bbox_to_anchor=(0.5, 1.0),
               bbox_transform=fig.transFigure, ncol=M.LEGEND_NCOL, borderaxespad=0.0)
    fig.align_ylabels(axs)
    M.save(fig, stem)


if __name__ == '__main__':
    figure('fig04_obsolescence', 'obsolescence', 'rho', (0.0, 0.2, 0.4, 0.5, 0.6), 0.5, 'Map obsolescence', 0.8, False)
    figure('fig05_arq', 'arq', 'K', (1, 2, 4, 8), 4, r'ARQ order $K$', 0.7, True)
