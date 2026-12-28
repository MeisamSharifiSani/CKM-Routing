"""Shared style of the result figures (single column, placed at a width of 2.5 in)."""
import os
import subprocess
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- appearance
# IEEE Transactions conventions: single-column width 3.5 in, body-matching
# serif type at 8 pt, no label placed on a curve, 95% confidence intervals on
# every point, embedded fonts, and line styles that survive grayscale printing.
FONT_FAMILY = 'serif'          # matches IEEEtran body text
BASE_SIZE   = 9                # pt; matches the type in the placed figures
# Figures are placed at \includegraphics[width=2.5in], so the canvas is drawn at
# that width and the type reaches the page at its nominal size.
FIG_W, FIG_H = 2.5, 1.82       # inches: the width the figure is placed at
FORMATS = ('svg', 'pdf')       # svg keeps text editable; pdf is for LaTeX
LEGEND_NCOL = 2

plt.rcParams.update({
    'font.family': FONT_FAMILY,
    'font.serif': ['Liberation Serif', 'Times New Roman'],
    'mathtext.fontset': 'stix',
    'font.size': BASE_SIZE, 'axes.labelsize': BASE_SIZE,
    'axes.titlesize': BASE_SIZE,
    'xtick.labelsize': BASE_SIZE - 1, 'ytick.labelsize': BASE_SIZE - 1,
    'legend.fontsize': BASE_SIZE - 2,
    'lines.linewidth': 1.0, 'lines.markersize': 3.6,
    'axes.linewidth': 0.6, 'grid.linewidth': 0.4,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'legend.frameon': False, 'legend.handlelength': 2.2,
    'legend.columnspacing': 1.0, 'legend.handletextpad': 0.5,
    'figure.dpi': 200, 'savefig.dpi': 600,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',   # keep text editable in SVG
})

W1, H1 = FIG_W, FIG_H


HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'output')
sys.path[:0] = [os.path.join(HERE, '..', 'analysis'), os.path.join(HERE, '..', 'simulator')]
os.makedirs(OUT, exist_ok=True)


def save(fig, stem):
    """SVG with editable text, PDF, and EPS converted from the PDF."""
    for ext in FORMATS:
        fig.savefig(os.path.join(OUT, f'{stem}.{ext}'), bbox_inches='tight', pad_inches=0.02)
    plt.close(fig)
    pdf = os.path.join(OUT, stem + '.pdf')
    try:
        subprocess.run(['pdftops', '-eps', pdf, pdf[:-4] + '.eps'], check=True)
    except (OSError, subprocess.CalledProcessError):
        print('  pdftops (Poppler) not found; EPS not written')
    print('wrote', stem)


# label, marker, color (Okabe-Ito), line style
STYLE = {
    'pe_gr': ('PE-GR', 'D', '#56B4E9', '--'),
    'pe_dar': ('PE-DAR', 's', '#D55E00', '--'),
    'pe_bn': ('PE-BN', 'X', '#E69F00', '--'),
    'proposed': ('Proposed', '*', 'k', '-'),
    'perfect_knowledge': ('Perfect-knowledge ref.', 'h', '#009E73', '-'),
}
