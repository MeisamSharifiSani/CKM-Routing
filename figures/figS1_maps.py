"""Fig. S1: the true attenuation field of one scene, the outdated prior, the belief from
radio measurements alone, and the change contributed by the reports."""

import numpy as np
import matplotlib.pyplot as plt

import style as M
import netsim as N

SEED, RHO = 11003, 0.4
STEM = 'fig03_maps'


def fields(seed=SEED, rho=RHO):
    """The four panels, from the same pipeline the simulator routes on."""
    rng = np.random.default_rng(seed)
    pre = N.gen_buildings(rng)
    post = N.obsolesce(pre, rho, np.random.default_rng(seed + 777), 'new')
    a_true = N.alpha_of(post)
    cov, hrep, miss = N.map_features(pre)
    # Prior for footprints whose height the survey omits: the mean attenuation
    # implied by the heights it does report, as in the simulator (no access to
    # the true field).
    tall = (cov > 0) & (hrep > N.Z_CORR)
    a_rep = 0.06 + 0.0016 * (hrep[tall] - N.Z_CORR)
    st = {'mean': float(a_rep.mean()) if a_rep.size else 0.05, 'sd': 0.05}
    m0, s0 = N.rule_prior(cov, hrep, miss, st)
    sh = N.Shadow(rng)
    P2 = rng.uniform(0, N.AREA, (600, 2))
    ang, rr = rng.uniform(0, 2 * np.pi, 600), rng.uniform(100, N.R_C, 600)
    Q2 = np.clip(P2 + np.column_stack([rr * np.cos(ang), rr * np.sin(ang)]),
                 0, N.AREA)
    P = np.column_stack([P2, np.full(600, N.Z_CORR)])
    Qm = np.column_stack([Q2, np.full(600, N.Z_CORR)])
    A = N.path_matrix(P, Qm)
    y = (np.asarray(A @ a_true).ravel() + sh(0.5 * (P2 + Q2))
         + rng.normal(0, N.SIG_MEAS, 600))
    m_se, s_se, _, _ = N.self_evaluate(m0, s0, A, y, N.SN2)
    mu_r, _ = N.posterior(m_se, s_se, A, y, N.SN2)
    claims = N.generate_claims(pre, post, rng)
    m_t, s_t = N.fuse_claims(m_se, s_se, claims, st, A, y, validate=True)
    mu_t, _ = N.posterior(m_t, s_t, A, y, N.SN2)
    return a_true, np.asarray(m0), np.asarray(mu_r), np.asarray(mu_t)


def main():
    a_true, m0, mu_r, mu_t = fields()
    G = N.GRID
    alpha = [(a_true, '(a) Ground truth'), (m0, '(b) Outdated prior'),
             (mu_r, '(c) Radio only')]
    diff = np.asarray(mu_t) - np.asarray(mu_r)
    vmax = float(max(np.clip(v, 0, None).max() for v, _ in alpha))
    dmax = float(np.abs(diff).max())

    fig = plt.figure(figsize=(M.W1, 1.19 * M.W1))
    # Room on the right for the attenuation bar and a strip at the foot for
    # the difference bar, which belongs to panel (d) alone.
    gs = fig.add_gridspec(2, 2, left=0.135, right=0.845, bottom=0.215,
                          top=0.945, wspace=0.22, hspace=0.24)
    axs = np.array([[fig.add_subplot(gs[r, c]) for c in range(2)]
                    for r in range(2)])

    for k, (ax, (v, title)) in enumerate(zip(axs.ravel(), alpha)):
        im = ax.imshow(np.clip(v, 0, None).reshape(G, G).T, origin='lower',
                       cmap='viridis', vmin=0, vmax=vmax,
                       extent=[0, N.AREA, 0, N.AREA], interpolation='nearest')
        ax.set_title(title, fontsize=M.BASE_SIZE - 2, pad=2.0)
    dax = axs[1, 1]
    dim = dax.imshow(diff.reshape(G, G).T, origin='lower', cmap='RdBu_r',
                     vmin=-dmax, vmax=dmax,
                     extent=[0, N.AREA, 0, N.AREA], interpolation='nearest')
    dax.set_title('(d) Report change', fontsize=M.BASE_SIZE - 2, pad=2.0)

    for ax in axs.ravel():
        ax.set_xticks([0, 800])
        ax.set_yticks([0, 800, 1600])
        ax.tick_params(length=2)
        ax.set_aspect('equal')
    for ax in axs[0]:                       # top row shares the x of the row below
        ax.set_xticklabels([])
    for ax in axs[:, 1]:                    # right column shares the y of the left
        ax.set_yticklabels([])
    for ax in axs[1]:
        ax.set_xlabel('x (m)', labelpad=1.5)
    for ax in axs[:, 0]:
        ax.set_ylabel('y (m)', labelpad=1.5)

    # Attenuation bar: full height, so it is plainly the scale of (a)-(c).
    cax = fig.add_axes([0.872, 0.215, 0.034, 0.73])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r'$\alpha$ (dB/m)', fontsize=M.BASE_SIZE - 1, labelpad=2)
    cb.locator = plt.MaxNLocator(5)
    cb.update_ticks()
    cb.ax.tick_params(length=2, labelsize=M.BASE_SIZE - 2)

    # Difference bar: under panel (d), spanning its width and nothing else.
    p = axs[1, 1].get_position()
    dcax = fig.add_axes([p.x0, 0.072, p.width, 0.026])
    dcb = fig.colorbar(dim, cax=dcax, orientation='horizontal')
    dcb.set_label(r'$\Delta\alpha$ (dB/m)', fontsize=M.BASE_SIZE - 1,
                  labelpad=0.5)
    dcb.ax.tick_params(length=2, labelsize=M.BASE_SIZE - 2)
    dcb.locator = plt.MaxNLocator(3)
    dcb.update_ticks()

    M.save(fig, STEM)


if __name__ == '__main__':
    main()
