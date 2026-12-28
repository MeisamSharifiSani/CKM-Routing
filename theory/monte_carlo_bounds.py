"""Monte-Carlo check of Propositions A.1 to A.3 on equicorrelated Gaussian routes,
K = 4, Rayleigh fading (SM Appendix A.6): exact delivery probability against the
product of marginals and the union bound.

Usage: python3 monte_carlo_bounds.py
"""
import numpy as np

K, SAMPLES = 4, 400_000
X, W = np.polynomial.hermite_e.hermegauss(60)
W = W / W.sum()
ROUTES = [('Independent hops', 4, 11.0, 6.0, 0.0), ('Positive dependence', 4, 11.0, 6.0, 0.5),
          ('Negative dependence', 4, 11.0, 6.0, -0.3), ('Long, weak links', 7, 8.0, 8.0, 0.5),
          ('Short, strong links', 2, 20.0, 4.0, 0.0)]


def outage(m):
    """Outage of K attempts at a margin m = Lambda - Gamma_th in dB."""
    return (1 - np.exp(-10 ** (-m / 10))) ** K


def main():
    rng = np.random.default_rng(2026)
    for name, H, m, s, rho in ROUTES:
        C = s * s * ((1 - rho) * np.eye(H) + rho * np.ones((H, H)))
        Z = rng.standard_normal((SAMPLES, H)) @ np.linalg.cholesky(C).T + m
        exact = np.prod(1 - outage(Z), axis=1)
        hop = 1 - (outage(m + s * X) * W).sum()
        print(f'{name:20s} H={H} margin={m:4.1f} s={s:3.1f} rho={rho:+.1f}  exact {exact.mean():.4f} '
              f'(s.e. {exact.std() / np.sqrt(SAMPLES):.4f})  product {hop ** H:.4f}  union {max(0, 1 - H * (1 - hop)):.4f}')


if __name__ == '__main__':
    main()
