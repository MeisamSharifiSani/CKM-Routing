"""Wall-clock time of the belief update at each refresh and of its Cholesky
factorization (SM Appendix B.1). Times depend on the machine.

Usage: python3 update_cost.py [scenes]
"""
import os
import sys
import time

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulator'))
import netsim as N  # noqa: E402
from scenario import BASE  # noqa: E402


def main(scenes):
    posterior, factor = N.posterior, N.cho_factor
    total, chol, count = [], [], []

    def timed_factor(*a, **k):
        t0 = time.perf_counter()
        out = factor(*a, **k)
        chol.append(1e3 * (time.perf_counter() - t0))
        return out

    def timed_posterior(mu0, sd0, A, y, *a, **k):
        t0 = time.perf_counter()
        out = posterior(mu0, sd0, A, y, *a, **k)
        total.append(1e3 * (time.perf_counter() - t0))
        count.append(len(y))
        return out

    N.posterior, N.cho_factor = timed_posterior, timed_factor
    for seed in range(11000, 11000 + scenes):
        N.run_episode(dict(BASE, use_text=True), seed, N.make_policy('proposed'))
    print(f'{len(total)} updates, M = {N.NC} cells, up to {max(count)} measurements')
    print(f'update {np.mean(total):.1f} ms on average, {np.percentile(total, 95):.1f} ms at the 95th percentile; '
          f'factorization {np.mean(chol):.1f} ms; refresh interval {1e3 * BASE["tau_m"] * BASE["dt"]:.0f} ms; '
          f'dense precision {N.NC ** 2 * 8 / 2 ** 20:.0f} MiB')


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5)
