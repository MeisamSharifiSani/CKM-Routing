"""Negative predicted excess loss and its cause (SM Appendix B.5): arm A repeats the reference
configuration, arm B removes the residual shadowing, and arm C starts from a map
that is not outdated (rho_obs = 0).

Usage: python3 run.py [scenes]
"""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_os.path.join(_HERE, '..', 'route_calculus'), _os.path.join(_HERE, '..')]
import sys
import time

import numpy as np

import netsim as N
import scenario as S

SCENES = int(sys.argv[1]) if len(sys.argv) > 1 else 5
VALS = []
_orig = N.posterior
_SIG_SH, _SN2 = N.SIG_SH, N.SN2


def hooked(mu0, sd0, A, y, sn2, smooth=6.0):
    mu, Sig = _orig(mu0, sd0, A, y, sn2, smooth)
    if A is not None and len(y) > 0:
        VALS.append(np.asarray(N.as_dense(A) @ np.asarray(mu)).ravel())
    return mu, Sig


def set_shadowing(v):
    """Both the truth and the inference, so the arm stays self-consistent."""
    N.SIG_SH = v
    N.SN2 = v ** 2 + N.SIG_MEAS ** 2


def arm(name, cfg, sig_sh):
    global VALS
    VALS = []
    set_shadowing(sig_sh)
    t0 = time.time()
    for s in range(SCENES):
        N.run_episode(cfg, 11000 + s, N.make_policy('proposed'))
        print(f'    scene {s} done, {len(VALS)} refreshes '
              f'[{time.time() - t0:.0f}s]', flush=True)
    z = np.concatenate(VALS)
    neg = z < 0
    print(f'  {name}')
    print(f'    sigma_chi {N.SIG_SH:.1f} dB, rho {cfg["rho"]}, '
          f'{len(z)} link-geometry predictions')
    print(f'    mean {z.mean():+.3f}  median {np.median(z):+.3f}  '
          f'p5 {np.percentile(z, 5):+.3f}  p95 {np.percentile(z, 95):+.3f}')
    print(f'    negative on {100.0 * neg.mean():.2f}% of links', flush=True)
    if neg.any():
        print(f'    when negative: mean {z[neg].mean():+.3f} dB, '
              f'worst {z.min():+.3f} dB')
    print(f'    beyond 1 dB {100.0 * (z < -1.0).mean():.2f}%, '
          f'beyond 3 dB {100.0 * (z < -3.0).mean():.3f}%', flush=True)
    print(flush=True)


def main():
    N.posterior = hooked
    print(f'{SCENES} scenes per arm, seeds 11000+s\n', flush=True)
    arm('A  reference configuration',
        dict(S.BASE, use_text=True), _SIG_SH)
    arm('B  no residual shadowing (sigma_chi = 0)',
        dict(S.BASE, use_text=True), 0.0)
    arm('C  map not stale (rho = 0)',
        dict(S.BASE, use_text=True, rho=0.0), _SIG_SH)
    set_shadowing(_SIG_SH)
    N.posterior = _orig


if __name__ == '__main__':
    main()
