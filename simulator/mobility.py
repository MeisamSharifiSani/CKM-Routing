"""Alternative mobility models of the robustness study, selected by cfg['mobility'].

  smooth_gm  wrapped Gauss-Markov heading, time constant 1 s, stationary
             standard deviation 0.5 rad
  slow_gm    the same with 3 s and 0.08 rad
  straight   constant heading with specular reflection at the area boundary
  waypoint   random waypoint without pauses, uniform targets, fixed speed per UAV

Without the key, Network.move() applies the per-slot Gauss-Markov heading of the
system model. The models draw from their own generator, so the scene, traffic,
and fading of a seed stay the same.
"""
import numpy as np

GAUSS_MARKOV = {'slow_gm': (3.0, 0.08), 'smooth_gm': (1.0, 0.5)}   # time constant (s), std (rad)


def _wrap(x):
    return (x + np.pi) % (2.0 * np.pi) - np.pi


def _advance(net, dt, theta, area):
    """Move along the headings theta; positions and headings reflect at the walls."""
    for axis, trig in ((0, np.cos), (1, np.sin)):
        x = net.pos[1:, axis] + net.spd[1:] * trig(theta[1:]) * dt
        over, under = x > area, x < 0.0
        x[over] = 2.0 * area - x[over]
        x[under] = -x[under]
        net.pos[1:, axis] = np.clip(x, 0.0, area)
        hit = over | under
        if np.any(hit):
            for h in (theta, net.head0):
                h[1:][hit] = np.pi - h[1:][hit] if axis == 0 else -h[1:][hit]
    net.head = theta


def step(net, dt, area):
    cfg, model = net.cfg, net.cfg['mobility']
    rng = cfg.setdefault('_mobility_rng', np.random.default_rng(int(cfg['_seed']) + 880001))
    if model == 'straight':
        _advance(net, dt, net.head0.copy(), area)
    elif model in GAUSS_MARKOV:
        tau, sigma = GAUSS_MARKOV[model]
        rho = float(np.exp(-dt / tau))
        innovation = sigma * np.sqrt(max(0.0, 1.0 - rho * rho))
        delta = _wrap(net.head - net.head0)
        theta = _wrap(net.head0 + rho * delta + innovation * rng.standard_normal(cfg['N']))
        _advance(net, dt, theta, area)
    elif model == 'waypoint':
        if '_waypoints' not in cfg:
            cfg['_waypoints'] = rng.uniform(60.0, area - 60.0, size=(cfg['N'], 2))
        target = cfg['_waypoints']
        for node in range(1, cfg['N']):
            budget = float(net.spd[node] * dt)
            for _ in range(4):          # a UAV may pass a waypoint within a slot
                vec = target[node] - net.pos[node, :2]
                dist = float(np.linalg.norm(vec))
                if dist <= 1e-10:
                    target[node] = rng.uniform(60.0, area - 60.0, size=2)
                    continue
                direction = vec / dist
                travel = min(budget, dist)
                net.pos[node, :2] += direction * travel
                net.head[node] = float(np.arctan2(direction[1], direction[0]))
                budget -= travel
                if budget <= 1e-12:
                    break
                target[node] = rng.uniform(60.0, area - 60.0, size=2)
    else:
        raise ValueError(f'unknown mobility model: {model}')
