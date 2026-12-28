"""Slotted simulator of a multi-hop UAV network routing over an outdated channel
knowledge map.

The simulator models
  * a horizon of T slots with Gauss-Markov mobility re-evaluated every slot,
  * FIFO queues of capacity Q, buffer overflow, and hop-limit discard,
  * half-duplex scheduling, in which a node is sender or receiver in a slot,
  * truncated ARQ inside a slot, so that a scheduled hop may fail,
  * a pilot observation on every scheduled burst, independent of payload success,
  * packet duplication over relay-disjoint routes competing for the same radio,
  * end-to-end delay, transmission and control cost, energy, and queue imbalance.

The channel belief is held by a ground station and refreshed every tau_m slots;
forwarding nodes consult the link costs it broadcasts. A mission-critical packet
is certified on a single route when the certified lower bound on its predictive
delivery probability meets R_min (product of per-hop marginals where the sign
test shows the hops to be associated, union bound otherwise), and is otherwise
protected by a relay-disjoint duplicate.

Rates are reported over offered traffic, including packets dropped at the source
buffer. Requires numpy and scipy only.
"""
from scipy.special import digamma
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix, coo_matrix, issparse
from scipy.sparse.csgraph import dijkstra as cs_dijkstra

# ----------------------------------------------------------------- constants
AREA, GRID = 1600.0, 32
CELL = AREA / GRID
NC = GRID * GRID
Z_CORR = 95.0                      # corridor ceiling, m
R_C = 450.0                        # communication range, m
PTX, NOISE_DBM = 20.0, -95.0       # dBm
GTH = 8.0                          # decoding threshold, dB
FC_GHZ, NP_EXP = 2.4, 2.2
SIG_SH, SIG_MEAS = 6.0, 2.0        # dB
H_GH, W_GH = np.polynomial.hermite_e.hermegauss(15)
W_GH = W_GH / W_GH.sum()


def fspl(d):
    d = np.maximum(d, 1.0)
    return 32.4 + 20 * np.log10(FC_GHZ) + 10 * NP_EXP * np.log10(d)


def p_out(snr_db):
    """Single-attempt outage, Rayleigh fading."""
    return 1.0 - np.exp(-np.power(10.0, (GTH - snr_db) / 10.0))


def pout_K(snr_db, K):
    return p_out(snr_db) ** K


def pout_K_pred(mu, sd, K):
    """Predictive outage: Gauss-Hermite over the predictive law of Lambda."""
    s = mu[:, None] + sd[:, None] * H_GH[None, :]
    return ((p_out(s) ** K) * W_GH[None, :]).sum(1)


# ---- control-plane and energy model (IEEE-standard reporting) -------------
# Control bytes charged to each scheme, and the energy of one transmission.
CTRL = dict(beacon=32,        # position beacon, per node per beacon interval
            hello=48,         # neighbour-table hello, per node per refresh
            rreq=48, rrep=48, # AODV route discovery
            tc=64,            # OLSR topology-control message
            cost_entry=6,     # one broadcast link cost: id + quantised cost
            claim=40)         # one structured claim pushed to the swarm
# Energy per slot from the radio parameters. Transmit power 20 dBm is 100 mW of
# RF; at PA efficiency ETA_PA the DC draw is 100/ETA_PA mW, to which the circuit
# power adds. Receive and idle powers are constant.
P_TX_DBM, ETA_PA, P_CIRC_MW = 20.0, 0.35, 120.0
P_RX_MW, P_IDLE_MW, SLOT_S = 100.0, 10.0, 0.015
E_TX_J = (10.0 ** (P_TX_DBM / 10.0) / ETA_PA + P_CIRC_MW) * 1e-3 * SLOT_S   # 6.086 mJ
E_RX_J = P_RX_MW * 1e-3 * SLOT_S                                            # 1.500 mJ
E_IDLE_J = P_IDLE_MW * 1e-3 * SLOT_S                                        # 0.150 mJ

LAMBDA_HOP = 0.05          # per-hop penalty: the delay and transmission terms of (P1)

def wt(p, hop_cost=LAMBDA_HOP):
    """Additive link cost -log(1 - p) plus a per-hop penalty."""
    return -np.log(np.clip(1.0 - p, 1e-12, 1.0)) + hop_cost


# ----------------------------------------------------------------- geometry
def gen_buildings(rng, n_build=60, p_miss=0.40, h_noise=20.0):
    ctr = rng.uniform(400, AREA - 400, 2)
    out = []
    for _ in range(n_build):
        cx, cy = rng.uniform(0, AREA, 2)
        w, d = rng.uniform(50, 160, 2)
        r = np.hypot(cx - ctr[0], cy - ctr[1])
        mu_h = 65 + 65 * np.exp(-r ** 2 / (2 * 420.0 ** 2)) + 0.18 * (np.sqrt(w * d) - 100)
        h = float(np.clip(rng.normal(mu_h, 22.0), 30, 175))
        rep = np.nan if rng.random() < p_miss else h + rng.normal(0, h_noise)
        out.append(dict(cx=cx, cy=cy, w=w, d=d, h=h, rep=rep))
    return out


def cells_of(b):
    i0 = int(max(0, (b['cx'] - b['w'] / 2) / CELL)); i1 = int(min(GRID, (b['cx'] + b['w'] / 2) / CELL) + 1)
    j0 = int(max(0, (b['cy'] - b['d'] / 2) / CELL)); j1 = int(min(GRID, (b['cy'] + b['d'] / 2) / CELL) + 1)
    return i0, i1, j0, j1


def alpha_of(blds):
    a = np.zeros((GRID, GRID))
    for b in blds:
        if b['h'] > Z_CORR:
            i0, i1, j0, j1 = cells_of(b)
            a[i0:i1, j0:j1] = np.maximum(a[i0:i1, j0:j1], 0.06 + 0.0016 * (b['h'] - Z_CORR))
    return a.ravel()


def map_features(blds):
    cov = np.zeros((GRID, GRID)); hrep = np.full((GRID, GRID), -1.0); miss = np.zeros((GRID, GRID))
    for b in blds:
        i0, i1, j0, j1 = cells_of(b); cov[i0:i1, j0:j1] = 1
        if np.isnan(b['rep']):
            blk = hrep[i0:i1, j0:j1]
            miss[i0:i1, j0:j1] = np.where(blk < 0, 1, miss[i0:i1, j0:j1])
        else:
            hrep[i0:i1, j0:j1] = np.maximum(hrep[i0:i1, j0:j1], b['rep']); miss[i0:i1, j0:j1] = 0
    return cov.ravel(), hrep.ravel(), miss.ravel()


def obsolesce(pre, rho, rng, mode='both'):
    post = list(pre)
    if mode in ('both', 'collapse'):
        tall = [k for k, b in enumerate(pre) if b['h'] > Z_CORR]
        gone = set(rng.choice(tall, int(round(rho * len(tall))), replace=False)) if tall and rho > 0 else set()
        post = [b for k, b in enumerate(pre) if k not in gone]
    if mode in ('both', 'new'):
        for _ in range(int(round(12 * rho))):
            post.append(dict(cx=rng.uniform(0, AREA), cy=rng.uniform(0, AREA),
                             w=rng.uniform(40, 110), d=rng.uniform(40, 110),
                             h=rng.uniform(115, 170), rep=np.nan))
    return post


class Shadow:
    """Smooth spatially correlated residual shadowing."""
    def __init__(self, rng, n=40):
        self.W = rng.normal(0, 1 / 110.0, (n, 2))
        self.b = rng.uniform(0, 2 * np.pi, n)
        self.c = rng.normal(0, 1, n) * np.sqrt(2.0 / n)

    def __call__(self, mid):
        return SIG_SH * (np.cos(mid @ self.W.T + self.b) @ self.c)


def path_matrix(P, Q, sparse=True):
    """Per-cell traversed length of each segment P->Q.

    Vectorized: all segments are sampled at once on a common number of steps,
    so the cost is one pass over n*S points instead of a Python loop over n.
    Each row touches only a few dozen of the NC cells, so the sparse form is
    one to two orders of magnitude cheaper in the products that follow.
    """
    n = len(P)
    if n == 0:
        return csr_matrix((0, NC)) if sparse else np.zeros((0, NC))
    d = np.linalg.norm(Q[:, :2] - P[:, :2], axis=1)
    S = int(max(2, np.ceil(d.max() / (CELL / 2)) + 1))
    t = np.linspace(0.0, 1.0, S)[None, :, None]
    pts = P[:, None, :2] + t * (Q[:, :2] - P[:, :2])[:, None, :]
    ii = np.clip((pts[:, :, 0] / CELL).astype(np.int32), 0, GRID - 1)
    jj = np.clip((pts[:, :, 1] / CELL).astype(np.int32), 0, GRID - 1)
    cols = (ii * GRID + jj).ravel()
    rows = np.repeat(np.arange(n), S)
    vals = np.repeat(d / S, S)
    A = coo_matrix((vals, (rows, cols)), shape=(n, NC)).tocsr()
    A.sum_duplicates()
    return A if sparse else A.toarray()


def as_dense(A):
    return A.toarray() if issparse(A) else A


def rowsq(A):
    """Row-wise sum of squares, sparse-safe."""
    return np.asarray(A.multiply(A).sum(1)).ravel() if issparse(A) else (A ** 2).sum(1)


def sq_times(A, v):
    """(A**2) @ v, sparse-safe."""
    return np.asarray(A.multiply(A) @ v).ravel() if issparse(A) else (A ** 2) @ v


def link_var(Am, Sig):
    """diag(Am Sig Am^T).

    Sig may be a dense covariance or a Cholesky factorisation of the precision
    matrix; in the latter case the products are obtained by triangular solves,
    which avoids forming the inverse.
    """
    A = Am.toarray() if issparse(Am) else Am
    if isinstance(Sig, tuple):                 # (cho_factor of precision,)
        X = cho_solve(Sig[0], A.T)             # M x E
        return np.einsum('ij,ji->i', A, X)
    return np.einsum('ij,ij->i', A @ Sig, A)


_LAP = None
def laplacian():
    global _LAP
    if _LAP is None:
        L = np.zeros((NC, NC))
        for i in range(GRID):
            for j in range(GRID):
                k = i * GRID + j
                for di, dj in ((1, 0), (0, 1)):
                    if i + di < GRID and j + dj < GRID:
                        m = (i + di) * GRID + (j + dj)
                        L[k, k] += 1; L[m, m] += 1; L[k, m] -= 1; L[m, k] -= 1
        _LAP = L
    return _LAP


NO_GEO_PRIOR = False   # ablation: build the belief from traffic alone


def rule_prior(cov, hrep, miss, stats):
    if NO_GEO_PRIOR:
        return np.zeros(NC), np.full(NC, 0.30)
    mu = np.zeros(NC); sd = np.full(NC, 0.01)
    rep = (cov > 0) & (hrep > 0)
    blk = hrep > Z_CORR
    mu[rep & blk] = 0.06 + 0.0016 * (hrep[rep & blk] - Z_CORR)
    sd[rep] = 0.05
    ms = (cov > 0) & (miss > 0)
    mu[ms] = stats['mean']; sd[ms] = stats['sd']
    return mu, sd


def self_evaluate(mu0, sd0, A, y, sn2, z_thr=2.0, min_len=50.0):
    """Innovation-based audit: global staleness variance + local flagging."""
    if len(y) == 0:
        return mu0, sd0, 0.0, 0
    iota = y - A @ mu0
    v0 = sq_times(A, sd0 ** 2) + sn2
    tau2 = max(0.0, float(np.sum(iota ** 2 - v0) / max(np.sum(rowsq(A)), 1e-9)))
    z = np.abs(iota) / np.sqrt(v0)
    Lm = np.asarray(A.sum(0)).ravel()
    score = np.asarray(A.T @ z).ravel() / np.maximum(Lm, 1e-9)
    sd = np.sqrt(sd0 ** 2 + tau2)
    flag = (score > z_thr) & (Lm > min_len)
    sd[flag] = np.maximum(sd[flag], 0.10)
    return mu0, sd, tau2, int(flag.sum())


def posterior(mu0, sd0, A, y, sn2, smooth=6.0):
    """Posterior mean, and the precision in factorised form.

    Only the mean and a few hundred quadratic forms are ever needed, so the
    precision is Cholesky-factorised once and applied by triangular solves.
    Forming the inverse explicitly costs about three times as much.
    """
    P = np.diag(1.0 / sd0 ** 2) + smooth * laplacian()
    if len(y) > 0:
        AtA = as_dense((A.T @ A)) if issparse(A) else A.T @ A
        P = P + AtA / sn2
    c = cho_factor(P, lower=True, check_finite=False)
    if len(y) == 0:
        return mu0, (c,)
    rhs = np.asarray(A.T @ (y - A @ mu0)).ravel() / sn2
    mu = mu0 + cho_solve(c, rhs, check_finite=False)
    return mu, (c,)


# ----------------------------------------------------------------- network
class Packet:
    __slots__ = ('pid', 'src', 'copy', 'birth', 'hops', 'critical', 'path', 'stuck')
    def __init__(self, pid, src, birth, critical, path, copy=1):
        self.pid, self.src, self.copy = pid, src, copy
        self.birth, self.hops, self.critical = birth, 0, critical
        self.path = list(path) if path else None      # source route, node list
        self.stuck = 0


class Network:
    """Slotted multi-hop network with queues, half-duplex and truncated ARQ."""

    def __init__(self, cfg, rng, alpha, shadow):
        self.cfg, self.rng, self.alpha, self.shadow = cfg, rng, alpha, shadow
        N_ = cfg['N']
        self.pos = np.column_stack([rng.uniform(60, AREA - 60, N_),
                                    rng.uniform(60, AREA - 60, N_),
                                    np.full(N_, Z_CORR)])
        self.pos[0] = [AREA * 0.5, 40.0, Z_CORR]              # node 0 is the GS
        self.head = rng.uniform(0, 2 * np.pi, N_)
        self.head0 = self.head.copy()          # each node's own mission heading
        self.spd = rng.uniform(*cfg['speed'], N_); self.spd[0] = 0.0
        self.q = [[] for _ in range(N_)]
        self.pid = 0
        self.delivered, self.lost, self.created = [], 0, 0
        self.qhist = []

    def move(self, dt):
        """Correlated random walk about each node's own mission heading.

        The heading innovation is zero-mean about `head0` and the area
        boundaries reflect, so the stationary distribution of positions is
        the uniform placement of the scenario.
        """
        c = self.cfg
        self.head = 0.85 * self.head + 0.15 * (
            self.head0 + self.rng.uniform(-np.pi, np.pi, c['N']))
        for k in (0, 1):
            trig = np.cos if k == 0 else np.sin
            x = self.pos[1:, k] + self.spd[1:] * trig(self.head[1:]) * dt
            over = x > AREA; x[over] = 2 * AREA - x[over]
            under = x < 0; x[under] = -x[under]
            self.pos[1:, k] = np.clip(x, 0, AREA)
            # Mirror the heading in the wall it struck: a vertical wall (k = 0)
            # reflects as pi - theta, a horizontal one (k = 1) as -theta. The
            # mission heading reflects with it, or mean reversion would steer
            # the node straight back into the same wall.
            hit = over | under
            for h in (self.head, self.head0):
                h[1:][hit] = (np.pi - h[1:][hit]) if k == 0 else -h[1:][hit]

    def topology(self):
        D = np.linalg.norm(self.pos[:, None, :2] - self.pos[None, :, :2], axis=-1)
        iu = np.triu_indices(self.cfg['N'], 1)
        m = D[iu] <= R_C
        return np.column_stack([iu[0][m], iu[1][m]])

    def true_snr(self, E):
        A1, B1 = self.pos[E[:, 0]], self.pos[E[:, 1]]
        d = np.linalg.norm(A1[:, :2] - B1[:, :2], axis=1)
        Am = path_matrix(A1, B1)
        z = Am @ self.alpha + self.shadow(0.5 * (A1[:, :2] + B1[:, :2]))
        return PTX - fspl(d) - z - NOISE_DBM, Am, d


def routes_from(E, w, n_nodes, src_list, dst, banned=()):
    """Shortest paths to a single destination, optionally avoiding relays."""
    keep = np.array([(a not in banned and b not in banned) for a, b in E], bool) \
        if banned else np.ones(len(E), bool)
    if keep.sum() == 0:
        return {s: None for s in src_list}
    Ek, wk = E[keep], w[keep]
    G = csr_matrix((np.concatenate([wk, wk]) + 1e-12,
                    (np.concatenate([Ek[:, 0], Ek[:, 1]]),
                     np.concatenate([Ek[:, 1], Ek[:, 0]]))), shape=(n_nodes, n_nodes))
    dist, pred = cs_dijkstra(G, indices=[dst], return_predecessors=True)
    out = {}
    for s in src_list:
        if not np.isfinite(dist[0, s]):
            out[s] = None; continue
        p, u = [s], s
        while u != dst:
            u = pred[0, u]
            if u < 0:
                p = None; break
            p.append(u)
        out[s] = p
    return out


def schedule(E, senders, rng):
    """Greedy maximal half-duplex matching: a node is sender or receiver, not both."""
    order = rng.permutation(len(senders))
    busy, chosen = set(), []
    for k in order:
        i, j = senders[k]
        if i in busy or j in busy:
            continue
        busy.add(i); busy.add(j); chosen.append((i, j, k))
    return chosen


def run_episode(cfg, seed, policy, belief_fn=None, verbose=False):
    """One horizon. `policy` returns (next_hop_table, certify_fn) each refresh."""
    # Independent streams: the scene, the traffic, the fading and the schedule
    # are drawn from their own generators, so every scheme evaluated at the same
    # seed sees exactly the same world and the same offered load regardless of
    # how many random numbers its own logic consumes (common random numbers).
    rng_world = np.random.default_rng(seed)
    rng_traf = np.random.default_rng(seed + 10_000)
    rng_fade = np.random.default_rng(seed + 20_000)
    rng_sched = np.random.default_rng(seed + 30_000)
    rng_claim = np.random.default_rng(seed + 40_000)
    rng_sense = np.random.default_rng(seed + 50_000)
    rng_meas = np.random.default_rng(seed + 60_000)
    rng_obs_fade = np.random.default_rng(seed + 61_000)
    rng = rng_world
    pre = gen_buildings(rng_world)
    post = obsolesce(pre, cfg['rho'], np.random.default_rng(seed + 777), cfg['change'])
    alpha, shadow = alpha_of(post), Shadow(rng_world)
    claims_all = generate_claims(pre, post, rng_claim) if cfg.get('use_text') else []
    net = Network(cfg, rng_world, alpha, shadow)
    cov, hrep, miss = map_features(pre)
    # Missing-height prior uses pre-mission survey information only.
    # `alpha` is post-change ground truth and must never enter this prior.
    reported_tall = (cov > 0) & (hrep > Z_CORR)
    a_reported = 0.06 + 0.0016 * (hrep[reported_tall] - Z_CORR)
    stats = {'mean': float(a_reported.mean()) if len(a_reported) else 0.05,
             'sd': 0.05}

    K, Hmax, Q, dt = cfg['K'], cfg['Hmax'], cfg['Q'], cfg['dt']
    meas_A, meas_y = [], []
    frozen_belief = None
    table, certify, Wcost = {}, None, None
    budget = [int(cfg.get('dup_budget', 1.0) * cfg['T'] * cfg['N'] * cfg['lam'] * cfg['p_crit'])]
    stat = dict(created=0, offered=0, critical_offered=0, delivered=0,
                drop_hop=0, drop_buf=0, drop_unreach=0, delay=[], hops=0,
                tx=0, cert=0, cert_bad=0, crit=0, dup=0, ctrl_bytes=0,
                e_tx=0.0, e_rx=0.0, e_idle=0.0)
    crit_done, seen = set(), set()

    claims_ev, t_ev = [], cfg.get('event_t')
    for t in range(cfg['T']):
        if t_ev is not None and t == t_ev:
            # dynamic scenario: new obstructions appear during the mission; the
            # truth switches at once and reports about them start to arrive
            post_ev = obsolesce(post, cfg.get('event_rho', 0.5),
                                np.random.default_rng(seed + 888), 'new')
            alpha = alpha_of(post_ev); net.alpha = alpha
            if cfg.get('use_text'):
                if cfg.get('claims_ev_override') is not None:
                    claims_ev = list(cfg['claims_ev_override'])   # claims read from text by the language agent
                else:
                    claims_ev = generate_claims(post, post_ev, np.random.default_rng(seed + 41_000))
        net.move(dt)
        E = net.topology()
        # every node still draws idle power in a slot in which it cannot
        # transmit, so the idle term is charged before any early exit
        stat['e_idle'] += E_IDLE_J * (cfg['N'] - 1)
        if len(E) < cfg['N'] // 3:
            continue
        s_true, Am, dist = net.true_snr(E)
        eidx = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(E)}

        # ---- slow time scale: refresh the belief and the link costs
        if t % cfg['tau_m'] == 0:
            from scipy.sparse import vstack as spvstack
            A_live = spvstack(meas_A).tocsr() if meas_A else csr_matrix((0, NC))
            A_live.sort_indices()
            y_live = np.array(meas_y) if meas_y else np.zeros(0)
            cfg['_current_refresh_t'] = int(t)
            n_seen = min(len(claims_all),
                         int(cfg.get('claim_rate', 1.0) * (t // cfg['tau_m'] + 1)))
            claims_live = claims_all[:n_seen]
            if claims_ev and t >= t_ev + cfg.get('event_lag', 0):
                n_ev = int(cfg.get('event_claim_rate', cfg.get('claim_rate', 1.0))
                           * ((t - t_ev - cfg.get('event_lag', 0)) // cfg['tau_m'] + 1))
                claims_live = claims_live + claims_ev[:n_ev]
            freeze_after = cfg.get('freeze_belief_after')
            if freeze_after is not None and t >= freeze_after:
                if frozen_belief is None:
                    frozen_belief = (A_live.copy(), y_live.copy())
                A_use, y_use = frozen_belief
            else:
                A_use, y_use = A_live, y_live
            cfg['_live_measurement_count'] = len(y_live)
            cfg['_live_A'] = A_live
            table, certify, Wcost = policy(net, E, Am, dist, A_use, y_use,
                                           (cov, hrep, miss), stats, cfg,
                                           claims_live)
            # Record the NEW policy's complete primary-route edge set for the
            # forwarding interval that starts at this refresh.
            selected_edges = set()
            for src in range(1, cfg['N']):
                pth = certify.path(src) if certify is not None else None
                if pth and len(pth) > 1:
                    selected_edges.update((min(a,b), max(a,b))
                                          for a,b in zip(pth[:-1], pth[1:]))
            cfg['_selected_route_edges'] = selected_edges

        # ---- control plane: each scheme is charged for the signalling it
        # actually performs, reported by the policy through certify.ctrl
        if t % cfg['tau_m'] == 0:
            stat['ctrl_bytes'] += getattr(certify, 'ctrl', 0) if certify else 0

        # ---- traffic
        gen_until = cfg.get('gen_until', int(0.75 * cfg['T']))
        for i in range(1, cfg['N']):
            if t < gen_until and rng_traf.random() < cfg['lam']:
                crit = rng_traf.random() < cfg['p_crit']
                stat['offered'] += 1
                stat['critical_offered'] += int(crit)
                stat['crit'] += int(crit)
                if len(net.q[i]) >= Q:
                    stat['drop_buf'] += 1
                else:
                    net.pid += 1; stat['created'] += 1
                    p1 = certify.path(i) if certify is not None else None
                    net.q[i].append(Packet(net.pid, i, t, crit, p1))
                    if crit and certify is not None:
                        ok, alt = certify(i)
                        stat['cert'] += int(ok)
                        if CALIB_ALL is not None:
                            _pb = getattr(certify, 'bound', lambda _: None)(i)
                            _pt = certify.true_prob(i)
                            _pa = certify.path(i)
                            CALIB_ALL.append(dict(seed=seed, pid=net.pid, t=t, cert=int(ok),
                                bound=_pb, true_prob=_pt,
                                hops=(len(_pa) - 1) if _pa else None, dup=int((not ok) and alt is not None)))
                        if ok:
                            pt = certify.true_prob(i)
                            if CALIB is not None:
                                pb = getattr(certify, 'bound', lambda _: None)(i)
                                pa = certify.path(i)
                                if pb is not None and pt is not None:
                                    CALIB.append((pb, pt, len(pa) - 1, seed))
                            if pt is not None and pt < cfg['Rmin']:
                                stat['cert_bad'] += 1
                        elif alt is not None and len(net.q[i]) < Q and budget[0] > 0:
                            budget[0] -= 1
                            net.q[i].append(Packet(net.pid, i, t, crit, alt, copy=2))
                            stat['dup'] += 1

        # ---- forwarding: one head-of-line packet per node
        senders = []
        for i in range(1, cfg['N']):
            if not net.q[i]:
                continue
            pk = net.q[i][0]
            nh = None
            if pk.path and len(pk.path) > 1 and pk.path[0] == i:
                cand = pk.path[1]
                if (min(i, cand), max(i, cand)) in eidx:
                    nh = cand
            if nh is None:
                cand = table.get(i)
                if cand is not None and (min(i, cand), max(i, cand)) in eidx:
                    nh = cand; pk.path = None
            if nh is None:
                pk.stuck += 1
                if pk.stuck > cfg.get('stuck_max', 5):
                    net.q[i].pop(0); stat['drop_unreach'] += 1
                continue
            senders.append((i, nh))
        senders = np.array(senders, dtype=int).reshape(-1, 2)
        for i, j, _ in schedule(E, senders, rng_sched):
            pk = net.q[i].pop(0)
            e = eidx[(min(i, j), max(i, j))]
            f = 10 * np.log10(rng_fade.standard_exponential(K) + 1e-12)
            # the transmitter and the listening receiver spend energy on every
            # scheduled hop, whether or not the ARQ burst eventually succeeds
            stat['tx'] += 1
            stat['e_tx'] += E_TX_J; stat['e_rx'] += E_RX_J
            if i != 0: stat['e_idle'] -= E_IDLE_J
            if j != 0: stat['e_idle'] -= E_IDLE_J
            _obs_noise = rng_meas.normal(0.0, SIG_MEAS)
            _edge_key = (min(i, j), max(i, j))
            _route_hit = int(_edge_key in cfg.get('_selected_route_edges', set()))
            _mid = 0.5 * (net.pos[i, :2] + net.pos[j, :2])[None, :]
            _pilot_fading_residual = (10.0 * np.log10(rng_obs_fade.standard_exponential(K).mean() + 1e-12)
                                       - (10.0 / np.log(10.0)) * (digamma(K) - np.log(K)))
            _radio_obs = float((Am[e] @ alpha)[0] + shadow(_mid)[0] + _pilot_fading_residual + _obs_noise)
            # Pilot/CSI preamble is observable for every scheduled burst,
            # independently of whether its data payload is decoded.
            if cfg.get('_observation_mode') != 'exogenous':
                meas_A.append(Am[e]); meas_y.append(_radio_obs)
                cfg.setdefault('_agentic_obs_slots', []).append(int(t))
                cfg.setdefault('_agentic_obs_routehit', []).append(_route_hit)
            if not (s_true[e] + f >= GTH).any():
                # Payload failed; the pilot observation above remains available.
                stat['lost_link'] = stat.get('lost_link', 0) + 1
                pk.stuck += 1
                if pk.stuck > cfg.get('retry_max', 2):
                    stat['drop_link'] = stat.get('drop_link', 0) + 1
                else:
                    net.q[i].insert(0, pk)
                continue
            pk.hops += 1; stat['hops'] += 1; pk.stuck = 0
            if pk.path and len(pk.path) > 1 and pk.path[0] == i:
                pk.path = pk.path[1:]
            if j == 0:
                stat['arrivals'] = stat.get('arrivals', 0) + 1
                if pk.pid not in seen:
                    seen.add(pk.pid)
                    stat['delivered'] += 1; stat['delay'].append(t - pk.birth)
                    if pk.critical:
                        crit_done.add(pk.pid)
                        if DELIVERED is not None: DELIVERED.add((seed, pk.pid))
            elif pk.hops >= Hmax:
                stat['drop_hop'] += 1
            elif len(net.q[j]) >= Q:
                stat['drop_buf'] += 1
            else:
                net.q[j].append(pk)
        # Exogenous control: replay the exact per-slot number of successful-hop
        # observations generated by FULL, but place them on uniformly sampled
        # links in the current topology, independently of route selection.
        if cfg.get('_observation_mode') == 'exogenous':
            n_probe = int(cfg.get('_probe_schedule', {}).get(int(t), 0))
            if n_probe > 0 and len(E) > 0:
                probe_ids = rng_sense.integers(0, len(E), size=n_probe)
                selected = cfg.get('_selected_route_edges', set())
                for ee in probe_ids:
                    ii, jj = int(E[ee, 0]), int(E[ee, 1])
                    mid = (0.5 * (net.pos[ii, :2] + net.pos[jj, :2]))[None, :]
                    _pilot_fading_residual = (10.0 * np.log10(rng_obs_fade.standard_exponential(K).mean() + 1e-12)
                                       - (10.0 / np.log(10.0)) * (digamma(K) - np.log(K)))
                    obs = float((Am[ee] @ alpha)[0] + shadow(mid)[0]
                                + _pilot_fading_residual + rng_meas.normal(0.0, SIG_MEAS))
                    meas_A.append(Am[ee]); meas_y.append(obs)
                    cfg.setdefault('_agentic_obs_slots', []).append(int(t))
                    cfg.setdefault('_agentic_obs_routehit', []).append(
                        int((min(ii,jj), max(ii,jj)) in selected))
        # Active-sensing baseline: dedicated probe bursts, charged in energy,
        # placed on the links of largest predictive spread (or at random)
        if cfg.get('_probe_mode') in ('active', 'random') and len(E) > 0:
            rate = float(cfg.get('_probe_per_slot', 0.0))
            n_probe = int(rate) + int(rng_sense.random() < rate - int(rate))
            if t % cfg['tau_m'] == 0:
                cfg['_probed'] = set()
            probed = cfg.setdefault('_probed', set())
            keys = [(min(int(a), int(b)), max(int(a), int(b))) for a, b in E]
            if n_probe > 0:
                if cfg['_probe_mode'] == 'active':
                    sdm = cfg.get('_edge_sd', {})
                    order = sorted((k for k in range(len(E)) if keys[k] not in probed),
                                   key=lambda k: -sdm.get(keys[k], 0.0))
                    pick = order[:n_probe]
                else:
                    pick = list(rng_sense.choice(len(E), min(n_probe, len(E)), replace=False))
                for ee in pick:
                    ii, jj = int(E[ee, 0]), int(E[ee, 1])
                    mid = (0.5 * (net.pos[ii, :2] + net.pos[jj, :2]))[None, :]
                    _pfr = (10.0 * np.log10(rng_obs_fade.standard_exponential(K).mean() + 1e-12)
                            - (10.0 / np.log(10.0)) * (digamma(K) - np.log(K)))
                    obs = float((Am[ee] @ alpha)[0] + shadow(mid)[0] + _pfr
                                + rng_meas.normal(0.0, SIG_MEAS))
                    meas_A.append(Am[ee]); meas_y.append(obs)
                    probed.add(keys[ee])
                    stat['e_tx'] += E_TX_J; stat['e_rx'] += E_RX_J
                    if ii != 0: stat['e_idle'] -= E_IDLE_J
                    if jj != 0: stat['e_idle'] -= E_IDLE_J
                    stat['probes'] = stat.get('probes', 0) + 1
        net.qhist.append([len(z) for z in net.q[1:]])

    in_flight = sum(len(z) for z in net.q[1:])
    qh = np.array(net.qhist) if net.qhist else np.zeros((1, cfg['N'] - 1))
    return dict(pdr=stat['delivered'] / max(stat['offered'], 1), probes=stat.get('probes', 0), n_obs=len(meas_y), kappa2_final=(cfg.get('_cal') or {}).get('kappa2', 1.0), kappa2_mean=float(np.mean((cfg.get('_cal') or {}).get('hist', [1.0]))),
                delay=float(np.mean(stat['delay'])) if stat['delay'] else np.nan,
                tx_per_pkt=stat['tx'] / max(stat['offered'], 1),
                imbalance=float(np.mean(qh.std(axis=1))),
                cert_rate=stat['cert'] / max(stat['critical_offered'], 1),
                false_cert=stat['cert_bad'] / max(stat['critical_offered'], 1),
                dup_rate=stat['dup'] / max(stat['critical_offered'], 1),
                crit_pdr=len(crit_done) / max(stat['critical_offered'], 1),
                n_meas=len(meas_y), created=stat['created'],
                d_hop=stat['drop_hop']/max(stat['offered'],1),
                d_buf=stat['drop_buf']/max(stat['offered'],1),
                d_unr=stat['drop_unreach']/max(stat['offered'],1),
                d_link=stat.get('lost_link',0)/max(stat['offered'],1),
                d_droplink=stat.get('drop_link',0)/max(stat['offered'],1),
                n_copies=stat['dup'], n_arrivals=stat.get('arrivals', 0),
                ctrl_per_pkt=stat['ctrl_bytes']/max(stat['offered'],1),
                nrl=stat['ctrl_bytes']/max(stat['delivered'],1),
                energy_per_del=((stat['e_tx']+stat['e_rx']+stat['e_idle'])
                                /max(stat['delivered'],1)),
                energy_per_pkt=((stat['e_tx']+stat['e_rx']+stat['e_idle'])
                                /max(stat['offered'],1)),
                energy_eff=(stat['delivered']
                            /max(stat['e_tx']+stat['e_rx']+stat['e_idle'],1e-9)),
                n_delivered=stat['delivered'], n_created=stat['created'], offered=stat['offered'], critical_offered=stat['critical_offered'],
                ctrl_bytes=stat['ctrl_bytes'], n_tx=stat['tx'],
                energy_J=stat['e_tx']+stat['e_rx']+stat['e_idle'],
                sum_delay=float(np.sum(stat['delay'])) if stat['delay'] else 0.0,
                d_flight=in_flight/max(stat['offered'],1))


# ----------------------------------------------------------------- policies
SN2 = SIG_SH ** 2 + SIG_MEAS ** 2

# Certification rule: the product of per-hop marginals where the route covariance
# B_pi Sigma B_pi^T + Sigma_chi has no negative off-diagonal entry (the hop vector
# is then associated and the product is a lower bound), and the union bound,
# valid under any dependence, otherwise. SIGN_TEST = False certifies on the
# product unconditionally, for comparison only.
SIGN_TEST = True
# When True, a map-assisted baseline whose own plug-in reliability falls short
# of R_min duplicates onto a relay-disjoint route instead of simply forwarding.
# Off by default.
DUP_BASELINE = False

# Set to a list to collect one record per certified route, for the calibration
# figure: (certified bound, true delivery probability, hops, scene seed). The
# bound and the true probability are both already computed at certification
# time; this only keeps them. Left as None the simulator is unchanged.
CALIB = None
CALIB_ALL = None      # per critical decision: bound, true prob, outcome
DELIVERED = None      # pids of critical packets delivered (any copy)


ASSOC_LOG = []
def route_cov_associated(Am, Sig, idx, E=None, pos=None):
    if len(idx) < 2 or Sig is None:
        return True
    Ap = Am[idx].toarray() if issparse(Am) else np.asarray(Am)[idx]
    if isinstance(Sig, tuple):
        C = Ap @ cho_solve(Sig[0], Ap.T, check_finite=False)
    else:
        C = Ap @ Sig @ Ap.T
    if E is None or pos is None:
        raise RuntimeError("the sign test requires the edge list E and positions pos")
    edges = np.asarray(E)[np.asarray(idx, dtype=int)]
    mids = 0.5 * (np.asarray(pos)[edges[:,0], :2] + np.asarray(pos)[edges[:,1], :2])
    d2 = np.sum((mids[:,None,:] - mids[None,:,:])**2, axis=2)
    C = C + (SIG_SH**2) * np.exp(-d2/(2.0*110.0**2))
    off = C[~np.eye(len(idx), dtype=bool)]
    return bool((off >= -1e-12).all())


def make_policy(kind):
    """kind: greedy | meas | point | self_evaluated | margin | proposed | perfect_knowledge

    `margin` is the engineering alternative to the predictive machinery: it
    carries the same belief as `proposed`, but instead of integrating the outage
    over the posterior it routes on the posterior mean and certifies on the
    reliability evaluated at `mz - k * sd`, a fixed scalar safety factor. `k`
    comes from `cfg['lcb_k']`. It isolates what the predictive variance buys
    beyond a margin, which the `proposed` / `self_evaluated` pair cannot: those differ in
    the belief, not in how the belief is used.
    """
    def policy(net, E, Am, dist, A, y, prior_in, stats, cfg, claims):
        n, K, Rmin = cfg['N'], cfg['K'], cfg['Rmin']
        s_true = None
        Sig_ref = None          # posterior factorization, for the sign test
        if kind == 'perfect_knowledge':
            s_true, _, _ = net.true_snr(E)
            sd = np.zeros(len(E)); mz = s_true
        elif kind == 'greedy':
            mz = PTX - fspl(dist) - NOISE_DBM          # free-space guess, no map
            sd = np.zeros(len(E))
        else:
            cov, hrep, miss = prior_in
            m0, s0 = rule_prior(cov, hrep, miss, stats)
            if kind in ('proposed', 'text_raw', 'lcb', 'point_route_predictive_cert'):
                m0, s0, _, _ = self_evaluate(m0, s0, A, y, SN2)
                if claims:
                    m0, s0 = fuse_claims(m0, s0, claims, stats, A, y,
                                         validate=(kind in ('proposed', 'lcb', 'point_route_predictive_cert')))
            elif kind == 'self_evaluated':
                m0, s0, _, _ = self_evaluate(m0, s0, A, y, SN2)
            elif kind == 'measurement_only':
                m0, s0 = np.zeros(NC), np.full(NC, 0.10)
            mu, Sig = posterior(m0, s0, A, y, SN2)
            kappa = 1.0
            if cfg.get('self_cal') and kind == 'proposed':
                # Self-calibration: score the previous belief on the observations
                # that arrived since it was formed (one-step-ahead, before they
                # enter the belief) and rescale the predictive spread so that its
                # variance matches the realized prediction errors.
                from scipy.special import polygamma
                st = cfg.setdefault('_cal', dict(n=0, prev=None, R=0.0, V=0.0, kappa2=1.0, hist=[]))
                nA = A.shape[0]
                if st['prev'] is not None and nA > st['n']:
                    mu_p, Sig_p = st['prev']
                    An = A[st['n']:nA]; yn = y[st['n']:nA]
                    r = yn - np.asarray(An @ mu_p).ravel()
                    vp = link_var(An, Sig_p) + SIG_SH ** 2
                    c_obs = SIG_MEAS ** 2 + (10.0 / np.log(10.0)) ** 2 * float(polygamma(1, cfg['K']))
                    f = cfg.get('cal_forget', 0.9)
                    st['R'] = f * st['R'] + float(np.sum(r ** 2 - c_obs))
                    st['V'] = f * st['V'] + float(np.sum(vp))
                    st['kappa2'] = float(np.clip(st['R'] / max(st['V'], 1e-9),
                                                 cfg.get('cal_lo', 0.1), cfg.get('cal_hi', 4.0)))
                st['n'] = nA; st['prev'] = (mu, Sig)
                st['hist'].append(st['kappa2'])
                kappa = float(np.sqrt(st['kappa2']))
            z = np.asarray(Am @ mu).ravel()
            v = link_var(Am, Sig) + SIG_SH ** 2
            Sig_ref = Sig
            mz = PTX - fspl(dist) - z - NOISE_DBM
            sd = kappa * np.sqrt(np.maximum(v, 1e-9))
            cfg['_edge_sd'] = {(min(int(a), int(b)), max(int(a), int(b))): float(sd[k])
                               for k, (a, b) in enumerate(E)}

        pred = (pout_K_pred(mz, sd, K)
                if kind in ('proposed', 'text_raw', 'self_evaluated', 'measurement_only') else pout_K(mz, K))
        # `margin` routes on the mean and certifies on a scalar safety factor
        pred_c = (pout_K(mz - cfg.get('lcb_k', 1.0) * sd, K)
                  if kind == 'lcb' else pred)
        if kind == 'point_route_predictive_cert':
            # route on the posterior mean, certify on the predictive integral
            pred_c = pout_K_pred(mz, sd, K)
            pred = pout_K(mz, K)
        W = wt(pred)
        srcs = list(range(1, n))
        R1 = routes_from(E, W, n, srcs, 0)
        table = {}
        for s_, p in R1.items():
            table[s_] = p[1] if p and len(p) > 1 else None

        rel = 1.0 - pred_c
        eidx = {(min(a, b), max(a, b)): k for k, (a, b) in enumerate(E)}
        _route_edges = sorted({eidx[(min(u,v), max(u,v))]
            for pth in R1.values() if pth and len(pth)>1
            for u,v in zip(pth[:-1],pth[1:])})
        _route_edge_pos = {ee:kk for kk,ee in enumerate(_route_edges)}
        if _route_edges:
            if Sig_ref is not None:
                _Ar = Am[_route_edges].toarray() if issparse(Am) else np.asarray(Am)[_route_edges]
                _Croute = _Ar @ cho_solve(Sig_ref[0], _Ar.T, check_finite=False) if isinstance(Sig_ref, tuple) else _Ar @ Sig_ref @ _Ar.T
            else:
                _Croute = np.zeros((len(_route_edges),len(_route_edges)))
            _edges_array = np.asarray(E)[_route_edges]
            _mids = 0.5*(net.pos[_edges_array[:,0],:2]+net.pos[_edges_array[:,1],:2])
            _d2 = np.sum((_mids[:,None,:]-_mids[None,:,:])**2,axis=2)
            _Croute += (SIG_SH**2)*np.exp(-_d2/(2.0*110.0**2))
        else:
            _Croute = np.zeros((0,0))


        _prob_cache = {}
        def prob_of(path):
            if not path or len(path) < 2:
                return None
            key = tuple(path)
            if key in _prob_cache:
                return _prob_cache[key]
            idx = [eidx[(min(a, b), max(a, b))]
                   for a, b in zip(path[:-1], path[1:])]
            prod = float(np.prod(rel[idx]))
            ridx = [_route_edge_pos[j] for j in idx]
            Cpath = _Croute[np.ix_(ridx, ridx)]
            off = Cpath[~np.eye(len(ridx), dtype=bool)]
            associated = bool(len(off) == 0 or (off >= -1e-12).all())
            ASSOC_LOG.append(associated)
            if associated:
                union = float(max(0.0, 1.0 - pred_c[idx].sum()))
                value = max(prod, union)
            else:
                value = float(max(0.0, 1.0 - pred_c[idx].sum()))
            _prob_cache[key] = value
            return value

        st, At, _ = net.true_snr(E)
        rel_t = 1.0 - pout_K(st, K)

        def true_prob_of(path):
            if not path or len(path) < 2:
                return None
            return float(np.prod([rel_t[eidx[(min(a, b), max(a, b))]]
                                  for a, b in zip(path[:-1], path[1:])]))

        def certify(i):
            p1 = R1.get(i)
            ph = prob_of(p1)
            if ph is None:
                return False, None
            if ph >= Rmin:
                return True, None
            banned = set(p1[1:-1]) if len(p1) > 2 else set()
            p2 = routes_from(E, W, n, [i], 0, banned=banned).get(i) if banned else None
            return False, (p2 if p2 and len(p2) > 1 else None)

        if kind == 'proposed' and cfg.get('gap_log') is not None:
            cfg['_gap_k'] = cfg.get('_gap_k', -1) + 1
            if cfg['_gap_k'] % cfg.get('gap_every', 4) == 2 and Sig_ref is not None:
                cfg['_relm'] = 1.0 - pred_c
                _gap_hook(cfg, net, E, Am, Sig_ref, mz, W, R1, prob_of, rel_t, n, K, dist)
        certify.true_prob = lambda i: true_prob_of(R1.get(i))
        certify.bound = lambda i: prob_of(R1.get(i))
        certify.path = lambda i: R1.get(i)
        n_ = n - 1
        if kind in ('greedy', 'perfect_knowledge'):
            certify.ctrl = n_ * CTRL['beacon']
        else:
            # position beacons, the broadcast link costs, and, for the full
            # framework, the structured claims pushed to the swarm
            certify.ctrl = n_ * CTRL['beacon'] + len(E) * CTRL['cost_entry']
            if kind in ('proposed', 'text_raw', 'lcb', 'point_route_predictive_cert'):
                certify.ctrl += int(cfg.get('claim_rate', 0)) * CTRL['claim']
        return table, certify, W
    return policy


def always_dup_policy(kind='point'):
    """Duplicate every critical packet, whatever the belief says.

    The upper reference for the duplication question: it spends a second copy
    on every critical packet, so the delivery it reaches is what duplication
    alone can buy at the chosen `kind`'s routing. Paired with `dup_budget = 0`
    on the same `kind`, it brackets the contribution of the copy from both
    sides. Note that the copy still competes for the same radio, so this is
    not an upper bound on delivery -- it can lose to selective duplication.
    """
    base = make_policy(kind)
    def policy(*a, **k):
        table, certify, W = base(*a, **k)
        def cert2(i):
            ok, alt = certify(i)
            if alt is None:              # certified, so no disjoint path was
                p1 = certify.path(i)     # computed; compute one now
                if p1 and len(p1) > 2:
                    net, E = a[0], a[1]
                    cfg = a[8] if len(a) > 8 else k.get('cfg')
                    alt = routes_from(E, W, cfg['N'], [i], 0,
                                      banned=set(p1[1:-1])).get(i)
                    alt = alt if alt and len(alt) > 1 else None
            return False, alt            # never certify: always duplicate
        cert2.true_prob = certify.true_prob
        cert2.bound = getattr(certify, 'bound', lambda _: None)
        cert2.path = certify.path
        cert2.ctrl = certify.ctrl
        return table, cert2, W
    return policy


# ----------------------------------------------------------------- text modality
# Extraction quality measured on 49 real FAA NOTAMs with a locally hosted
# Qwen2.5-7B-Instruct extractor (recall 1.000, precision 0.857, coordinate
# string exact 12/12). Claims carrying an explicit coordinate therefore have
# negligible location error; free-text claims retain a gross-error tail.
LLM = dict(recall=1.000, precision=0.857, near_sd=15.0, gross_frac=0.0,
           gross_lo=200.0, gross_hi=1200.0, w_max=0.70, gamma=1.5)


def cells_within(qx, qy, radius):
    i = np.arange(GRID) * CELL + CELL / 2
    X, Y = np.meshgrid(i, i, indexing='ij')
    return (((X - qx) ** 2 + (Y - qy) ** 2) <= radius ** 2).ravel()


def generate_claims(pre, post, rng, llm=LLM, n_max=None):
    """Situational reports about the structures that changed."""
    key = lambda b: (round(b['cx'], 3), round(b['cy'], 3), round(b['h'], 3))
    kp, ko = {key(b) for b in pre}, {key(b) for b in post}
    gone = [b for b in pre if key(b) not in ko and b['h'] > Z_CORR]
    new = [b for b in post if key(b) not in kp and b['h'] > Z_CORR]
    claims = []
    for b, typ in [(b, 'cleared') for b in gone] + [(b, 'obstructed') for b in new]:
        if rng.random() > llm['recall']:
            continue
        if rng.random() < llm['gross_frac']:
            ang = rng.uniform(0, 2 * np.pi); d = rng.uniform(llm['gross_lo'], llm['gross_hi'])
            dx, dy, r = d * np.cos(ang), d * np.sin(ang), 200.0
        else:
            dx, dy = rng.normal(0, llm['near_sd'], 2)
            r = max(b['w'], b['d']) / 2 + 50.0
        claims.append(dict(x=float(np.clip(b['cx'] + dx, 0, AREA)),
                           y=float(np.clip(b['cy'] + dy, 0, AREA)), typ=typ, r=r))
    n_false = int(round((1.0 / max(llm['precision'], 1e-6) - 1.0) * max(len(claims), 1)))
    for _ in range(n_false):
        claims.append(dict(x=rng.uniform(0, AREA), y=rng.uniform(0, AREA),
                           typ='obstructed' if rng.random() < 0.5 else 'cleared', r=200.0))
    rng.shuffle(claims)
    return claims if n_max is None else claims[:n_max]


def fuse_claims(m0, sd0, claims, stats, A=None, y=None, validate=True, llm=LLM):
    """Mixture update of the prior, gated by agreement with the innovations."""
    mu, sd = m0.copy(), sd0.copy()
    if A is not None and len(y) > 0:
        iota = y - A @ m0
        v0 = sq_times(A, sd0 ** 2) + SN2
        z = iota / np.sqrt(v0)
    for cl in claims:
        msk = cells_within(cl['x'], cl['y'], cl['r'])
        if not msk.any():
            continue
        if cl['typ'] == 'obstructed':
            m_r, s_r, sign = stats['mean'], 0.08, +1.0
        else:
            m_r, s_r, sign = 0.0, 0.05, -1.0
        w = llm['w_max']
        if validate and A is not None and len(y) > 0:
            mass = np.asarray(A[:, msk].sum(1)).ravel()
            sel = mass > 20.0
            if sel.any():
                e = float(np.average(z[sel], weights=mass[sel]))
                w = llm['w_max'] / (1.0 + np.exp(-llm['gamma'] * sign * e))
            else:
                w = 0.5 * llm['w_max']
        m_new = (1 - w) * mu[msk] + w * m_r
        var = (1 - w) * sd[msk] ** 2 + w * s_r ** 2 + w * (1 - w) * (mu[msk] - m_r) ** 2
        mu[msk], sd[msk] = m_new, np.sqrt(var)
    return mu, sd


# ----------------------------------------------------------------- baselines
def make_baseline(kind):
    """Reference protocols with their own control traffic.

    gpsr   : greedy geographic forwarding with perimeter recovery [Karp & Kung]
    aodv   : reactive route discovery, RREQ flood + unicast RREP
    olsr   : proactive link-state with periodic topology broadcasts
    sls : smoothed link-state routing
    pe_gr : greedy forwarding on a point-estimate channel map
    pe_dar: global delay-aware route on the same point-estimate map
    pe_bn : max-min reliability route on a map assumed exact
    """
    Qtab = {}

    def policy(net, E, Am, dist, A, y, prior_in, stats, cfg, claims):
        n, K, Rmin = cfg['N'], cfg['K'], cfg['Rmin']
        n_ = n - 1
        ctrl = 0

        if kind in ('gpsr', 'aodv', 'olsr', 'sls'):
            mz = PTX - fspl(dist) - NOISE_DBM          # no map: distance only
            sd = np.zeros(len(E))
            pred = pout_K(mz, K)
            if kind == 'gpsr':
                ctrl = n_ * CTRL['beacon']
            elif kind == 'aodv':
                ctrl = n_ * (CTRL['rreq'] * n_ + CTRL['rrep'])   # flood + reply
            elif kind == 'olsr':
                ctrl = n_ * CTRL['tc'] * 3                       # MPR-reduced flood
            else:
                ctrl = n_ * CTRL['hello']
        else:
            cov, hrep, miss = prior_in
            m0, s0 = rule_prior(cov, hrep, miss, stats)
            mu, Sig = posterior(m0, s0, A, y, SN2)
            z = np.asarray(Am @ mu).ravel()
            mz = PTX - fspl(dist) - z - NOISE_DBM
            sd = np.zeros(len(E))                       # point estimate: no spread
            pred = pout_K(mz, K)
            ctrl = n_ * CTRL['beacon'] + len(E) * CTRL['cost_entry']

        if kind == 'gpsr':
            W = dist.copy()                             # greedy: minimise distance
        elif kind == 'aodv':
            # reactive: the route is the one discovered at the last refresh and
            # is used until it breaks, so it is a min-hop path on a stale view
            W = np.ones(len(E))
        elif kind == 'olsr':
            # proactive link-state with a hop-count metric on a fresh view,
            # but no notion of link quality
            W = np.ones(len(E)) + 0.001 * dist
        elif kind == 'pe_gr':
            W = dist * (1.0 + 4.0 * pred)               # greedy, map-weighted
        elif kind == 'pe_bn':
            W = wt(pred, hop_cost=0.0) ** 3 + LAMBDA_HOP   # emphasise the worst hop
        elif kind == 'sls':
            W = wt(pred)
            for k_, (a_, b_) in enumerate(E):
                key = (int(a_), int(b_))
                Qtab[key] = 0.9 * Qtab.get(key, W[k_]) + 0.1 * W[k_]
                W[k_] = Qtab[key]
        else:                                           # pe_dar
            W = wt(pred)

        srcs = list(range(1, n))
        R1 = routes_from(E, W, n, srcs, 0)
        table = {s_: (p[1] if p and len(p) > 1 else None) for s_, p in R1.items()}

        rel = 1.0 - pred
        eidx = {(min(a_, b_), max(a_, b_)): k_ for k_, (a_, b_) in enumerate(E)}

        def prob_of(path):
            if not path or len(path) < 2:
                return None
            return float(np.prod([rel[eidx[(min(u, v), max(u, v))]]
                                  for u, v in zip(path[:-1], path[1:])]))

        st, _, _ = net.true_snr(E)
        rel_t = 1.0 - pout_K(st, K)

        def certify(i):
            p1 = R1.get(i)
            ph = prob_of(p1)
            ok = ph is not None and ph >= Rmin
            if ok or not DUP_BASELINE or not p1 or len(p1) <= 2:
                return ok, None
            # PE-DAR with selective duplication: the copy is activated by the
            # protocol's own plug-in reliability, which is the 5G activation
            # rule of [21]-[23]. The second route is relay-disjoint and chosen
            # on the same weights, exactly as the proposed framework chooses it,
            # so the two differ only in the reliability the decision is made on.
            p2 = routes_from(E, W, n, [i], 0, banned=set(p1[1:-1])).get(i)
            return False, (p2 if p2 and len(p2) > 1 else None)

        certify.true_prob = lambda i: (
            None if not R1.get(i) or len(R1[i]) < 2 else
            float(np.prod([rel_t[eidx[(min(u, v), max(u, v))]]
                           for u, v in zip(R1[i][:-1], R1[i][1:])])))
        certify.path = lambda i: R1.get(i)
        certify.ctrl = ctrl
        return table, certify, W
    return policy


GAP_Z = {}
def _gap_hook(cfg, net, E, Am, Sig, mz, W, R1, prob_of, rel_t, n, K, dist):
    """Exact branch-and-bound for the most reliable route (common QMC points).

    With one set of standard-normal points Z and the Cholesky factor built
    row by row along the route, the estimate for a prefix uses exactly the
    same per-sample link SNRs as for any extension, so the estimated joint
    delivery of a prefix bounds that of every extension from above.  Pruning
    at the incumbent therefore returns the maximiser of the estimate over all
    simple routes of at most Hmax hops (unless the node cap is hit)."""
    import networkx as nx, time as _time
    from scipy.stats import qmc, norm
    Hmax = cfg.get('Hmax', 10); NQ = cfg.get('gap_nq', 2048)
    if Hmax not in GAP_Z:
        u = qmc.Sobol(48, scramble=True, seed=1234).random(NQ)
        GAP_Z[Hmax] = norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
    Z = GAP_Z[Hmax]
    rng = np.random.default_rng(cfg['_seed'] * 7919 + cfg['_gap_k'])
    srcs = [s_ for s_, p in R1.items() if p and len(p) > 2]
    if not srcs:
        return
    pick = rng.choice(srcs, size=min(3, len(srcs)), replace=False)
    Ad = Am.toarray() if issparse(Am) else np.asarray(Am)
    Ea = np.asarray(E)
    eidx = {(min(int(a), int(b)), max(int(a), int(b))): k for k, (a, b) in enumerate(Ea)}
    Call = Ad @ cho_solve(Sig[0], Ad.T, check_finite=False)
    m = 0.5 * (net.pos[Ea[:, 0], :2] + net.pos[Ea[:, 1], :2])
    d2 = np.sum((m[:, None, :] - m[None, :, :]) ** 2, axis=2)
    Cf = Call + SIG_SH ** 2 * np.exp(-d2 / (2.0 * 110.0 ** 2))
    adj = {}
    for k, (a, b) in enumerate(Ea):
        adj.setdefault(int(a), []).append((int(b), k)); adj.setdefault(int(b), []).append((int(a), k))
    relm = cfg['_relm']
    cap = cfg.get('gap_cap', 300000)

    def ext(state, k):
        idx, Lrows, prod = state
        c = Cf[k, idx] if idx else np.zeros(0)
        H = len(idx)
        if H:
            Lm = np.array(Lrows)  # H x H lower-triangular
            l = np.linalg.solve(Lm, c) if H > 1 else c / Lm[0, 0]
            dd = np.sqrt(max(Cf[k, k] - float(l @ l), 1e-12))
            row = np.concatenate([l, [dd]])
        else:
            row = np.array([np.sqrt(Cf[k, k])])
        lam = mz[k] - Z[:, :H + 1] @ row
        pr = prod * (1.0 - pout_K(lam, K))
        newL = [np.concatenate([r_, [0.0]]) for r_ in Lrows] + [row]
        return (idx + [k], newL, pr)

    def eval_path(path):
        st = ([], [], np.ones(Z.shape[0]))
        for a, b in zip(path[:-1], path[1:]):
            st = ext(st, eidx[(min(a, b), max(a, b))])
        idx = st[0]
        return float(st[2].mean()), float(np.prod(rel_t[idx])), len(idx)

    for s_ in pick:
        s_ = int(s_); p1 = R1[s_]
        t0 = _time.time()
        ex1 = eval_path(p1)
        def run_bb(hlim):
            best = [ex1[0], list(p1)]
            nodes = [0]; hit = [False]
            def dfs(path, st):
                if nodes[0] >= cap:
                    hit[0] = True; return
                u = path[-1]; H = len(st[0])
                kids = []
                for v, k in adj.get(u, []):
                    if v in path: continue
                    if relm[k] <= best[0]: continue          # marginal bound
                    if v != 0 and H + 1 >= hlim: continue
                    nst = ext(st, k); nodes[0] += 1
                    val = float(nst[2].mean())
                    if val <= best[0] + 1e-12: continue      # prefix bound
                    kids.append((val, v, nst))
                kids.sort(key=lambda x: -x[0])
                for val, v, nst in kids:
                    if val <= best[0] + 1e-12: continue
                    if v == 0:
                        best[0] = val; best[1] = path + [0]
                    else:
                        dfs(path + [v], nst)
            dfs([s_], ([], [], np.ones(Z.shape[0])))
            return best, nodes[0], hit[0]
        best, nn, hh = run_bb(Hmax)
        nodes = [nn]; hit = [hh]
        bestH, _, hitH = run_bb(ex1[2])
        exH = eval_path(bestH[1])
        exb = eval_path(best[1])
        t_bb = _time.time() - t0
        G = nx.Graph()
        for k, (a, b) in enumerate(Ea):
            G.add_edge(int(a), int(b), w=float(W[k]))
        top5 = []
        for jj, p in enumerate(nx.shortest_simple_paths(G, s_, 0, weight='w')):
            if len(p) - 1 <= Hmax: top5.append(p)
            if len(top5) >= 5 or jj >= 60 or _time.time() - t0 > t_bb + 20: break
        if not top5: top5 = [list(p1)]
        ev5 = [eval_path(p) for p in top5]
        j5 = int(np.argmax([e[0] for e in ev5])); ex5 = ev5[j5]
        cfg['gap_log'].append(dict(seed=cfg['_seed'], k=cfg['_gap_k'], src=s_, nodes=nodes[0],
            exhaustive=int(not hit[0]), t_bb=round(t_bb, 3), t_all=round(_time.time() - t0, 3),
            p1_exact=ex1[0], p1_true=ex1[1], p1_h=ex1[2], p1_lb=prob_of(p1),
            best_exact=exb[0], best_true=exb[1], best_h=exb[2], best_is_p1=int(best[1] == list(p1)),
            best5_exact=ex5[0], best5_true=ex5[1], best5_h=ex5[2], best5_rank=j5, bestH_exact=exH[0], bestH_true=exH[1], bestH_h=exH[2], exhH=int(not hitH)))
