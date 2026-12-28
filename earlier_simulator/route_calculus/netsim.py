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


KR_LIN = 0.0    # Rician K-factor, linear; 0 is Rayleigh. Set per episode by set_fading().

def set_fading(cfg):
    global KR_LIN
    kd = cfg.get('Kr_dB')
    KR_LIN = 0.0 if kd is None else float(10.0 ** (kd / 10.0))


def p_out(snr_db):
    """Single-attempt outage: Rayleigh, or Rician of factor KR_LIN with unit mean power."""
    x = np.power(10.0, (GTH - snr_db) / 10.0)
    if KR_LIN <= 0.0:
        return 1.0 - np.exp(-x)
    from scipy.stats import ncx2
    return ncx2.cdf(2.0 * (1.0 + KR_LIN) * x, 2, 2.0 * KR_LIN)


def fade_lin(rng, n):
    """n unit-mean power gains of the current fading model."""
    if KR_LIN <= 0.0:
        return rng.standard_exponential(n)
    z = (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2.0)
    return np.abs(np.sqrt(KR_LIN / (KR_LIN + 1.0)) + np.sqrt(1.0 / (KR_LIN + 1.0)) * z) ** 2


_PIL = {}
def pilot_stats(n):
    """Known mean and variance (dB, dB^2) of 10 log10 of the mean of n power gains."""
    key = (KR_LIN, int(n))
    if key not in _PIL:
        if KR_LIN <= 0.0:
            from scipy.special import polygamma
            c = 10.0 / np.log(10.0)
            _PIL[key] = (c * (digamma(n) - np.log(n)), c * c * float(polygamma(1, n)))
        else:
            r = np.random.default_rng(12345)
            z = (r.standard_normal((400000, n)) + 1j * r.standard_normal((400000, n))) / np.sqrt(2.0)
            g = np.abs(np.sqrt(KR_LIN / (KR_LIN + 1.0)) + np.sqrt(1.0 / (KR_LIN + 1.0)) * z) ** 2
            v = 10.0 * np.log10(g.mean(1))
            _PIL[key] = (float(v.mean()), float(v.var()))
    return _PIL[key]


def pilot_resid(rng, K):
    return 10.0 * np.log10(fade_lin(rng, K).mean() + 1e-12) - pilot_stats(K)[0]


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


def self_evaluate(mu0, sd0, A, y, sn2, z_thr=2.0, min_len=50.0, w=None):
    """Innovation-based audit: global staleness variance + local flagging.
    `w` (optional) weights each observation, e.g. a forgetting factor."""
    if len(y) == 0:
        return mu0, sd0, 0.0, 0
    iota = y - A @ mu0
    v0 = sq_times(A, sd0 ** 2) + sn2
    wv = np.ones(len(y)) if w is None else np.asarray(w, float)
    tau2 = max(0.0, float(np.sum(wv * (iota ** 2 - v0)) / max(np.sum(wv * rowsq(A)), 1e-9)))
    z = np.abs(iota) / np.sqrt(v0)
    Lm = np.asarray(A.T @ wv).ravel()
    score = np.asarray(A.T @ (wv * z)).ravel() / np.maximum(Lm, 1e-9)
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
    if len(y) > 0 and np.ndim(sn2) > 0:
        from scipy.sparse import diags as _diags
        Aw = _diags(1.0 / np.sqrt(sn2)) @ A
        P = P + (as_dense(Aw.T @ Aw) if issparse(Aw) else Aw.T @ Aw)
    elif len(y) > 0:
        AtA = as_dense((A.T @ A)) if issparse(A) else A.T @ A
        P = P + AtA / sn2
    c = cho_factor(P, lower=True, check_finite=False)
    if len(y) == 0:
        return mu0, (c,)
    rhs = (np.asarray(A.T @ ((y - A @ mu0) / sn2)).ravel() if np.ndim(sn2) > 0
           else np.asarray(A.T @ (y - A @ mu0)).ravel() / sn2)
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
        if self.cfg.get('_rtX') is not None:
            z = self.rt_z(E[:, 0], E[:, 1])
        else:
            z = Am @ self.alpha + self.shadow(0.5 * (A1[:, :2] + B1[:, :2]))
        return PTX - fspl(d) - z - NOISE_DBM, Am, d

    def rt_z(self, I, J):
        """Ray-traced excess loss over free space: nearest corridor grid point, or
        (cfg rt_interp) bilinear in each endpoint over the grid-point centers.
        Values are clipped to [-10, rt_ceil] dB; pairs without a path take the ceiling."""
        X = self.cfg['_rtX']; ceil = float(self.cfg.get('rt_ceil', 60.0))
        Pi, Pj = self.pos[np.atleast_1d(I)], self.pos[np.atleast_1d(J)]
        val = lambda a, b: np.where(a == b, 0.0, np.clip(np.nan_to_num(X[a, b].astype(float), nan=ceil), -10.0, ceil))
        if not self.cfg.get('rt_interp'):
            g = lambda P: (np.clip((P[:, 0] // CELL).astype(int), 0, GRID - 1) * GRID
                           + np.clip((P[:, 1] // CELL).astype(int), 0, GRID - 1))
            return val(g(Pi), g(Pj))
        def corners(P):
            u = np.clip(P[:, :2] / CELL - 0.5, 0.0, GRID - 1.0)
            i0 = np.minimum(np.floor(u).astype(int), GRID - 2); fr = u - i0
            out = []
            for dx in (0, 1):
                for dy in (0, 1):
                    w = (fr[:, 0] if dx else 1 - fr[:, 0]) * (fr[:, 1] if dy else 1 - fr[:, 1])
                    out.append(((i0[:, 0] + dx) * GRID + (i0[:, 1] + dy), w))
            return out
        z = np.zeros(len(Pi))
        for a, wa in corners(Pi):
            for b, wb in corners(Pj):
                z += wa * wb * val(a, b)
        return z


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


def schedule_cs(senders, rng, pos, d_cs):
    """Half-duplex matching with carrier sensing: a transmitter defers if an
    already chosen transmitter lies within d_cs, so the channel is reused only
    beyond the sensing range and concurrent transmissions interfere."""
    order = rng.permutation(len(senders))
    busy, chosen, txp = set(), [], []
    for k in order:
        i, j = senders[k]
        if i in busy or j in busy:
            continue
        if txp and np.min(np.hypot(*(np.array(txp) - pos[i, :2]).T)) < d_cs:
            continue
        busy.add(i); busy.add(j); chosen.append((i, j, k)); txp.append(pos[i, :2])
    return chosen


def inr_from(net, tx, nodes):
    """Large-scale interference-to-noise ratio (linear) from each transmitter in
    `tx` at each node in `nodes`, through path loss, obstruction and shadowing."""
    tx = np.asarray(tx, int); nodes = np.asarray(nodes, int)
    if len(tx) == 0:
        return np.zeros((0, len(nodes)))
    I = np.repeat(tx, len(nodes)); J = np.tile(nodes, len(tx))
    A1, B1 = net.pos[I], net.pos[J]
    d = np.linalg.norm(A1[:, :2] - B1[:, :2], axis=1)
    Am_ = path_matrix(A1, B1)
    z = Am_ @ net.alpha + net.shadow(0.5 * (A1[:, :2] + B1[:, :2]))
    g = 10.0 ** ((PTX - fspl(d) - z - NOISE_DBM) / 10.0)
    g[I == J] = 0.0
    return g.reshape(len(tx), len(nodes))


def _psi_edges(cfg, E):
    """Interference level the belief accounts for (modeled mode): the larger of
    the levels sensed at the two ends over the last refresh interval."""
    p = cfg.get('_psi_nodes')
    if cfg.get('intf') != 'modeled' or p is None:
        return 0.0
    E = np.asarray(E).reshape(-1, 2)
    return np.maximum(p[E[:, 0]], p[E[:, 1]])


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
    rng_drop = np.random.default_rng(seed + 62_000)
    rng_ifade = np.random.default_rng(seed + 63_000)
    psi_sum = np.zeros(cfg['N']); psi_cnt = np.zeros(cfg['N'])
    psi_win = []            # realized interference level per node, per refresh interval
    cert_rec = []           # certified decisions, scored after the episode under interference
    snap = {}
    set_fading(cfg)
    cfg['_seed'] = seed
    rng = rng_world
    pre = gen_buildings(rng_world)
    post = obsolesce(pre, cfg['rho'], np.random.default_rng(seed + 777), cfg['change'])
    alpha, shadow = alpha_of(post), Shadow(rng_world)
    claims_all = generate_claims(pre, post, rng_claim) if cfg.get('use_text') else []
    net = Network(cfg, rng_world, alpha, shadow)

    def _ztrue(i_, j_, Arow, mid_):
        if cfg.get('_rtX') is not None:
            return float(net.rt_z([int(i_)], [int(j_)])[0])
        return float((Arow @ alpha)[0] + shadow(mid_)[0])
    cov, hrep, miss = map_features(pre)
    # Missing-height prior uses pre-mission survey information only.
    # `alpha` is post-change ground truth and must never enter this prior.
    reported_tall = (cov > 0) & (hrep > Z_CORR)
    a_reported = 0.06 + 0.0016 * (hrep[reported_tall] - Z_CORR)
    stats = {'mean': float(a_reported.mean()) if len(a_reported) else 0.05,
             'sd': 0.05}

    K, Hmax, Q, dt = cfg['K'], cfg['Hmax'], cfg['Q'], cfg['dt']
    meas_A, meas_y = [], []
    meas_t, meas_v = [], []      # slot and extra (pilot) variance of each observation
    frozen_belief = None
    table, certify, Wcost = {}, None, None
    budget = [int(cfg.get('dup_budget', 1.0) * cfg['T'] * cfg['N'] * cfg['lam'] * cfg['p_crit'])]
    stat = dict(created=0, offered=0, critical_offered=0, delivered=0,
                drop_hop=0, drop_buf=0, drop_unreach=0, delay=[], hops=0,
                tx=0, cert=0, cert_bad=0, crit=0, dup=0, ctrl_bytes=0,
                e_tx=0.0, e_rx=0.0, e_idle=0.0)
    crit_done, seen = set(), set()
    cert_pids = set()

    claims_ev, t_ev = [], cfg.get('event_t')
    ev_times = list(cfg.get('event_ts') or ([t_ev] if t_ev is not None else []))
    ev_claims = []          # (start slot, claims) per event
    post_cur = post
    for t in range(cfg['T']):
        if t in ev_times:
            # dynamic scenario: new obstructions appear during the mission; the
            # truth switches at once and reports about them start to arrive
            k_ev = ev_times.index(t)
            post_ev = obsolesce(post_cur, cfg.get('event_rho', 0.5),
                                np.random.default_rng(seed + 888 + 1000 * k_ev), 'new')
            alpha = alpha_of(post_ev); net.alpha = alpha
            if cfg.get('use_text'):
                if cfg.get('claims_ev_override') is not None and k_ev == 0:
                    cl_k = list(cfg['claims_ev_override'])   # claims read from text by the language agent
                else:
                    cl_k = generate_claims(post_cur, post_ev, np.random.default_rng(seed + 41_000 + 1000 * k_ev))
                ev_claims.append((t, cl_k))
                if k_ev == 0:
                    claims_ev = cl_k
            post_cur = post_ev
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
        if t % cfg['tau_m'] == 0 and cfg.get('intf'):
            if psi_cnt.sum() > 0:
                m_ = np.where(psi_cnt > 0, psi_sum / np.maximum(psi_cnt, 1), psi_sum.sum() / psi_cnt.sum())
                psi_win.append(10.0 * np.log10(1.0 + m_))
                cfg['_psi_nodes'] = psi_win[-1]
            psi_sum[:] = 0.0; psi_cnt[:] = 0.0
        if t % cfg['tau_m'] == 0:
            snap['s'] = s_true.copy(); snap['eidx'] = dict(eidx)
            from scipy.sparse import vstack as spvstack
            A_live = spvstack(meas_A).tocsr() if meas_A else csr_matrix((0, NC))
            A_live.sort_indices()
            y_live = np.array(meas_y) if meas_y else np.zeros(0)
            cfg['_current_refresh_t'] = int(t)
            n_seen = min(len(claims_all),
                         int(cfg.get('claim_rate', 1.0) * (t // cfg['tau_m'] + 1)))
            claims_live = claims_all[:n_seen]
            for (t_k, cl_k) in ev_claims:
                if cl_k and t >= t_k + cfg.get('event_lag', 0):
                    n_ev = int(cfg.get('event_claim_rate', cfg.get('claim_rate', 1.0))
                               * ((t - t_k - cfg.get('event_lag', 0)) // cfg['tau_m'] + 1))
                    claims_live = claims_live + cl_k[:n_ev]
            freeze_after = cfg.get('freeze_belief_after')
            if freeze_after is not None and t >= freeze_after:
                if frozen_belief is None:
                    frozen_belief = (A_live.copy(), y_live.copy())
                A_use, y_use = frozen_belief
            else:
                A_use, y_use = A_live, y_live
            cfg['_live_measurement_count'] = len(y_live)
            if cfg.get('pilot_actual') or cfg.get('forget'):
                ov = SN2 + (np.array(meas_v) if cfg.get('pilot_actual') else 0.0)
                cfg['_obs_var'] = np.broadcast_to(ov, (len(y_live),)).astype(float)[:len(y_use)]
                if cfg.get('forget'):
                    age = (t - np.array(meas_t, float)) / cfg['tau_m']
                    cfg['_obs_w'] = (cfg['forget'] ** age)[:len(y_use)]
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
                        if ok and cfg.get('intf'):
                            _pa = certify.path(i)
                            if _pa and len(_pa) > 1:
                                cert_rec.append((len(psi_win), [(float(snap['s'][snap['eidx'][(min(u, v), max(u, v))]]), u, v)
                                                                for u, v in zip(_pa[:-1], _pa[1:])]))
                        if ok:
                            cert_pids.add(net.pid)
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
        if cfg.get('intf'):
            chosen = schedule_cs(senders, rng_sched, net.pos, cfg.get('d_cs', R_C))
            _txs = [c_[0] for c_ in chosen]
            _INR = inr_from(net, _txs, np.arange(cfg['N']))       # (n_tx, N)
        else:
            chosen = schedule(E, senders, rng_sched)
        for c_i, (i, j, _) in enumerate(chosen):
            pk = net.q[i].pop(0)
            e = eidx[(min(i, j), max(i, j))]
            f = 10 * np.log10(fade_lin(rng_fade, K) + 1e-12)
            _ipen = 0.0; _iobs = 0.0
            if cfg.get('intf') and (len(chosen) <= 1 or cfg['intf'] == 'mac_only'):
                psi_cnt[j] += 1
            if cfg.get('intf') and cfg['intf'] != 'mac_only' and len(chosen) > 1:
                _others = np.delete(_INR[:, j], c_i)                 # INR at j from the other transmitters
                _Ia = (_others[:, None] * np.stack([fade_lin(rng_ifade, K) for _ in _others])).sum(0)
                _ipen = 10.0 * np.log10(1.0 + _Ia)                 # per-attempt SINR penalty, dB
                psi_sum[j] += _others.sum(); psi_cnt[j] += 1       # interference the receiver measures
                if cfg['intf'] == 'unmodeled':
                    _iobs = 10.0 * np.log10(1.0 + _others.sum())     # the pilot SINR carries it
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
            _pilot_fading_residual = pilot_resid(rng_obs_fade, K)
            _extra_v = 0.0
            if cfg.get('pilot_actual'):
                # only the attempts actually made carry a pilot: the burst stops at
                # the first success, and the pilots share the data attempts' fading
                _ok = np.nonzero(s_true[e] + f >= GTH)[0]
                n_p = int(_ok[0]) + 1 if len(_ok) else K
                _pm, _pv = pilot_stats(n_p)
                _pilot_fading_residual = 10.0 * np.log10(np.mean(10.0 ** (f[:n_p] / 10.0)) + 1e-12) - _pm
                _extra_v = _pv
            _radio_obs = float(_ztrue(i, j, Am[e], _mid) + _pilot_fading_residual + _obs_noise + _iobs)
            _keep = not (cfg.get('meas_drop') and rng_drop.random() < cfg['meas_drop'])
            # Pilot/CSI preamble is observable for every scheduled burst,
            # independently of whether its data payload is decoded.
            if cfg.get('_observation_mode') != 'exogenous' and _keep:
                meas_A.append(Am[e]); meas_y.append(_radio_obs)
                meas_t.append(int(t)); meas_v.append(_extra_v)
                cfg.setdefault('_agentic_obs_slots', []).append(int(t))
                cfg.setdefault('_agentic_obs_routehit', []).append(_route_hit)
            if not (s_true[e] + f - _ipen >= GTH).any():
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
                    _pilot_fading_residual = pilot_resid(rng_obs_fade, K)
                    obs = float(_ztrue(ii, jj, Am[ee], mid)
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
                    _pfr = pilot_resid(rng_obs_fade, K)
                    obs = float(_ztrue(ii, jj, Am[ee], mid) + _pfr
                                + rng_meas.normal(0.0, SIG_MEAS))
                    meas_A.append(Am[ee]); meas_y.append(obs)
                    probed.add(keys[ee])
                    stat['e_tx'] += E_TX_J; stat['e_rx'] += E_RX_J
                    if ii != 0: stat['e_idle'] -= E_IDLE_J
                    if jj != 0: stat['e_idle'] -= E_IDLE_J
                    stat['probes'] = stat.get('probes', 0) + 1
        net.qhist.append([len(z) for z in net.q[1:]])

    in_flight = sum(len(z) for z in net.q[1:])
    if cfg.get('intf'):
        if psi_cnt.sum() > 0:
            m_ = np.where(psi_cnt > 0, psi_sum / np.maximum(psi_cnt, 1), psi_sum.sum() / psi_cnt.sum())
            psi_win.append(10.0 * np.log10(1.0 + m_))
        bad = 0; ptl = []
        for w_, hops in cert_rec:
            ps = psi_win[min(w_, len(psi_win) - 1)] if psi_win else np.zeros(cfg['N'])
            pt_ = float(np.prod([1.0 - pout_K(s_ - max(ps[u_], ps[v_]), K) for s_, u_, v_ in hops]))
            ptl.append(pt_); bad += int(pt_ < cfg['Rmin'])
        stat['cert_bad_i'] = bad
        stat['psi_med'] = float(np.median(np.concatenate(psi_win))) if psi_win else 0.0
    qh = np.array(net.qhist) if net.qhist else np.zeros((1, cfg['N'] - 1))
    return dict(pdr=stat['delivered'] / max(stat['offered'], 1), probes=stat.get('probes', 0), n_obs=len(meas_y), kappa2_final=(cfg.get('_cal') or {}).get('kappa2', 1.0), kappa2_mean=float(np.mean((cfg.get('_cal') or {}).get('hist', [1.0]))),
                delay=float(np.mean(stat['delay'])) if stat['delay'] else np.nan,
                tx_per_pkt=stat['tx'] / max(stat['offered'], 1),
                imbalance=float(np.mean(qh.std(axis=1))),
                cert_rate=stat['cert'] / max(stat['critical_offered'], 1),
                false_cert=stat['cert_bad'] / max(stat['critical_offered'], 1),
                false_cert_i=stat.get('cert_bad_i', -1) / max(stat['critical_offered'], 1),
                psi_med=stat.get('psi_med', 0.0),
                hops_total=stat['hops'],
                cert_undeliv=(len(cert_pids - crit_done) / max(len(cert_pids), 1)),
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


def _ov(cfg, y):
    """Per-observation noise variance (pilot-count aware), else the scalar SN2."""
    v = cfg.get('_obs_var')
    return v if v is not None and len(v) == len(y) else SN2


def _ow(cfg, y):
    w = cfg.get('_obs_w')
    return w if w is not None and len(w) == len(y) else None


def _sn2(cfg, y):
    v, w = _ov(cfg, y), _ow(cfg, y)
    if w is None:
        return v
    return np.broadcast_to(v, (len(y),)) / np.maximum(w, 1e-6)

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


def hunter_bound(m, s, C, K):
    """Hunter's bound 1 - [sum_h P(F_h) - sum_{tree} P(F_i, F_j)] with the pairwise
    joint failure probabilities of a maximum-weight spanning tree, each a bivariate
    Gauss-Hermite integral under the Gaussian law of the two hops."""
    H = len(m)
    p1 = pout_K_pred(m, s, K)
    x, w = H_GH, W_GH
    P = np.zeros((H, H))
    for i in range(H):
        for j in range(i + 1, H):
            c = C[i, j] / max(s[i] * s[j], 1e-12); c = float(np.clip(c, -0.999, 0.999))
            a = m[i] + s[i] * x[:, None]
            b = m[j] + s[j] * (c * x[:, None] + np.sqrt(1 - c * c) * x[None, :])
            P[i, j] = P[j, i] = float(((p_out(a) ** K) * (p_out(b) ** K) * w[:, None] * w[None, :]).sum())
    # Prim, maximum weight
    intree = [0]; tot = 0.0
    while len(intree) < H:
        best = (-1.0, None)
        for i in intree:
            for j in range(H):
                if j not in intree and P[i, j] > best[0]:
                    best = (P[i, j], j)
        tot += best[0]; intree.append(best[1])
    return float(max(0.0, 1.0 - (p1.sum() - tot)))


def exact_pred(m, C, K, n=512, reps=8, seed=0):
    """E[prod_h r(Lambda_h)] under Lambda ~ N(m, C), randomized QMC: (estimate, s.e.)."""
    from scipy.stats import qmc, norm as _norm
    H = len(m)
    L = np.linalg.cholesky(C + 1e-9 * np.eye(H))
    est = []
    for r in range(reps):
        u = qmc.Sobol(d=H, scramble=True, seed=seed * 1000 + r).random(n)
        Z = _norm.ppf(np.clip(u, 1e-12, 1 - 1e-12))
        Lam = m[None, :] + Z @ L.T
        est.append(np.prod(1.0 - pout_K(Lam, K), axis=1).mean())
    est = np.array(est)
    return float(est.mean()), float(est.std(ddof=1) / np.sqrt(reps))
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
            mz = PTX - fspl(dist) - NOISE_DBM - _psi_edges(cfg, E)          # free-space guess, no map
            sd = np.zeros(len(E))
        else:
            cov, hrep, miss = prior_in
            m0, s0 = rule_prior(cov, hrep, miss, stats)
            if kind in ('proposed', 'text_raw', 'lcb', 'point_route_predictive_cert'):
                m0, s0, _, _ = self_evaluate(m0, s0, A, y, _ov(cfg, y), w=_ow(cfg, y))
                if claims:
                    m0, s0 = fuse_claims(m0, s0, claims, stats, A, y,
                                         validate=(kind in ('proposed', 'lcb', 'point_route_predictive_cert')),
                                         ov=_ov(cfg, y), w=_ow(cfg, y))
            elif kind == 'self_evaluated':
                m0, s0, _, _ = self_evaluate(m0, s0, A, y, _ov(cfg, y), w=_ow(cfg, y))
            elif kind == 'measurement_only':
                m0, s0 = np.zeros(NC), np.full(NC, 0.10)
            mu, Sig = posterior(m0, s0, A, y, _sn2(cfg, y))
            kappa = float(cfg.get('sd_scale', 1.0))
            if cfg.get('log_innov') and kind == 'proposed':
                # one-step-ahead standardized innovations of the observations that
                # arrived since the previous refresh, under the previous belief
                from scipy.special import polygamma
                st_ = cfg.setdefault('_inn', dict(n=0, prev=None, z=[]))
                nA = A.shape[0]
                if st_['prev'] is not None and nA > st_['n']:
                    mu_p, Sig_p = st_['prev']
                    An = A[st_['n']:nA]; yn = y[st_['n']:nA]
                    r_ = yn - np.asarray(An @ mu_p).ravel()
                    vp_ = link_var(An, Sig_p) + SIG_SH ** 2 + SIG_MEAS ** 2 \
                        + (10.0 / np.log(10.0)) ** 2 * float(polygamma(1, cfg['K']))
                    st_['z'].extend((r_ / np.sqrt(vp_)).tolist())
                st_['n'] = nA; st_['prev'] = (mu, Sig)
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
            mz = PTX - fspl(dist) - z - NOISE_DBM - _psi_edges(cfg, E)
            sd = kappa * np.sqrt(np.maximum(v, 1e-9))
            cfg['_edge_sd'] = {(min(int(a), int(b)), max(int(a), int(b))): float(sd[k])
                               for k, (a, b) in enumerate(E)}

        pred = (pout_K_pred(mz, sd, K)
                if kind in ('proposed', 'text_raw', 'self_evaluated', 'measurement_only') else pout_K(mz, K))
        if kind == 'lcb' and cfg.get('margin_route'):
            # reliable-shortest-path variant: the margin also enters the link cost
            pred = pout_K(mz - cfg.get('lcb_k', 1.0) * sd, K)
        # `margin` routes on the mean and certifies on a scalar safety factor
        pred_c = (pout_K(mz - cfg.get('lcb_k', 1.0) * sd, K)
                  if kind == 'lcb' else pred)
        if kind == 'point_route_predictive_cert':
            # route on the posterior mean, certify on the predictive integral
            pred_c = pout_K_pred(mz, sd, K)
            pred = pout_K(mz, K)
        W = cfg.pop('_W_override', None)
        if W is None:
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
            _Cbel = _Croute.copy()
            _Ckern = (SIG_SH**2)*np.exp(-_d2/(2.0*110.0**2))
            if cfg.get('assoc_kernel') == 'diag':
                # sign test without kernel knowledge: shadowing as sigma^2 I
                _Croute = _Cbel + (SIG_SH**2) * np.eye(len(_route_edges))
            else:
                _Croute = _Cbel + _Ckern
        else:
            _Croute = np.zeros((0,0)); _Cbel = _Croute; _Ckern = _Croute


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
            union = float(max(0.0, 1.0 - pred_c[idx].sum()))
            if associated:
                value = max(prod, union)
            else:
                value = union
                if cfg.get('cert_hunter') and len(idx) > 1:
                    value = hunter_bound(mz[idx], sd[idx], Cpath, K)
            if cfg.get('cert_exact'):
                Cj = _Cbel[np.ix_(ridx, ridx)] + _Ckern[np.ix_(ridx, ridx)]
                ex_, se_ = exact_pred(mz[idx], Cj, K)
                value = ex_ - 3.0 * se_
            delta = cfg.get('cert_delta')
            if delta:
                # confidence-level certificate: with posterior probability at least
                # 1 - delta every hop's Lambda exceeds mz - zq*sd, so the route's
                # conditional delivery probability exceeds the product below
                from scipy.stats import norm as _norm
                H_ = len(idx)
                zq = (_norm.ppf((1.0 - delta) ** (1.0 / H_)) if associated
                      else _norm.ppf(1.0 - delta / H_))
                value = float(np.prod(1.0 - pout_K(mz[idx] - zq * sd[idx], K)))
            if cfg.get('_log_routes') is not None:
                rec = dict(t=cfg.get('_current_refresh_t'), H=len(idx), assoc=int(associated),
                           prod=prod, union=union, value=value,
                           true=float(np.prod(rel_t[idx])))
                if cfg.get('log_exact'):
                    Cj = _Cbel[np.ix_(ridx, ridx)] + _Ckern[np.ix_(ridx, ridx)]
                    rec['exact'], rec['exact_se'] = exact_pred(mz[idx], Cj, K)
                    rec['m'] = [float(x) for x in mz[idx]]; rec['s'] = [float(x) for x in sd[idx]]
                    rec['C'] = Cj.tolist()
                cfg['_log_routes'].append(rec)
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
            if ph >= cfg.get('Rcert', Rmin):
                return True, None
            banned = set(p1[1:-1]) if len(p1) > 2 else set()
            p2 = routes_from(E, W, n, [i], 0, banned=banned).get(i) if banned else None
            return False, (p2 if p2 and len(p2) > 1 else None)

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


def fuse_claims(m0, sd0, claims, stats, A=None, y=None, validate=True, llm=LLM, ov=None, w=None):
    """Mixture update of the prior, gated by agreement with the innovations."""
    mu, sd = m0.copy(), sd0.copy()
    if A is not None and len(y) > 0:
        iota = y - A @ m0
        v0 = sq_times(A, sd0 ** 2) + (SN2 if ov is None else ov)
        z = iota / np.sqrt(v0)
        wv = np.ones(len(y)) if w is None else np.asarray(w, float)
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
            mass = np.asarray(A[:, msk].sum(1)).ravel() * wv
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
    ETXh = {}            # link -> (forward probe outcomes, reverse probe outcomes)
    ETXr = [None]

    def policy(net, E, Am, dist, A, y, prior_in, stats, cfg, claims):
        n, K, Rmin = cfg['N'], cfg['K'], cfg['Rmin']
        n_ = n - 1
        ctrl = 0

        if kind == 'etx':
            # map-free link-state routing on measured link quality: every node
            # broadcasts one probe per refresh (its hello); each node keeps the
            # delivery ratio of the last ETX_WIN probes from each neighbour in
            # each direction, and ETX = 1 / (d_f d_r) is the additive metric of
            # De Couto et al.; a link without history counts as d = 0.5
            if ETXr[0] is None:
                ETXr[0] = np.random.default_rng(cfg['_seed'] + 70_000)
            st_, _, _ = net.true_snr(E)
            win = cfg.get('etx_win', 10)
            W = np.empty(len(E))
            for k_, (a_, b_) in enumerate(E):
                key = (int(a_), int(b_))
                hf, hr = ETXh.setdefault(key, ([], []))
                for h_ in (hf, hr):
                    g_ = fade_lin(ETXr[0], 1)[0]
                    h_.append(float(st_[k_] + 10 * np.log10(g_ + 1e-12) >= GTH))
                    del h_[:-win]
                df = max(np.mean(hf), 0.05) if hf else 0.5
                dr = max(np.mean(hr), 0.05) if hr else 0.5
                W[k_] = 1.0 / (df * dr)
            pred = np.full(len(E), 1.0)        # issues no reliability guarantee
            ctrl = n_ * CTRL['hello']
        elif kind in ('gpsr', 'aodv', 'olsr', 'sls'):
            mz = PTX - fspl(dist) - NOISE_DBM - _psi_edges(cfg, E)          # no map: distance only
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
            mu, Sig = posterior(m0, s0, A, y, _sn2(cfg, y))
            z = np.asarray(Am @ mu).ravel()
            mz = PTX - fspl(dist) - z - NOISE_DBM - _psi_edges(cfg, E)
            sd = np.zeros(len(E))                       # point estimate: no spread
            pred = pout_K(mz, K)
            ctrl = n_ * CTRL['beacon'] + len(E) * CTRL['cost_entry']

        if kind == 'etx':
            pass
        elif kind == 'gpsr':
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
            W = wt(pred, hop_cost=cfg.get('base_hop', LAMBDA_HOP))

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
            ok = ph is not None and ph >= cfg.get('Rcert', Rmin)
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


def make_layer(bkind):
    """Certification layer: the routes of baseline `bkind`, certified and
    protected by the Bayesian belief and the certified bound of the framework."""
    base = make_baseline(bkind)
    proposed = make_policy('proposed')
    def policy(net, E, Am, dist, A, y, prior_in, stats, cfg, claims):
        _, cb, Wb = base(net, E, Am, dist, A, y, prior_in, stats, cfg, claims)
        cfg['_W_override'] = np.asarray(Wb, float).copy()
        t, c, W = proposed(net, E, Am, dist, A, y, prior_in, stats, cfg, claims)
        c.ctrl = c.ctrl + max(0, getattr(cb, 'ctrl', 0) - (cfg['N'] - 1) * CTRL['beacon'])
        return t, c, W
    return policy
