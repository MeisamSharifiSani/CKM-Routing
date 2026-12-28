"""Reference configuration of the studies in this folder (Table I of the paper)."""

BASE = dict(N=50, speed=(12., 25.), T=2000, gen_until=1500, dt=0.015, tau_m=30, K=4,
            Hmax=10, Q=40, lam=0.010, p_crit=1.0, Rmin=0.70, rho=0.5, change='new',
            dup_budget=1.0, claim_rate=3.0, retry_max=2, ctrl_costs=True)
