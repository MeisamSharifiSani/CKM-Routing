"""Reference configuration of the paper (Table I): 50 UAVs, 2000 slots of 15 ms,
K = 4 transmission attempts per burst, map obsolescence 0.5, and R_min = 0.70.

Evaluation scenes are the seeds 11000 to 11029; seeds from 12000 are held out and
used only to choose free parameters.
"""

HORIZON = 2000

BASE = dict(N=50, speed=(12., 25.), T=HORIZON, gen_until=int(0.75 * HORIZON),
            dt=0.015, tau_m=30, K=4, Hmax=10, Q=40, lam=0.010, p_crit=1.0,
            Rmin=0.70, rho=0.5, change='new', dup_budget=1.0,
            claim_rate=3.0, retry_max=2)

EVALUATION = list(range(11000, 11030))
HELD_OUT = list(range(12000, 12030))
