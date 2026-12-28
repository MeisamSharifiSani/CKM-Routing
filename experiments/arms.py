"""Every simulated arm of the paper: GROUPS maps a group name to a list of
(tag, scheme, overrides) and the scenes it runs on. run.py executes them.

Schemes
  proposed, measurement_only, self_evaluated, perfect_knowledge, lcb,
  point_estimate                       decisions on the proposed belief
  gpsr, aodv, olsr, sls, etx           map-free routers
  pe_gr, pe_dar, pe_bn                 point-estimate routers
  <router>_copy                        with the relay-disjoint copy
  layer:<router>                       certification layer on another router
Overrides are keys of the simulator configuration (simulator/netsim.py).
"""
import json
import os

from scenario import EVALUATION, HELD_OUT

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
CHANGE = dict(rho=0.2, event_t=700, event_rho=1.0, event_lag=0)
LONG = dict(T=8000, gen_until=6000, event_ts=[1500, 3500, 5500])
CONTENTION = dict(intf='unmodeled', d_cs=900.0, control_airtime=True, ctrl_phy_rate_mbps=6.0,
                  ctrl_payload_bytes=512, ctrl_overhead_bytes=40, ctrl_rx_fanout=4)
RT = dict(ray_traced=True, rt_interp=True)
PAIR = ('proposed', 'pe_dar')
SWEEP = ('gpsr', 'pe_gr', 'pe_dar', 'pe_bn', 'proposed', 'perfect_knowledge')

GROUPS = {}


def group(name, arms, seeds=EVALUATION):
    GROUPS[name] = (arms, seeds)


# Table III
group('reference', [(s, s, {}) for s in
                    ('gpsr', 'aodv', 'olsr', 'sls', 'etx', 'etx_copy', 'pe_gr', 'pe_dar', 'pe_bn')]
      + [('lcb_k0.5', 'lcb', dict(lcb_k=0.5)), ('confidence_d0.1', 'proposed', dict(cert_delta=0.1))]
      + [(s, s, {}) for s in ('measurement_only', 'self_evaluated', 'proposed', 'perfect_knowledge')])

# Table IV(a): route metric x certificate, with and without the second copy
group('factorial', [(f'route_{r}_cert_{c}_{"copy" if copy else "nocopy"}', s,
                     dict(o, dup_budget=1.0 if copy else 0.0))
                    for copy in (True, False)
                    for r, c, s, o in (('predictive', 'predictive', 'proposed', {}),
                                       ('point', 'predictive', 'point_route_predictive_cert', {}),
                                       ('predictive', 'point', 'predictive_route_point_cert', {}),
                                       ('point', 'point', 'point_estimate', {}))])

# Table IV(b)
group('ablation', [
    ('no_reports', 'proposed', dict(claim_rate=0.0)),
    ('uninformative_prior', 'proposed', dict(claim_rate=0.0, uninformative_prior=True)),
    ('no_audit', 'proposed', dict(no_audit=True)),
    ('frozen_record', 'proposed', dict(freeze_belief_after=300)),
    ('point_estimate', 'point_estimate', {}),
    ('point_estimate_probing', 'point_estimate', dict(_probe_mode='active', _probe_per_slot=1.0)),
    ('change_proposed', 'proposed', CHANGE),
    ('change_no_reports', 'proposed', dict(CHANGE, claim_rate=0.0, event_claim_rate=0.0))])

# Figs. 3 and 4 and the swarm-size sweep; the reference values are in `reference`
group('obsolescence', [(f'{s}_rho{r}', s, dict(rho=r)) for r in (0.0, 0.2, 0.4, 0.6) for s in SWEEP])
group('arq', [(f'{s}_K{K}', s, dict(K=K)) for K in (1, 2, 8) for s in SWEEP])
group('swarm_size', [(f'{s}_N{n}', s, dict(N=n)) for n in (20, 30, 70) for s in SWEEP if s != 'gpsr'])

# Fig. 7(a): certification parameter of every rule
group('risk_coverage',
      [(f'proposed_t{t}', 'proposed', dict(Rcert=t)) for t in (0.65, 0.75, 0.8, 0.85, 0.9)]
      + [(f'lcb_k{k}', 'lcb', dict(lcb_k=k)) for k in (0.25, 0.75, 1.0)]
      + [(f'point_estimate_t{t}', 'point_estimate', dict(Rcert=t)) for t in (0.8, 0.9, 0.95, 0.97, 0.99)]
      + [(f'pe_dar_copy_t{t}', 'pe_dar_copy', dict(Rcert=t)) for t in (0.7, 0.8, 0.9, 0.97)]
      + [(f'etx_copy_t{t}', 'etx_copy', dict(Rcert=t)) for t in (0.8, 0.9, 0.97)])

# Table V and Fig. 7(b); snapped_*: link endpoints at the nearest grid point
_RT_MAIN = (('proposed', 'proposed', {}), ('pe_dar', 'pe_dar', {}), ('lcb_k0.5', 'lcb', dict(lcb_k=0.5)),
            ('point_estimate', 'point_estimate', {}), ('etx', 'etx', {}),
            ('confidence_d0.1', 'proposed', dict(cert_delta=0.1)))
group('ray_traced', [(t, s, dict(RT, **o)) for t, s, o in _RT_MAIN]
      + [('snapped_' + t, s, dict(ray_traced=True, **o)) for t, s, o in _RT_MAIN])
group('ray_traced_risk_coverage',
      [(f'proposed_t{t}', 'proposed', dict(RT, Rcert=t)) for t in (0.65, 0.75, 0.8, 0.85, 0.9)]
      + [(f'lcb_k{k}', 'lcb', dict(RT, lcb_k=k)) for k in (0.25, 0.75, 1.0)]
      + [(f'point_estimate_t{t}', 'point_estimate', dict(RT, Rcert=t)) for t in (0.8, 0.9, 0.95, 0.97, 0.99)]
      + [(f'pe_dar_copy_t{t}', 'pe_dar_copy', dict(RT, Rcert=t)) for t in (0.7, 0.8, 0.9, 0.97)]
      + [(f'etx_copy_t{t}', 'etx_copy', dict(RT, Rcert=t)) for t in (0.7, 0.8, 0.9, 0.97)])

# Table VI and SM Appendices D.3, D.8, D.10, D.14
group('robustness',
      [(f'fading{r}_{s}', s, dict(arq_rho_pow=r)) for r in (0.15, 0.9) for s in PAIR]
      + [(f'rician10_{s}', s, dict(Kr_dB=10.0)) for s in PAIR]
      + [(f'interference_{m}{p:+d}dBm_{s}', s, dict(n_interf=3, p_interf=float(p), psi_mode=m))
         for p in (-10, 0, 10) for m in ('known', 'unknown') for s in PAIR]
      + [(f'mixed{p}_{s}', s, dict(p_crit=p)) for p in (0.5, 0.2) for s in PAIR])
group('mobility', [(f'{m}_{s}', s, dict(mobility=m)) for m in ('smooth_gm', 'waypoint', 'straight', 'slow_gm')
                   for s in ('proposed', 'pe_dar', 'etx')])
group('pilots', [(f'floor{f:g}dB', 'proposed', dict(pilot_detection_floor_snr_db=f)) for f in (5.0, 10.0, 15.0)]
      + [('link_effect', 'proposed', dict(link_effect_model=True, link_effect_window=30))])

# Section V-I and SM Appendix D.13; load: arrival rate relative to the reference
group('contention',
      [(f'{t}_load{load}', s, dict(CONTENTION, lam=lam, **o))
       for load, lam in ((0.25, 0.0025), (0.5, 0.005), (1.0, 0.01))
       for t, s, o in (('proposed', 'proposed', {}),
                       ('etx_copy', 'etx_copy', dict(upload_pilot_measurements=False)),
                       ('etx_copy_t0.99', 'etx_copy', dict(upload_pilot_measurements=False, Rcert=0.99)))])

# SM Appendices B.4, C.2, C.4, C.5, D.2, D.11
_PENALTY = [(f'lambda{v}', 'proposed', dict(lam_h=v)) for v in (0.0, 0.025, 0.05, 0.1, 0.2)]
group('hop_penalty', _PENALTY)
group('hop_penalty_heldout', _PENALTY, HELD_OUT)
group('sensitivity',
      [(f'smoothing_{v}', 'proposed', dict(smoothing=v)) for v in (1.5, 24.0)]
      + [(f'cell_threshold_{v}', 'proposed', dict(cell_threshold=v)) for v in (1.5, 3.0)]
      + [(f'claim_coupling_{v}', 'proposed', dict(extractor=dict(gamma=v))) for v in (0.0, 5.0)]
      + [(f'claim_weight_{v}', 'proposed', dict(extractor=dict(w_max=v))) for v in (0.0, 1.0)]
      + [(f'prior_spread_{v}', 'proposed', dict(prior_spread_scale=v)) for v in (0.5, 2.0)]
      + [(f'prior_slope_{v}', 'proposed', dict(prior_slope_scale=v)) for v in (0.5, 1.5)]
      + [(f'refresh_{v}', 'proposed', dict(tau_m=v)) for v in (15, 60)])
group('reliability_target', [(f'{s}_R{r}', s, dict(Rmin=r)) for r in (0.9, 0.95)
                             for s in ('proposed', 'pe_dar_copy')])
group('certification_layer', [(f'layer_{b}', f'layer:{b}', {}) for b in ('pe_dar', 'etx', 'gpsr', 'olsr', 'sls')])
group('location_error', [(f'{t}_sd{sd}', 'proposed', dict(o, extractor=dict(near_sd=sd)))
                         for t, o in (('static', {}), ('change', CHANGE)) for sd in (21.7, 43.4)])
group('forgetting_heldout', [(f'gamma{g}', 'proposed', dict(LONG, **({} if g == 1.0 else dict(forget=g))))
                             for g in (1.0, 0.995, 0.98, 0.95, 0.9, 0.85)], HELD_OUT[:10])
group('forgetting', [('gamma1.0', 'proposed', LONG), ('gamma0.9', 'proposed', dict(LONG, forget=0.9)),
                     ('pe_dar', 'pe_dar', LONG)])

# Section V-F: reports about the structures that appear at slot 700
group('change', [('agent_reports', 'proposed', dict(CHANGE, agent_claims=True)),
                 ('statistical_reports', 'proposed', CHANGE),
                 ('no_reports', 'proposed', dict(CHANGE, claim_rate=0.0, event_claim_rate=0.0)),
                 ('agent_reports_delay400', 'proposed', dict(CHANGE, agent_claims=True, event_lag=400)),
                 ('point_estimate', 'point_estimate', dict(CHANGE, agent_claims=True)),
                 ('pe_dar', 'pe_dar', CHANGE)])


def build(scheme, overrides, seed, N):
    """Configuration and policy of one episode; N is the simulator module."""
    from scenario import BASE
    cfg = dict(BASE, use_text=False)
    cfg.update(overrides)
    if cfg.pop('ray_traced', False):
        import numpy as np
        cfg['_rtX'] = np.load(os.path.join(ROOT, 'ray_tracing', 'tables', f'rt_{seed}.npz'))['X']
    if cfg.pop('agent_claims', False):
        with open(os.path.join(ROOT, 'text_pathway', 'data', 'agent_claims.json')) as f:
            cfg['claims_ev_override'] = json.load(f).get(str(seed), [])
    if scheme.startswith('layer:'):
        cfg['use_text'] = True
        return cfg, N.make_layer(scheme[6:])
    if scheme.endswith('_copy'):
        cfg['baseline_copy'] = True
        scheme = scheme[:-5]
    if scheme in ('gpsr', 'aodv', 'olsr', 'sls', 'etx', 'pe_gr', 'pe_dar', 'pe_bn'):
        return cfg, N.make_baseline(scheme)
    if scheme == 'point_estimate':          # the LCB rule with a zero margin
        cfg['lcb_k'] = 0.0
        scheme = 'lcb'
    cfg['use_text'] = scheme not in ('measurement_only', 'self_evaluated', 'perfect_knowledge')
    return cfg, N.make_policy(scheme)
