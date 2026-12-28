"""Turn the language agent's outputs into claims: the event and height go
through the deterministic corridor test, and the quoted place is resolved
against the landmark table.

Usage: python3 agent_claims.py data/agent_claims.json
"""
import csv, json, os, sys
import numpy as np
from landmarks import resolve, CORR_FT
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
R = {r['id']: r for r in csv.DictReader(open(os.path.join(_DATA, 'reports.csv')))}
out, stats = {}, dict(claims=0, unresolved=0, loc_err=[])
for l in csv.DictReader(open(os.path.join(_DATA, 'agent_outputs.csv'))):
    r = R[l['id']]
    try: h = float(l['height_ft'])
    except: h = 0.0
    if not (l['event'] == 'new_structure' and h >= CORR_FT): continue
    g = resolve(l['place'])
    if g is None: stats['unresolved'] += 1; continue
    x, y, rad = g
    c = dict(x=float(np.clip(x, 0, 1600)), y=float(np.clip(y, 0, 1600)), typ='obstructed', r=float(rad))
    out.setdefault(r['seed'], []).append(c); stats['claims'] += 1
    if r['truth'] == 'obstructed': stats['loc_err'].append(float(np.hypot(x - float(r['x']), y - float(r['y']))))
for sd, cl in out.items():
    np.random.default_rng(int(sd) + 41_000).shuffle(cl)
e = np.array(stats['loc_err'])
print(stats['claims'], 'claims,', stats['unresolved'], 'unresolved; location error median', np.median(e).round(1), 'm, p90', np.percentile(e, 90).round(1), 'm')
json.dump(out, open(sys.argv[1], 'w'))
