"""Turn the parser's outputs on the change-scenario reports into claims, located
by the same landmark resolver as the agent's.

Usage: python3 parser_claims.py data/parser_claims.json
"""
import csv, json, os, sys
import numpy as np
import rule_parser as er
from landmarks import resolve
er.CORRIDOR_FT = 95 / 0.3048
_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
out, st = {}, dict(claims=0, unresolved=0, loc=[], fp=0)
for r in csv.DictReader(open(os.path.join(_DATA, 'reports.csv'))):
    p, h = er.classify(r['text'])
    if p != 'obstructed': continue
    g = resolve(r['text'])
    if g is None: st['unresolved'] += 1; continue
    x, y, rad = g
    out.setdefault(r['seed'], []).append(dict(x=float(np.clip(x, 0, 1600)), y=float(np.clip(y, 0, 1600)), typ='obstructed', r=float(rad)))
    st['claims'] += 1
    if r['truth'] == 'obstructed': st['loc'].append(float(np.hypot(x - float(r['x']), y - float(r['y']))))
    else: st['fp'] += 1
for sd, cl in out.items(): np.random.default_rng(int(sd) + 41_000).shuffle(cl)
e = np.array(st['loc'])
print(st['claims'], 'claims', st['fp'], 'false', st['unresolved'], 'unresolved; loc median', np.median(e).round(1), 'p90', np.percentile(e, 90).round(1))
json.dump(out, open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(_DATA, 'parser_claims.json'), 'w'))
