"""Generate the templated free-text reports of the change scenario: one report for
each structure that appears, and distractors about low structures, failed
warning lights, and non-structural events.

Usage: python3 make_reports.py data/reports.csv
"""
import sys, csv, numpy as np
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'simulator'))
import netsim as N
OUT = sys.argv[1]; EV_RHO = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
LM = {'the depot': (200, 200), 'the pumping station': (1400, 200), 'the hangar': (200, 1400),
      'the water tower': (1400, 1400), 'Central Square': (800, 800), 'the north gate': (800, 1550),
      'the south gate': (800, 50), 'the east yard': (1550, 800), 'the west yard': (50, 800)}
DIRS = ['north', 'north-northeast', 'northeast', 'east-northeast', 'east', 'east-southeast', 'southeast',
        'south-southeast', 'south', 'south-southwest', 'southwest', 'west-southwest', 'west',
        'west-northwest', 'northwest', 'north-northwest']
def place(x, y, rng):
    name, (lx, ly) = min(LM.items(), key=lambda kv: (kv[1][0] - x) ** 2 + (kv[1][1] - y) ** 2)
    dx, dy = x - lx, y - ly; d = np.hypot(dx, dy)
    if d < 40: return f'right next to {name}'
    ang = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
    dr = DIRS[int(((ang + 11.25) % 360) // 22.5)]
    if d >= 1000 and rng.random() < 0.5: dist = f'{d/1000:.1f} km'
    else: dist = f'{int(round(d / 50.0) * 50)} m'
    return f'about {dist} {dr} of {name}'
def height(hm, rng):
    u = rng.random()
    if u < 0.4: return f'{int(round(hm))} metres'
    if u < 0.8: return f'{int(round(hm * 3.28 / 10) * 10)} ft'
    return f'{int(round(hm / 3.0))} storeys'
KIND = ['crane', 'tower crane', 'lattice mast', 'telecom tower', 'chimney stack', 'scaffold tower', 'building frame']
POS = ['A {k} has gone up {p}, standing {h}.', 'There is now a {k} {p}, roughly {h} above the ground.',
       'Crews erected a {k} {p} this morning; it is {h} tall.', 'New {k} reported {p}, height {h}.',
       'Heads up: {k} {p}, about {h} high.']
LOW = ['A small {k} was put up {p}, only {h} tall.', 'New {k} {p}, height {h}.']
STAT = ['The warning light on the {k} {p} has failed.', 'Obstruction light out of service on the {k} {p}.']
NONS = ['Road closure {p} until further notice.', 'GNSS interference reported {p}.',
        'Temporary event: crowd expected {p}; no structures involved.', 'Power outage affecting the area {p}.']
def main():
    rows = []
    for s in range(30):
        seed = 11000 + s
        rng_world = np.random.default_rng(seed)
        pre = N.gen_buildings(rng_world)
        post = N.obsolesce(pre, 0.2, np.random.default_rng(seed + 777), 'new')
        post_ev = N.obsolesce(post, EV_RHO, np.random.default_rng(seed + 888), 'new')
        key = lambda b: (round(b['cx'], 3), round(b['cy'], 3), round(b['h'], 3))
        kp = {key(b) for b in post}
        new = [b for b in post_ev if key(b) not in kp and b['h'] > N.Z_CORR]
        rng = np.random.default_rng(seed + 90_000)
        for b in new:
            rows.append(dict(seed=seed, truth='obstructed', x=b['cx'], y=b['cy'], h_m=b['h'],
                             text=rng.choice(POS).format(k=rng.choice(KIND), p=place(b['cx'], b['cy'], rng), h=height(b['h'], rng))))
        tall = [b for b in post if b['h'] > N.Z_CORR]
        for j in range(len(new)):
            x, y = rng.uniform(0, N.AREA, 2); typ = j % 3
            if typ == 0:
                hm = rng.uniform(25, 80)
                t = rng.choice(LOW).format(k=rng.choice(KIND), p=place(x, y, rng), h=height(hm, rng))
            elif typ == 1 and tall:
                b = tall[rng.integers(len(tall))]; x, y = b['cx'], b['cy']
                t = rng.choice(STAT).format(k=rng.choice(KIND), p=place(x, y, rng))
            else:
                t = rng.choice(NONS).format(p=place(x, y, rng))
            rows.append(dict(seed=seed, truth='none', x=x, y=y, h_m=0, text=t))
    for i, r in enumerate(rows): r['id'] = i
    with open(OUT, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=['id', 'seed', 'truth', 'x', 'y', 'h_m', 'text']); w.writeheader(); w.writerows(rows)
    print(len(rows), 'reports;', sum(r['truth'] == 'obstructed' for r in rows), 'changes')


if __name__ == '__main__':
    main()
