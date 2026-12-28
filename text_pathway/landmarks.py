"""Landmark table of the change scenario and the resolver that turns a quoted
place ("about 400 m west-southwest of the east yard") into a claim center and
radius, shared by the language agent and the rule-based parser."""
import re
import numpy as np

LM = {'the depot': (200, 200), 'the pumping station': (1400, 200), 'the hangar': (200, 1400),
      'the water tower': (1400, 1400), 'central square': (800, 800), 'the north gate': (800, 1550),
      'the south gate': (800, 50), 'the east yard': (1550, 800), 'the west yard': (50, 800)}
DIRS = ['north', 'north-northeast', 'northeast', 'east-northeast', 'east', 'east-southeast', 'southeast',
        'south-southeast', 'south', 'south-southwest', 'southwest', 'west-southwest', 'west',
        'west-northwest', 'northwest', 'north-northwest']
CORR_FT = 95.0 * 3.28
def resolve(p):
    p = p.lower().strip().rstrip('.')
    lm = next((k for k in LM if k in p or k.replace('the ', '') in p), None)
    if lm is None: return None
    lx, ly = LM[lm]
    if 'next to' in p: return lx, ly, 50.0
    m = re.search(r'([\d.]+)\s*(km|m)\b', p); d = re.search(r'(' + '|'.join(sorted(DIRS, key=len, reverse=True)) + r')', p)
    if not m or not d: return None
    dist = float(m.group(1)) * (1000 if m.group(2) == 'km' else 1)
    ang = np.radians(DIRS.index(d.group(1)) * 22.5)
    return lx + dist * np.sin(ang), ly + dist * np.cos(ang), 50.0 + 25.0 + 0.2 * dist
