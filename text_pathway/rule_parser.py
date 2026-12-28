"""Rule-based parser for obstruction notices and free-text reports, scored on the
same corpus as the language agent. The corridor decision is deterministic and
shared with the agent.

Usage: python3 rule_parser.py data/aviation_notices.csv
       python3 rule_parser.py data/paraphrases.csv

The corpus is a CSV file with a column 'text' (one notice or report per row)
and a column 'true_change' (the labeled corridor decision).
"""
import csv, re, math, sys

CORRIDOR_FT = 200

# A structure is named by one of these words. The list is what an engineer
# would compile after reading the corpus.
STRUCT = re.compile(r'\b(CRANE|TOWER|STACK|CHIMNEY|MAST|ANTENNA|POLE|'
                    r'SCAFFOLD\w*|BLDG|BUILDING|OBST|LIFTING RIG|RIG)\b', re.I)
REMOVED = re.compile(r'\b(REMOVED|DISMANTLED|DEMOLISHED|COLLAPSED|'
                     r'TAKEN DOWN|CAME DOWN|IS GONE|CLEARED)\b', re.I)
# "out of service" refers to a light on an existing structure, not a new one
STATUS = re.compile(r'\bU/S\b|\bOUT OF SERVICE\b|\bLGT\s+U/S\b|'
                    r'LIGHT (?:IS |HAS )?(?:NOT WORKING|FAILED|OUT)|'
                    r'LIGHTING OUT|UNSERVICEABLE', re.I)
NONSTRUCT = re.compile(r'\b(RWY|TWY|TAXIWAY|RUNWAY|ILS|NAV|VOR|DME|APRON|'
                       r'AIRSPACE|PROCEDURE|TFR)\b', re.I)
# Height patterns. The first is the NOTAM form; the others are added so that
# the baseline is not defeated by formatting alone when it is applied to the
# free-text corpus, where an operator writes the height in ordinary words.
AGL = re.compile(r'\((\d+(?:\.\d+)?)\s*FT\s*AGL\)', re.I)
H_FT = re.compile(r'(\d+(?:\.\d+)?)\s*(?:FT|FEET)\b', re.I)
H_M = re.compile(r'(\d+(?:\.\d+)?)\s*(?:M|METRES|METERS)\b', re.I)
H_ST = re.compile(r'(\d+(?:\.\d+)?)\s*(?:STOREY|STOREYS|STORY|STORIES|FLOORS?)\b', re.I)


def height_ft(text):
    """Best height in feet the parser can recover, in order of reliability."""
    m = AGL.search(text)
    if m:
        return float(m.group(1))
    m = H_FT.search(text)
    if m:
        return float(m.group(1))
    m = H_M.search(text)
    if m:
        return float(m.group(1)) / 0.3048
    m = H_ST.search(text)
    if m:                                     # a storey is about 3 m
        return float(m.group(1)) * 3.0 / 0.3048
    return 0.0
COORD = re.compile(r'\d{6}(?:\.\d+)?[NS]\d{7}(?:\.\d+)?[EW]')


def classify(text):
    """Return one of obstructed, cleared, none."""
    h = height_ft(text)

    # a light status change on an existing structure is not a change of blockage
    if STATUS.search(text):
        return 'none', h
    if not STRUCT.search(text):
        return 'none', h
    # a notice about a runway or navigation aid is not about a structure,
    # even when the word OBST appears elsewhere in it
    if NONSTRUCT.search(text) and not re.search(r'\bOBST\b', text, re.I):
        return 'none', h
    if h < CORRIDOR_FT:
        return 'none', h
    if REMOVED.search(text):
        return 'cleared', h
    return 'obstructed', h


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


if __name__ == '__main__':
    path = sys.argv[1]
    rows = []
    with open(path, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            t = (r.get('text') or '').strip()
            l = (r.get('true_change') or '').strip().lower()
            if not t:
                continue
            lab = ('obstructed' if l.startswith('obstruct')
                   else 'cleared' if l.startswith('clear') else 'none')
            rows.append((t, lab))

    tp = fp = fn = 0
    agl_ok = agl_tot = 0
    errs = []
    for i, (txt, truth) in enumerate(rows, 1):
        pred, h = classify(txt)
        if truth != 'none' and pred == truth:
            tp += 1
        elif truth != 'none':
            fn += 1; errs.append((i, truth, pred, txt[:55]))
        elif pred != 'none':
            fp += 1; errs.append((i, truth, pred, txt[:55]))
        a = AGL.search(txt)
        if a:                       # NOTAM form: the height can be checked
            agl_tot += 1
            agl_ok += int(abs(h - float(a.group(1))) < 0.5)

    nreal = sum(1 for _, t in rows if t != 'none')
    nneg = len(rows) - nreal
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / nreal if nreal else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    pl, ph = wilson(tp, tp + fp)
    rl, rh = wilson(tp, nreal)
    print(f'===== RULE-BASED PARSER on {path} =====')
    print(f'reports                   : {len(rows)}  ({nreal} changes, {nneg} negatives)')
    print(f'precision                 : {prec:.3f}  95% CI [{pl:.3f}, {ph:.3f}]')
    print(f'recall                    : {rec:.3f}  95% CI [{rl:.3f}, {rh:.3f}]')
    print(f'F1                        : {f1:.3f}')
    print(f'false claims on negatives : {fp}/{nneg}')
    if agl_tot:
        print(f'AGL height read exactly   : {agl_ok}/{agl_tot}')
    else:
        print('AGL height                : not in bracketed form in this corpus')
    if errs:
        print('\nerrors to inspect:')
        for i, t, p, s in errs:
            print(f'   row {i:2d} {t}->{p}   {s}')
