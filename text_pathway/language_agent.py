"""
Language agent that reads obstacle reports, and its score on a labeled corpus.

The model (served locally by Ollama, temperature 0) reports the event, the
height and the quoted location of each report; a deterministic layer then
compares the height against the corridor ceiling. The corpus is a
command-line argument and the prompt does not assume the aviation-notice
format, so the same agent is scored on notices and on their paraphrases.

Requirements: a running Ollama server with the model below pulled
(ollama pull qwen2.5:7b-instruct).

    python3 language_agent.py data/aviation_notices.csv [outputs.csv]
    python3 language_agent.py data/paraphrases.csv

The corpus has the columns 'text' and 'true_change', as for rule_parser.py.
"""
import csv, json, re, sys, math, urllib.request

# The prompt is the one used in the paper and is kept word for word.
MODEL = "qwen2.5:7b-instruct"
URL = "http://localhost:11434/api/generate"
CORRIDOR_FT = 200

SYSTEM = """You read short reports about obstacles near an airfield, written
either as formal aviation notices or as plain messages from staff on the
ground. You report what each one says. You do not decide whether anything is
high enough to matter; another component does that.

Report three things.

1. "event" - what the report is about:
   "new_structure"     a physical structure (crane, tower, stack, chimney,
                       mast, antenna, pole, scaffolding, building, lifting
                       rig) is present or has been put up.
   "structure_removed" such a structure has been removed, dismantled,
                       demolished, taken down, or has collapsed.
   "status_only"       an existing structure is unchanged, but something about
                       its status is reported, for example its warning light is
                       out of service or has failed.
   "not_structural"    the report is not about a physical structure at all,
                       for example taxiway or runway closures, navigation aid
                       outages, lighting work, or general advisories.

2. "height_ft" - the height of the structure above the ground, in feet. The
   report may give it in feet, in metres, or in storeys. Convert to feet: one
   metre is 3.28 feet, and one storey is about ten feet. If the report gives a
   height above sea level in brackets as well, use the one marked AGL. If no
   height is given at all, use 0.

3. "place" - the location exactly as the report words it, for example
   "403855N0734643W" or "about 0.9 km northeast of JFK". Copy it; do not
   convert it.

Output ONE JSON object and nothing else:
{"event": "...", "height_ft": <number>, "place": "<string>"}"""


def ask(text):
    p = {"model": MODEL, "prompt": SYSTEM + "\n\nREPORT:\n" + text + "\n\nJSON:",
         "stream": False, "options": {"temperature": 0}}
    r = urllib.request.Request(URL, data=json.dumps(p).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f:
        raw = json.loads(f.read().decode()).get("response", "")
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        return None


def decide(ev, h):
    try:
        h = float(h)
    except Exception:
        h = 0.0
    if h < CORRIDOR_FT:
        return "none"
    if ev == "new_structure":
        return "obstructed"
    if ev == "structure_removed":
        return "cleared"
    return "none"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    s = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - s) / d, (c + s) / d)


if __name__ == '__main__':
    fn = sys.argv[1] if len(sys.argv) > 1 else 'corpus.csv'
    rows = []
    with open(fn, encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            t = (r.get('text') or '').strip()
            l = (r.get('true_change') or '').strip().lower()
            if not t:
                continue
            rows.append((t, 'obstructed' if l.startswith('obstruct')
                         else 'cleared' if l.startswith('clear') else 'none'))

    print(f"{len(rows)} reports from {fn}. Running the agent...\n")
    tp = fp = fn_ = fails = 0
    errs, outputs = [], []
    for i, (txt, truth) in enumerate(rows, 1):
        g = ask(txt)
        if g is None:
            fails += 1
            print(f"{i:2d}. PARSE FAIL")
            continue
        ev = str(g.get("event", "?")).strip().lower()
        outputs.append(dict(text=txt, truth=truth, event=ev, height_ft=g.get("height_ft"), place=g.get("place")))
        pred = decide(ev, g.get("height_ft", 0))
        if truth != 'none' and pred == truth:
            tp += 1
        elif truth != 'none':
            fn_ += 1; errs.append((i, truth, pred, ev, txt[:55]))
        elif pred != 'none':
            fp += 1; errs.append((i, truth, pred, ev, txt[:55]))
        print(f"{i:2d}. {'OK   ' if pred == truth else 'WRONG'} "
              f"truth={truth:10s} pred={pred:10s} event={ev:17s} h={g.get('height_ft')}")

    nreal = sum(1 for _, t in rows if t != 'none')
    nneg = len(rows) - nreal
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / nreal if nreal else 0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0
    pl, ph = wilson(tp, tp + fp)
    rl, rh = wilson(tp, nreal)
    print(f"\n===== LANGUAGE AGENT on {fn} =====")
    print(f"reports                   : {len(rows)}  ({nreal} changes, {nneg} negatives)")
    print(f"precision                 : {prec:.3f}  95% CI [{pl:.3f}, {ph:.3f}]")
    print(f"recall                    : {rec:.3f}  95% CI [{rl:.3f}, {rh:.3f}]")
    print(f"F1                        : {f1:.3f}")
    print(f"false claims on negatives : {fp}/{nneg}")
    print(f"parse failures            : {fails}/{len(rows)}")
    if errs:
        print("\nerrors to inspect:")
        for i, t, p, e, s in errs:
            print(f"   row {i:2d} {t}->{p} (event={e})  {s}")

    if len(sys.argv) > 2:       # keep the raw outputs
        with open(sys.argv[2], 'w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, ['text', 'truth', 'event', 'height_ft', 'place'])
            w.writeheader()
            w.writerows(outputs)
