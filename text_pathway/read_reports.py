"""Read the 720 reports of the change scenario with the language agent (about 6 s per
report on a personal computer) and store its raw outputs. Resumable; needs Ollama,
see language_agent.py.

Usage: python3 read_reports.py [out.csv]     default data/agent_outputs.csv
"""
import csv, json, os, sys, time
from language_agent import ask, MODEL

_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
IN, OUT = os.path.join(_DATA, 'reports.csv'), (sys.argv[1] if len(sys.argv) > 1 else os.path.join(_DATA, 'agent_outputs.csv'))
done = set()
if os.path.exists(OUT):
    with open(OUT, encoding='utf-8', newline='') as f:
        done = {r['id'] for r in csv.DictReader(f)}
rows = [r for r in csv.DictReader(open(IN, encoding='utf-8', newline='')) if r['id'] not in done]
print(f'model {MODEL}: {len(done)} reports already done, {len(rows)} to go', flush=True)
new = not os.path.exists(OUT)
t0 = time.time()
with open(OUT, 'a', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['id', 'event', 'height_ft', 'place', 'raw'])
    if new:
        w.writeheader()
    for k, r in enumerate(rows, 1):
        g = ask(r['text'])
        w.writerow(dict(id=r['id'], event=(g or {}).get('event', 'PARSE_FAIL'),
                        height_ft=(g or {}).get('height_ft', ''), place=(g or {}).get('place', ''),
                        raw=json.dumps(g)))
        f.flush()
        el = time.time() - t0
        print(f'{k}/{len(rows)}  {el/k:.1f} s per report, about {el/k*(len(rows)-k)/60:.0f} min left', flush=True)
print('FINISHED', flush=True)
