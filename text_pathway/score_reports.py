"""Precision and recall of both extractors on the 720 reports of the change scenario,
from data/reports.csv and the stored outputs of the language agent (Section V-B and SM
Appendix C.3). A report counts as a change when a new structure reaches the corridor.

Usage: python3 score_reports.py
"""
import csv
import os

import rule_parser
from landmarks import CORR_FT
from rule_parser import wilson

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def read(name):
    with open(os.path.join(DATA, name), encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def height(x):
    try:
        return float(x)
    except ValueError:
        return 0.0


def main():
    reports = read('reports.csv')
    agent = {r['id']: r['event'] == 'new_structure' and height(r['height_ft']) >= CORR_FT
             for r in read('agent_outputs.csv')}
    rule_parser.CORRIDOR_FT = 95 / 0.3048
    parser = {r['id']: rule_parser.classify(r['text'])[0] == 'obstructed' for r in reports}
    truth = {r['id']: r['truth'] == 'obstructed' for r in reports}
    print(f'{len(reports)} reports, {sum(truth.values())} changes')
    for name, pred in (('language agent', agent), ('rule-based parser', parser)):
        tp = sum(pred[i] and truth[i] for i in truth)
        fp = sum(pred[i] and not truth[i] for i in truth)
        n = sum(truth.values())
        (a, b), (c, d) = wilson(tp, tp + fp), wilson(tp, n)
        print(f'{name}: precision {tp / (tp + fp):.3f} [{a:.3f}, {b:.3f}], recall {tp / n:.3f} [{c:.3f}, {d:.3f}], '
              f'{fp} false claims')


if __name__ == '__main__':
    main()
