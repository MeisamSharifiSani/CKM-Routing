"""Check that each study in this folder reproduces its released results: rerun the
first scene and compare every metric with results/. The arm nnmap of nonnegative_field is
left out because it depends on the SciPy version (see README.md).

Usage: python3 verify.py [study ...]
"""
import csv
import math
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# study: (folder, arguments of run.py with {out} as output, released file, key columns)
RUNS = {
    'route_calculus': ('route_calculus', '{out} 1', 'evaluation.csv', ('tag', 'seed')),
    'optimality_gap': ('optimality_gap', 'n20 1 {out}', 'evaluation.csv', ('mode', 'seed', 'k', 'src')),
    'kernel_estimation': ('joint_residual_model/kernel_estimation', 'spec_evaluation.json {out}', 'evaluation.csv', ('tag', 'seed')),
    'extraction_accuracy': ('extraction_accuracy', 'all 1 {out}', 'evaluation.csv', ('arm', 'seed')),
    'queue_aware_routing': ('queue_aware_routing', 'base,joint,q0.5 ref,n70,load,obs 1 {out}', 'evaluation.csv', ('arm', 'scen', 'seed')),
    'audit_refresh': ('audit_refresh', 'fix15,fix30,vr0.5 ref,change 1 {out}', 'evaluation.csv', ('arm', 'scen', 'seed')),
    'recertification': ('recertification', 'base,local ref,fast,slow30,change 1 {out}', 'evaluation.csv', ('arm', 'scen', 'seed')),
    'joint_residual_model': ('joint_residual_model', 'proposed_corr_full,pe_dar_corr 1 {out}', 'episodes_gaussian.csv', ('arm', 'seed')),
    'nonnegative_field': ('nonnegative_field', 'base,clip 1 {out}', 'episodes.csv', ('arm', 'seed')),
}
SKIP = {'secs', 't_bb', 't_all', 'probes', 'n_obs', 'kappa2_final', 'kappa2_mean'}


def main():
    ok = True
    for name in sys.argv[1:] or RUNS:
        folder, args, released, key = RUNS[name]
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'out.csv')
            env = dict(os.environ, SCENES='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
            subprocess.run([sys.executable, 'run.py'] + args.format(out=out).split(), check=True, env=env,
                           cwd=os.path.join(HERE, folder), stdout=subprocess.DEVNULL)
            path = out if os.path.exists(out) else out + '_ep.csv'     # two studies write two files
            with open(path, newline='') as f:
                new = list(csv.DictReader(f))
        ref = {tuple(r[k] for k in key): r for r in csv.DictReader(open(os.path.join(HERE, folder, 'results', released)))}
        bad = 0
        for r in new:
            q = ref[tuple(r[k] for k in key)]
            bad += any(k not in SKIP and k not in key and q.get(k) not in (None, '') and k in r and r[k] != q[k]
                       and not (k != 'arm' and math.isclose(float(r[k]), float(q[k]), rel_tol=1e-9, abs_tol=1e-12))
                       for k in q)
        print(f'{name}: {len(new) - bad} of {len(new)} rows reproduced', flush=True)
        ok &= not bad
    raise SystemExit(not ok)


if __name__ == '__main__':
    main()
