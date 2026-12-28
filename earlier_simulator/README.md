# Side studies on the earlier simulator

The studies in this folder belong to the Supplementary Material and were run before one correction of the simulator. The final simulator, in `../simulator`, adds the residual variance of the averaged pilot (a standard deviation of 2.31 dB for four pilots) to the observation noise of the belief. The studies here do not include it. The Supplementary Material says so where it reports them, and each study is compared only with its own reference on the same simulator (PDR 0.913, coverage 0.74, unwarranted share 1.75%, against 0.911, 0.75, and 1.7% in Table III).

Nothing in the main text is computed from this folder.

| Folder | Appendix | Question |
|---|---|---|
| `route_calculus/` | B.3, D.8 (last paragraph), D.12 | exact criterion, Hunter's bound, sign test without the kernel, pilots that stop at the first success, scaled predictive spreads |
| `field_support/` | B.5 | negative predicted loss under the Gaussian belief |
| `optimality_gap/` | B.6 | shortest path against the best route |
| `joint_residual_model/` | D.1 | correlated residual shadowing |
| `extraction_accuracy/` | D.2 | claims at the measured extraction accuracy |
| `queue_aware_routing/` | D.4 | queue-aware cost and joint choice of the second route |
| `audit_refresh/` | D.5 | audit-triggered refresh |
| `recertification/` | D.6 | re-certification at a break |
| `nonnegative_field/` | D.7 | non-negative attenuation field |

Each folder has its own `netsim.py`, the earlier simulator with the change under study, its runner `run.py`, and its rows in `results/`. `python summarize.py` prints the statistics; `python verify.py` reruns one scene of each study and compares it with the released rows. The calibration error of the independent model in D.1 (0.102) needs its decision records, which `python run.py proposed_ind 30 results/reference` in `joint_residual_model/` writes.

**One arm is not reproduced digit for digit.** The arm `nnmap` of `nonnegative_field/` uses the iterative solver `scipy.optimize.nnls`, whose result depends slightly on the SciPy version. A rerun of its 30 scenes with SciPy 1.18.1 matched the released delivery in 24 scenes and gave the same conclusions: against the reference, the certified share changes by -5.7 points in both runs, and delivery by -0.1 (p = 0.69) instead of 0.0 (p = 0.90).
