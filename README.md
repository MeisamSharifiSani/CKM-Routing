# Uncertainty-Aware Reliability Certification for Multi-Hop UAV Routing Over Outdated Channel Knowledge Maps

Simulator, experiments, results, and figures of the paper by Meisam Sharifi Sani, Saeid Iranmanesh, Raad Raad, and Faisel Tubbal (University of Wollongong, Australia).

A ground station keeps a Bayesian belief of the radio attenuation over a city, learned from the traffic of a UAV network and an outdated survey. A mission-critical packet travels on one route only when a lower bound on its predictive delivery probability meets the target; otherwise a copy follows a relay-disjoint route. The code simulates the network slot by slot and compares this rule with map-free routers, point-estimate routers, and other certification rules.

## Quick start

```
git clone https://github.com/MeisamSharifiSani/CKM-Routing.git
cd CKM-Routing
python -m pip install -r requirements.txt

python analysis/main_text.py            # every number of Section V, from results/   (seconds)
python figures/fig7_risk_coverage.py    # one figure, written to figures/output      (seconds)
python experiments/verify.py reference  # reruns one scene and compares it with results/ (about 2 min)
```

Only NumPy, SciPy, pandas, and Matplotlib are needed. Every episode is determined by its scene seed, so a rerun gives the released numbers.

## Contents

| Folder | Content |
|---|---|
| `simulator/` | `netsim.py`, the slotted simulator with the belief, the certificate, and all routers; `mobility.py`, alternative mobility models; `scenario.py`, the reference configuration (Table I) |
| `experiments/` | `arms.py`, every simulated arm; `run.py`, the runner; `records.py`, decision-level records; `verify.py`, the reproduction check |
| `results/` | The rows behind the paper, one per episode |
| `analysis/` | `main_text.py` and `supplementary.py` print the tables and statistics |
| `figures/` | One script per figure; `output/` holds the figures of the paper |
| `ray_tracing/` | Sionna RT scripts, the 30 excess-loss tables, and the convergence runs |
| `text_pathway/` | Language agent, rule-based parser, and their data |
| `theory/` | Monte-Carlo check of the propositions, LCB confidence, computational cost |
| `earlier_simulator/` | Side studies of the Supplementary Material that were run before one model correction; see its README |

[REPRODUCE.md](REPRODUCE.md) maps every table, figure, and appendix to its script and data.

## Names

| In the code | In the paper |
|---|---|
| `proposed` | Proposed framework |
| `measurement_only`, `self_evaluated` | Reduced variants |
| `perfect_knowledge` | Perfect-knowledge reference |
| `lcb` (`lcb_k`) | LCB rule and its factor *k* |
| `point_estimate` | Point-estimate decisions on the proposed belief |
| `pe_gr`, `pe_dar`, `pe_bn` | PE-GR, PE-DAR, PE-BN |
| `gpsr`, `aodv`, `olsr`, `sls`, `etx` | Map-free routers |
| `*_copy` | The router with the relay-disjoint copy |

Main columns of `results/`: `pdr`, packet delivery ratio; `cert_rate`, certification rate (coverage); `false_cert`, false certifications per mission-critical packet; `false_cert_i`, the same scored under co-channel interference (contention only); `energy_J`, radio energy of the episode; `sum_delay`, delay summed over the delivered packets, in slots. The unwarranted share is the ratio of the totals of `false_cert` and `cert_rate`, each weighted by `critical_offered`.

## Data

All network results are simulated. Scenes are random urban districts drawn from the seeds 11000 to 11059; seeds from 12000 are held out and were used only to choose parameters. `text_pathway/data/aviation_notices.csv` holds 49 public notices to airmen of the U.S. Federal Aviation Administration, labeled by hand; `paraphrases.csv` and `reports.csv` are generated from hand-written templates, and `agent_outputs.csv` holds the unedited outputs of Qwen2.5-7B-Instruct.

## Citation and license

See [CITATION.cff](CITATION.cff). The code is released under the [MIT License](LICENSE).
