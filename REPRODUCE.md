# Reproducing the paper

There are three levels. Each uses only the files of this repository.

1. **From the released rows** (seconds): `python analysis/main_text.py`, `python analysis/supplementary.py`, `python earlier_simulator/summarize.py`, and the scripts in `figures/`.
2. **Check of the simulator** (about 25 minutes on two cores): `python experiments/verify.py` reruns the first scene of every arm and compares every metric with `results/`; `python earlier_simulator/verify.py` does the same for the side studies (about 12 minutes).
3. **From scratch** (about 7500 episodes of ten seconds): `python experiments/run.py all --jobs 8` and `python experiments/records.py calibration` (then `change`, `link_history`) write to `experiments/runs/`. To analyze these files, set the environment variable `RESULTS` to that folder.

`python experiments/run.py --list` prints all groups and arms.

## Main text

| Item | Print or draw | Data in `results/` |
|---|---|---|
| Section V-B, extraction quality | `text_pathway/rule_parser.py`, `language_agent.py`, `score_reports.py` | `text_pathway/data/` |
| Table III | `analysis/main_text.py table3` | `reference.csv` |
| Fig. 3 | `figures/fig3_fig4_sweeps.py` | `obsolescence.csv`, `reference.csv` |
| Fig. 4 | `figures/fig3_fig4_sweeps.py` | `arq.csv`, `reference.csv` |
| Section V-D, swarm size | `analysis/main_text.py sweeps` | `swarm_size.csv` |
| Table IV | `analysis/main_text.py table4` | `factorial.csv`, `ablation.csv` |
| Fig. 5, Section V-F | `figures/fig5_change.py`, `analysis/main_text.py change` | `change.csv`, `change_decisions.csv` |
| Fig. 6, Section V-G | `figures/fig6_calibration.py`, `analysis/main_text.py calibration` | `calibration_decisions.csv`, `calibration_routes.csv` |
| Fig. 7, Section V-H | `figures/fig7_risk_coverage.py`, `analysis/main_text.py risk_coverage` | `risk_coverage.csv`, `ray_traced.csv`, `ray_traced_risk_coverage.csv` |
| Table V | `analysis/main_text.py table5` | `ray_traced.csv` |
| Table VI | `analysis/main_text.py table6` | `robustness.csv`, `mobility.csv`, `pilots.csv` |
| Section V-I, contention | `analysis/main_text.py contention` | `contention.csv` |

Figs. 1 and 2 are drawings. Tables I and II list parameters and definitions.

## Supplementary Material

| Appendix | Script | Data |
|---|---|---|
| A.4 | `theory/lcb_confidence.py` | |
| A.6 | `theory/monte_carlo_bounds.py` | |
| B.1 | `theory/update_cost.py`, `theory/sparse_timing.py` | measured on the machine at hand |
| B.3 | `earlier_simulator/summarize.py`, `earlier_simulator/route_calculus/exact_check.py` | `earlier_simulator/route_calculus` |
| B.4 | `analysis/supplementary.py b4` | `hop_penalty.csv`, `hop_penalty_heldout.csv` |
| B.5 | `earlier_simulator/field_support/run.py` | rerun, a few minutes |
| B.6 | `earlier_simulator/summarize.py` | `earlier_simulator/optimality_gap` |
| B.7 | `analysis/supplementary.py b7` | `calibration_routes.csv`, `reference.csv` |
| C.1 | `figures/figS1_maps.py` | one scene, computed |
| C.2 | `analysis/supplementary.py c2` | `sensitivity.csv` |
| C.3 | as Section V-B | `text_pathway/data/` |
| C.4 | `analysis/supplementary.py c4` | `reliability_target.csv` |
| C.5 | `analysis/supplementary.py c5` | `certification_layer.csv` |
| D.1, D.2, D.4 to D.7, D.12 | `earlier_simulator/summarize.py` | `earlier_simulator/` |
| D.3, D.8 | `analysis/supplementary.py d3` | `robustness.csv` |
| D.9 | `ray_tracing/summarize_convergence.py` | `ray_tracing/results` |
| D.10 | `analysis/supplementary.py d10` | `robustness.csv` |
| D.11 | `analysis/supplementary.py d11` | `forgetting.csv`, `forgetting_heldout.csv` |
| D.13 | `analysis/main_text.py contention` | `contention.csv` |
| D.14 | `analysis/supplementary.py d14` | `mobility.csv`, `pilots.csv`, `link_history.csv` |

## Optional tools

- **Ray-traced tables.** The 30 tables are included. `ray_tracing/make_tables.sh` traces them again with Sionna RT 2.2.1 and Mitsuba 3.9.1 (`pip install sionna-rt`), which takes hours.
- **Language agent.** `text_pathway/language_agent.py` and `read_reports.py` need a local [Ollama](https://ollama.com) server with `ollama pull qwen2.5:7b-instruct`. The outputs for the 720 reports are included.
- **EPS files** need `pdftops` from Poppler; without it the figures are written as SVG and PDF.
