#!/usr/bin/env bash
# Reproduce every result, figure and table in the manuscript.
# Tested with Python 3.13, numpy, pandas, scikit-learn 1.9.1, scipy, matplotlib, cryptography 50.
# Approximate wall time on a 2-vCPU machine: ~75 minutes in total.
set -euo pipefail
export PYTHONHASHSEED=0
python -m experiments.run_ml --seeds 0 1 2 3 4 --loto-seeds 0 1 2   # main results, ablations, LOTO, conformal (~25 min)
python -m experiments.run_novelty --seeds 0 1 2                      # novelty reserve sweep (~15 min)
python -m experiments.run_explain                                    # group-Shapley explanations, seed 0 (~2 min)
python -m experiments.run_revision --seeds 0 1 2 3 4                 # alternative ensembles, conformal sensitivity (~5 min)
python -m experiments.run_sensitivity --seeds 0 1 2                  # simulator-assumption sensitivity (~15 min)
python -m experiments.run_ledger                                     # tamper, admission, throughput, Merkle, collusion (~4 min)
python -m experiments.run_ledger_revision                            # false alarms, chain length, correlated collusion, replication
python -m experiments.make_figures
python -m experiments.make_figures_v2
python -m experiments.make_figures_revision
PYTHONPATH=. python tests/test_core.py
cd paper && pdflatex main.tex && python build_bib.py && pdflatex main.tex && pdflatex main.tex && python make_docx.py
