# LandTrust

**Calibrated tree intelligence and multi-authority ledgers for tamper-evident land registration**

Code, simulated data and manuscript for the article by Akshya S and Kalpana G
(SRM Institute of Science and Technology). It extends two earlier studies:

1. *Tamper-Proof Land Registry and Ownership Authentication Framework powered by
   Blockchain and Tree Mind Intel Classifier* (TMIC v1 + Ethereum smart contract)
2. *Intelligent Blockchain Governance Framework: Enhancing Anomaly Detection in Land
   Registration Records through Tree Mind Intel Classifiers and Distributed Ledgers*
   (autoencoder anomaly detection + multi-department approval protocol)

> **Scope.** All machine-learning results are obtained on a *simulated* registry.
> All ledger results come from a *single-machine prototype*, including a multi-process
> replicated configuration with crash-fault-tolerant quorum acknowledgement. It is not a
> Byzantine-fault-tolerant consensus deployment.

## Repository layout

| Path | Contents |
|---|---|
| `landtrust/simulator.py` | Agent-based registry simulator (2015–2024, 7 fraud typologies, adaptive fraudsters, mutation lag, undiscovered frauds, emergent typology from 2023) |
| `landtrust/models.py` | **TMIC-X** (S1 boosted trees, S2 random forest, U1 isolation forest, U2 autoencoder, logistic meta-learner) and baselines incl. TMIC v1 |
| `landtrust/conformal.py` | Class-conditional conformal triage (auto-clear / review / block) |
| `landtrust/explain.py` | Exact group-Shapley explanations over 8 feature groups |
| `landtrust/ledger.py` | **LandLedger**: Ed25519 k-of-n endorsements, atomic ownership, replay guard, AI gate, Merkle blocks, audit |
| `contracts/LandLedger.sol` | Solidity reference contract (not compiled, not audited, not benchmarked) |
| `experiments/` | One script per experiment (see below) |
| `results/` | All result tables (CSV/JSON) and the full simulated registry for seed 0 |
| `figures/` | All figures (PDF + PNG) |
| `paper/` | LaTeX source, reference database, bibliography builder, Word converter |
| `tests/test_core.py` | Unit tests (Merkle proofs, admission rules, conformal coverage, Shapley additivity) |

## Environment

Python 3.13 with the exact package versions in `requirements.txt`:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements.txt
```

LaTeX (pdflatex with natbib, booktabs, tabularx, lineno, xurl) and pandoc ≥ 3.1 are
needed only to rebuild the manuscript.

## Reproducing every result

```bash
./reproduce.sh        # ~75 min on 2 vCPUs
```

or step by step:

| Step | Command | Seeds | Output | Manuscript |
|---|---|---|---|---|
| Main results, ablations, random vs temporal split, LOTO, conformal | `python -m experiments.run_ml --seeds 0 1 2 3 4 --loto-seeds 0 1 2` | 0–4 (LOTO 0–2) | `results/metrics.csv`, `typology_recall.csv`, `random_vs_temporal.csv`, `loto.csv`, `conformal.csv`, `drift.csv` | Tables 3, Figs 6–9 |
| Novelty reserve | `python -m experiments.run_novelty --seeds 0 1 2` | 0–2 | `results/novelty_reserve.csv` | Fig 8, Table S2 |
| Explanations | `python -m experiments.run_explain` | 0 | `results/shapley_groups.csv` | Fig 10, Table on explanations |
| Alternative ensembles, conformal under delay/missing labels | `python -m experiments.run_revision --seeds 0 1 2 3 4` | 0–4 | `results/alt_ensembles.csv`, `conformal_sensitivity.csv` | Revision analyses |
| Simulator sensitivity | `python -m experiments.run_sensitivity --seeds 0 1 2` | 0–2 | `results/sensitivity.csv` | Sensitivity table |
| Ledger: tamper, admission, throughput, Merkle, collusion | `python -m experiments.run_ledger` | fixed | `results/ledger_*.csv` | Figs 11–12, Table 4 |
| Ledger: false alarms, chain length, correlated collusion, replication | `python -m experiments.run_ledger_revision` | fixed | `results/ledger_false_positives.json`, `ledger_chain_length.csv`, `ledger_collusion_correlated.csv`, `ledger_replicated.csv` | Ledger robustness figure |
| Figures | `python -m experiments.make_figures && python -m experiments.make_figures_v2 && python -m experiments.make_figures_revision` | – | `figures/` | all figures |
| Tests | `PYTHONPATH=. python tests/test_core.py` | – | – | – |

### Experimental configuration (fixed in code, not tuned)

* **Temporal split:** train 2015–2020, validation 2021 (meta-learner, alert thresholds),
  conformal calibration 2022, test 2023–2024.
* **Simulator defaults:** 18,000 parcels, 30,000 persons, 700 legitimate deeds/month,
  3% fraud, mutation lag mean 45 days, sophistication slope 0.40, 3% undiscovered frauds,
  emergent typology from 2023 (`LandRegistrySimulator` arguments).
* **TMIC-X:** S1 `HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05,
  max_leaf_nodes=31, l2_regularization=1.0, class_weight="balanced")`; S2
  `RandomForestClassifier(300 trees, min_samples_leaf=2, balanced_subsample)`; U1
  `IsolationForest(300 trees, max_samples=2048)`; U2 MLP autoencoder 28-24-8-24-28;
  meta-learner `LogisticRegression(C=1)` on standardised channel scores.
* **Conformal:** β = 0.005, α ∈ {0.01, 0.02, 0.05, 0.10, 0.20}; rolling window 12 months,
  label delay 90 days (sensitivity: delay 30–365, window 6–24 months, missing labels).
* **Ledger:** n = 4 authorities, k ∈ {1, 3, 4}; tamper tests on a 20-block, 640-record chain,
  100 trials per attack.
* **Randomness:** every experiment is seeded (`seed` regenerates the world and
  re-initialises every model); timings depend on hardware.

## Limitations

* Simulated data only; validation on administrative registry data is the next step.
* Ledger detection guarantees hold only if an attacker does not control the proposer key
  *and* every replica; collusion resistance weakens when authority compromise is correlated.
* Timings are single-host measurements and indicative only.

## Citation

See `CITATION.cff`. Licence: MIT.
