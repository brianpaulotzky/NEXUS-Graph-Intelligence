# NEXUS — Graph Intelligence
Financial Crime Graph Intelligence | Phase 1

Dataset: [Elliptic Bitcoin transaction graph](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). Predict dataset-defined illicit labels, not criminal guilt. Unknown labels excluded from supervised evaluation.

## Protocol
Train time steps 1–30; validation 31–34; test 35–49. Use 93 local features, excluding supplied aggregate features whose temporal availability is not established. Graph degree features exclude neighbors from future time steps; same-step edges assume batch availability, not real-time scoring. Original local feature provenance also limits operational claims.

Compare prevalence, logistic regression, random forest, and graph-degree random forest. Select F1 thresholds on validation only. Report test AP, ROC-AUC, precision, recall, F1, Brier score, measured PR/ROC curves and training times. Record dataset hashes. Results verified in the successful run linked below. No synthetic fallback.

## Run
`pip install -r requirements.txt`
`python benchmark.py /path/to/elliptic`

The GitHub Actions benchmark attempts the public Kaggle download; credentials may be required. Outputs artifacts/metrics.json.

## Verified Phase 1 results
203,769 nodes, 234,355 edges, 157,205 unknown labels excluded from supervised evaluation. Train: 26,905 labeled (2,954 positive); validation: 2,989 (508 positive); test: 16,670 (1,083 positive; 6.50%).

| Model | AP | ROC-AUC | Precision | Recall | F1 | Brier | Threshold | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prevalence | 0.0650 | 0.5000 | 0.0650 | 1.0000 | 0.1220 | 0.0628 | 0.1098 | 0.00 |
| Logistic regression | 0.2039 | 0.8460 | 0.2890 | 0.7405 | 0.4158 | 0.2643 | 0.8767 | 3.47 |
| Random forest | 0.7791 | 0.9024 | 0.8387 | 0.7202 | 0.7750 | 0.0351 | 0.5915 | 4.64 |
| Graph degree RF | 0.7796 | 0.9018 | 0.8538 | 0.7175 | 0.7797 | 0.0355 | 0.6012 | 4.57 |

Graph-degree RF improves AP by only 0.049 percentage points and F1 by 0.477 percentage points relative to local RF, while ROC-AUC and Brier are slightly worse. No uncertainty intervals or repeated seeds were evaluated; no meaningful graph advantage established. Class weighting may distort probability calibration. AP is average precision, not trapezoidal PR-AUC. Unknown labels may be systematically different from labeled examples. Next: time-safe neighbor aggregation, matched feature ablations, repeated seeds and time-block uncertainty, then GNNs.

Evidence: [successful run](https://github.com/brianpaulotzky/NEXUS-Graph-Intelligence/actions/runs/51249810433), [full curves and metrics artifact](https://github.com/brianpaulotzky/NEXUS-Graph-Intelligence/actions/runs/51249810433/artifacts/17627103516), [permanent scalar results and dataset hashes](results/verified_phase1.json). Artifact retention is finite.

## Phase 2 — Advanced graph ablation (execution pending)
XGBoost and LightGBM with identical within-family hyperparameters across local, degree, one-hop and two-hop feature sets, seeds 42–44. Directed incoming/outgoing mean aggregation uses only same or earlier time steps at each hop. Two-hop means are path-weighted, not unique-neighbor averages. Unknown labels are not used as targets; unlabeled node features can contribute to aggregation. Same-step batch availability assumed. Report per-time-step AP (undefined for single-class steps), validation-selected F1 thresholds, and 300 paired test-time-block bootstrap replicates for seed 42 AP differences versus local features. Intervals are exploratory, conditional on fitted models, with only 15 test blocks and no multiplicity adjustment. No Phase 2 results until verified execution.
