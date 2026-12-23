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

## Phase 2 — Advanced graph ablation (verified)
XGBoost and LightGBM with identical within-family hyperparameters across local, degree, one-hop and two-hop feature sets, seeds 42–44. Directed incoming/outgoing mean aggregation uses only same or earlier time steps at each hop. Two-hop means are path-weighted, not unique-neighbor averages. Unknown labels are not used as targets; unlabeled node features can contribute to aggregation. Same-step batch availability assumed. Report per-time-step AP (undefined for single-class steps), validation-selected F1 thresholds, and 300 paired test-time-block bootstrap replicates for seed 42 AP differences versus local features. Intervals are exploratory, conditional on fitted models, with only 15 test blocks and no multiplicity adjustment. Phase 2 execution completed successfully.

### Verified Phase 2 results (three-seed means)
| Configuration | AP | ROC-AUC | Precision | Recall | F1 | Brier | Fit seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| XGB local | 0.7800 | 0.9260 | 0.7716 | 0.7061 | 0.7372 | 0.0279 | 0.5001 |
| XGB degree | 0.7797 | 0.9267 | 0.7417 | 0.7101 | 0.7224 | 0.0273 | 0.5028 |
| XGB one-hop | 0.7953 | 0.9329 | 0.8643 | 0.7153 | 0.7827 | 0.0256 | 1.3972 |
| XGB two-hop | 0.7946 | 0.9296 | 0.8394 | 0.7162 | 0.7700 | 0.0247 | 2.1538 |
| LGBM local | 0.7723 | 0.9210 | 0.8058 | 0.6904 | 0.7430 | 0.0275 | 0.7779 |
| LGBM degree | 0.7774 | 0.9218 | 0.8251 | 0.6928 | 0.7529 | 0.0266 | 0.8244 |
| LGBM one-hop | 0.7911 | 0.9270 | 0.8209 | 0.7208 | 0.7670 | 0.0236 | 2.6716 |
| LGBM two-hop | 0.7948 | 0.9316 | 0.8162 | 0.7215 | 0.7654 | 0.0232 | 4.3731 |

### All measured runs
| Model | AP | ROC-AUC | Precision | Recall | F1 | Brier | Fit seconds | Threshold |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prevalence | 0.0650 | 0.5000 | 0.0650 | 1.0000 | 0.1220 | 0.0628 | 0.0000 | 0.1098 |
| XGB local seed 42 | 0.7784 | 0.9269 | 0.7512 | 0.7054 | 0.7276 | 0.0286 | 0.5135 | 0.4862 |
| XGB local seed 43 | 0.7786 | 0.9250 | 0.8038 | 0.6999 | 0.7483 | 0.0277 | 0.4913 | 0.5272 |
| XGB local seed 44 | 0.7831 | 0.9259 | 0.7598 | 0.7128 | 0.7356 | 0.0273 | 0.4954 | 0.4699 |
| XGB degree seed 42 | 0.7781 | 0.9262 | 0.6256 | 0.7267 | 0.6724 | 0.0273 | 0.5020 | 0.2974 |
| XGB degree seed 43 | 0.7800 | 0.9252 | 0.8180 | 0.6971 | 0.7527 | 0.0279 | 0.5036 | 0.5624 |
| XGB degree seed 44 | 0.7811 | 0.9287 | 0.7814 | 0.7064 | 0.7420 | 0.0266 | 0.5029 | 0.4499 |
| XGB one-hop seed 42 | 0.7967 | 0.9325 | 0.8770 | 0.7175 | 0.7892 | 0.0255 | 1.3946 | 0.5986 |
| XGB one-hop seed 43 | 0.7962 | 0.9345 | 0.8774 | 0.7138 | 0.7872 | 0.0253 | 1.4236 | 0.5811 |
| XGB one-hop seed 44 | 0.7931 | 0.9318 | 0.8386 | 0.7147 | 0.7717 | 0.0260 | 1.3733 | 0.5564 |
| XGB two-hop seed 42 | 0.7952 | 0.9321 | 0.9505 | 0.6916 | 0.8006 | 0.0247 | 2.2097 | 0.7006 |
| XGB two-hop seed 43 | 0.7950 | 0.9263 | 0.8217 | 0.7276 | 0.7718 | 0.0246 | 2.1548 | 0.4782 |
| XGB two-hop seed 44 | 0.7935 | 0.9306 | 0.7460 | 0.7295 | 0.7376 | 0.0249 | 2.0970 | 0.3931 |
| LGBM local seed 42 | 0.7709 | 0.9213 | 0.7683 | 0.6981 | 0.7315 | 0.0276 | 0.7488 | 0.4657 |
| LGBM local seed 43 | 0.7711 | 0.9217 | 0.8548 | 0.6741 | 0.7537 | 0.0276 | 0.7719 | 0.6753 |
| LGBM local seed 44 | 0.7750 | 0.9199 | 0.7943 | 0.6990 | 0.7436 | 0.0273 | 0.8131 | 0.5286 |
| LGBM degree seed 42 | 0.7792 | 0.9218 | 0.8458 | 0.6888 | 0.7593 | 0.0265 | 0.8193 | 0.6367 |
| LGBM degree seed 43 | 0.7760 | 0.9214 | 0.7880 | 0.7036 | 0.7434 | 0.0262 | 0.8173 | 0.4565 |
| LGBM degree seed 44 | 0.7770 | 0.9222 | 0.8414 | 0.6861 | 0.7558 | 0.0271 | 0.8366 | 0.6303 |
| LGBM one-hop seed 42 | 0.7916 | 0.9289 | 0.7695 | 0.7304 | 0.7494 | 0.0233 | 2.6361 | 0.3008 |
| LGBM one-hop seed 43 | 0.7915 | 0.9267 | 0.8650 | 0.7156 | 0.7832 | 0.0236 | 2.6837 | 0.5196 |
| LGBM one-hop seed 44 | 0.7903 | 0.9252 | 0.8282 | 0.7165 | 0.7683 | 0.0239 | 2.6951 | 0.4511 |
| LGBM two-hop seed 42 | 0.7946 | 0.9300 | 0.7851 | 0.7285 | 0.7557 | 0.0230 | 4.2817 | 0.3221 |
| LGBM two-hop seed 43 | 0.7972 | 0.9343 | 0.7994 | 0.7248 | 0.7603 | 0.0226 | 4.4174 | 0.3245 |
| LGBM two-hop seed 44 | 0.7926 | 0.9305 | 0.8642 | 0.7110 | 0.7801 | 0.0238 | 4.4203 | 0.5526 |

### Paired temporal bootstrap (seed 42, AP percentage points versus local)
| Comparison | Delta | Exploratory 95% interval | Replicates |
|---|---:|---:|---:|
| XGB degree | -0.022 | -0.307 to 0.258 | 300 |
| XGB one-hop | 1.837 | 1.130 to 2.792 | 300 |
| XGB two-hop | 1.687 | 1.033 to 2.565 | 300 |
| LGBM degree | 0.833 | 0.423 to 1.408 | 300 |
| LGBM one-hop | 2.068 | 1.289 to 2.882 | 300 |
| LGBM two-hop | 2.373 | 1.245 to 3.589 | 300 |

Neighbor aggregation improves AP across both families and all three matched seeds. XGB degree alone has an interval spanning zero. Best observed AP is LGBM two-hop seed 43 (0.797153); best observed ROC-AUC is XGB one-hop seed 43 (0.934451); best F1 is XGB two-hop seed 42 (0.800641). These are descriptive test maxima, not a prospectively selected deployment model. Test set reused from Phase 1; further untouched validation needed. Bootstrap intervals are exploratory, unadjusted for multiple comparisons and conditional on seed 42. Same-step batch features do not establish real-time availability.

Evidence: [successful workflow](https://github.com/brianpaulotzky/NEXUS-Graph-Intelligence/actions/runs/51268015130), [all scalar metrics, per-time-step results and hashes](results/verified_phase2.json). Full PR/ROC arrays in workflow artifact nexus-phase2.

## Phase 3 — Neural graph benchmark (verified)
MLP, GraphSAGE, receiver-normalized GCN variant and single-head GAT, two layers with 32 hidden units, dropout 0.2, Adam, three seeds (42–44), up to 60 epochs and validation AP early stopping (patience 10). Fit scaler on labeled training rows only. Separate cumulative graph snapshots through steps 30, 34 and 49; messages flow only from same/earlier time to receiver. Receiver-only GCN normalization avoids future-dependent source degree; this is not canonical symmetric GCN. Same-step batch availability assumed. Unknown labels never used as targets. Validation F1 thresholds; test AP, ROC-AUC, F1, precision, recall, Brier and curves. Paired 300 time-block bootstrap comparisons against seed-42 MLP are exploratory. Architectures share hidden width but not parameter counts; fixed hyperparameters are not exhaustive tuning. Reused Phase 1/2 test set limits independent claims. CPU execution completed successfully.

### Verified neural results (three-seed means)
| Model | ap | roc_auc | precision | recall | f1 | brier | validation_ap | fit_seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.6420 | 0.8516 | 0.8626 | 0.6193 | 0.7173 | 0.0501 | 0.6903 | 2.8748 |
| GCN | 0.3687 | 0.7761 | 0.3147 | 0.4161 | 0.3557 | 0.0593 | 0.7772 | 12.4547 |
| GraphSAGE | 0.3882 | 0.7811 | 0.3917 | 0.3730 | 0.3769 | 0.0543 | 0.7852 | 15.1330 |
| GAT | 0.1871 | 0.7054 | 0.1726 | 0.2976 | 0.2158 | 0.0759 | 0.6212 | 15.8162 |

### All neural runs
| Model | ap | roc_auc | precision | recall | f1 | brier | validation_ap | fit_seconds | threshold | best_epoch |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP seed 42 | 0.6420 | 0.8491 | 0.9153 | 0.6085 | 0.7310 | 0.0492 | 0.6949 | 2.6068 | 0.3787 | 60.0000 |
| MLP seed 43 | 0.6715 | 0.8529 | 0.9553 | 0.6122 | 0.7462 | 0.0472 | 0.7245 | 3.4601 | 0.3915 | 60.0000 |
| MLP seed 44 | 0.6125 | 0.8527 | 0.7173 | 0.6371 | 0.6748 | 0.0538 | 0.6515 | 2.5575 | 0.3345 | 60.0000 |
| GCN seed 42 | 0.4066 | 0.7948 | 0.3862 | 0.4137 | 0.3995 | 0.0576 | 0.8236 | 12.4165 | 0.3963 | 60.0000 |
| GCN seed 43 | 0.3996 | 0.7890 | 0.2978 | 0.4829 | 0.3684 | 0.0612 | 0.7794 | 12.4078 | 0.3521 | 60.0000 |
| GCN seed 44 | 0.2998 | 0.7443 | 0.2601 | 0.3518 | 0.2991 | 0.0591 | 0.7286 | 12.5397 | 0.2917 | 60.0000 |
| GraphSAGE seed 42 | 0.2146 | 0.6985 | 0.2822 | 0.1699 | 0.2121 | 0.0584 | 0.6921 | 7.3684 | 0.2446 | 13.0000 |
| GraphSAGE seed 43 | 0.4535 | 0.8201 | 0.4084 | 0.4737 | 0.4386 | 0.0533 | 0.8220 | 19.1699 | 0.3685 | 59.0000 |
| GraphSAGE seed 44 | 0.4963 | 0.8246 | 0.4845 | 0.4755 | 0.4800 | 0.0513 | 0.8414 | 18.8606 | 0.3862 | 60.0000 |
| GAT seed 42 | 0.2676 | 0.7502 | 0.1994 | 0.4460 | 0.2756 | 0.0740 | 0.6531 | 18.3743 | 0.3177 | 60.0000 |
| GAT seed 43 | 0.2079 | 0.7537 | 0.2734 | 0.3878 | 0.3207 | 0.0842 | 0.6915 | 19.0445 | 0.4681 | 60.0000 |
| GAT seed 44 | 0.0860 | 0.6124 | 0.0450 | 0.0591 | 0.0511 | 0.0695 | 0.5190 | 10.0298 | 0.2586 | 23.0000 |

### Paired bootstrap versus MLP (seed 42, AP percentage points)
| Model | Delta | Exploratory 95% interval |
|---|---:|---:|
| GCN | -23.54 | -39.20 to -9.13 |
| GraphSAGE | -42.74 | -56.28 to -26.56 |
| GAT | -37.44 | -50.34 to -22.12 |

### Cross-phase best observed metrics (different configurations may attain each maximum)
| Model | ap | roc_auc | f1 | precision | recall |
|---|---:|---:|---:|---:|---:|
| Phase 1 | 0.7796 | 0.9024 | 0.7797 | 0.8538 | 0.7405 |
| Phase 2 | 0.7972 | 0.9345 | 0.8006 | 0.9505 | 0.7304 |
| Phase 3 | 0.6715 | 0.8529 | 0.7462 | 0.9553 | 0.6371 |

All dataset hashes match across phases. Phase 2 remains the strongest descriptive benchmark. All tested GNNs underperform the MLP in mean AP; seed-42 intervals exclude zero in the negative direction. This is not evidence that all GNN architectures fail. Validation-to-test degradation suggests temporal distribution shift, but causality is untested. Investigate local residual paths, directed relation-specific aggregation, longer validation-only tuning (many runs peak at epoch 60), and untouched external evaluation. Same-step availability, reused test data, unequal parameter counts and unadjusted exploratory intervals limit conclusions. No workflow failures; nonblocking Node deprecation warnings.

Evidence: [successful run](https://github.com/brianpaulotzky/NEXUS-Graph-Intelligence/actions/runs/51381495237), [full curves artifact](https://github.com/brianpaulotzky/NEXUS-Graph-Intelligence/actions/runs/51381495237/artifacts/17682958036), [permanent results](results/verified_phase3.json).

## Phase 4 — Residual models, hybrid and explainability (execution pending)
Twelve residual neural runs (MLP, receiver-normalized GCN, GraphSAGE, GAT; seeds 42–44), up to 120 epochs, patience 15. Local hidden and output skip connections preserve transaction features. Refit seed-42 one-hop XGBoost with separate incoming/outgoing means. Select neural run and convex blend weight from {0,.25,.5,.75,1} using validation AP only; zero weight is allowed. Fit logistic calibration on validation logits, then choose F1 thresholds on validation. Report test metrics, curves, per-step AP, paired time-block bootstrap versus XGB, train-quantile PSI for 93 local features by test step, and TreeSHAP mean absolute attribution on 1,000 randomly sampled test rows for the XGB component only (not causal, not hybrid attribution). Hybrid and calibration fit_seconds are placeholders for unmeasured incremental time, not total training cost. Validation reused for selection and calibration; test reused across phases, external validation remains outstanding. Residual neural edges still combine directions under same/earlier-time constraint; relation-specific neural layers not implemented in this phase. Results pending.
