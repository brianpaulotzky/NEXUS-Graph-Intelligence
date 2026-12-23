# NEXUS — Graph Intelligence
Financial Crime Graph Intelligence | Phase 1

Dataset: [Elliptic Bitcoin transaction graph](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set). Predict dataset-defined illicit labels, not criminal guilt. Unknown labels excluded from supervised evaluation.

## Protocol
Train time steps 1–30; validation 31–34; test 35–49. Use 93 local features, excluding supplied aggregate features whose temporal availability is not established. Graph degree features exclude neighbors from future time steps; same-step edges assume batch availability, not real-time scoring. Original local feature provenance also limits operational claims.

Compare prevalence, logistic regression, random forest, and graph-degree random forest. Select F1 thresholds on validation only. Report test AP, ROC-AUC, precision, recall, F1, Brier score, measured PR/ROC curves and training times. Record dataset hashes. Results pending successful execution. No synthetic fallback.

## Run
`pip install -r requirements.txt`
`python benchmark.py /path/to/elliptic`

The GitHub Actions benchmark attempts the public Kaggle download; credentials may be required. Outputs artifacts/metrics.json.
