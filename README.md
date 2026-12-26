# Transaction Fraud: From Tabular Baselines to Sequence Models

A hands-on study of one question: **how much do sequence models actually add
over strong tabular baselines for transaction fraud detection — and at what
cost in complexity, latency, and explainability?**

Fraud is inherently sequential: the signal often lives in the pattern of a
customer's recent transactions, not in any single transaction. Tabular models
see hand-engineered aggregates of that history; sequence models learn the
representation directly. This repo builds both, on the same data and the same
evaluation protocol, and compares them honestly.

## Roadmap

| Stage | Model | Status |
|---|---|---|
| 1 | Logistic regression + gradient boosting (tabular baseline) | ✅ `baseline.py` |
| 2 | MLP on engineered features | planned |
| 3 | LSTM over per-account transaction sequences | planned |
| 4 | Small Transformer (attention over transaction history) | planned |
| 5 | Comparison: PR-AUC, precision@k, calibration, latency, failure modes | planned |

Each stage reports the same metrics on the same time-based split, so gains (or
the lack of them) are attributable to the model, not the evaluation.

## Data

No real customer data. Two options, both public/synthetic:

- **Default (this repo):** a synthetic transaction generator (`baseline.py`)
  that mimics the structure that matters — per-account sequences, strong class
  imbalance (~0.3% fraud), amount/velocity/channel signals, and a fraud pattern
  that shifts over time. Runs anywhere, no download.
- **Public benchmark (later stages):** [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection)
  or [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), with the same
  evaluation protocol.

## Evaluation protocol

- **Time-based split** (train on earlier transactions, test on later ones) —
  random splits leak future information and flatter every model.
- **PR-AUC** as the headline metric under heavy imbalance; ROC-AUC reported
  alongside, with a note on why it misleads here.
- **Precision/recall at operationally meaningful thresholds**, not just
  ranking metrics.
- Calibration checked before any threshold-based claim.

## Run the baseline

```bash
pip install numpy scikit-learn
python baseline.py
```

## Background

Built by a quantitative modeling practitioner with experience in fraud
detection, consumer credit risk, and marketing mix modeling, as a structured
way to evaluate modern sequence architectures against the tabular methods that
still run most production fraud systems.
