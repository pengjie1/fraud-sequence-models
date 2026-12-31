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
| 1b | Evaluation deep-dive: calibration + alert-cost tradeoff | ✅ `evaluation.py` |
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

## Stage 1b: calibration and alert economics (`evaluation.py`)

Ranking quality and probability quality are different properties, and the
alert threshold is an economics decision, not a modeling default. This stage
uses a three-way time split — train on the first 55% of the timeline, fit
isotonic calibration on the next 15%, evaluate on the last 30% — so
calibration never sees test data.

Two findings worth noting before the tables. First, training only through
55% (vs 70% in `baseline.py`) excludes nearly all of the drifted
small-amount fraud pattern, and GBDT PR-AUC falls from 0.89 to 0.60: the
evaluation protocol itself exposes drift sensitivity. Second, class-weighted
training badly distorts probabilities in both directions — the raw GBDT
assigns ~0.83% to 203k transactions whose observed fraud rate is 0.03%,
while under-predicting the mid-range bins by an order of magnitude.

Calibration on the test window (fixed probability bins; ECE = expected
calibration error):

| Model | Mean predicted | Observed rate | ECE | Brier |
|---|---:|---:|---:|---:|
| GBDT raw | 0.0096 | 0.0027 | 0.0092 | 0.00183 |
| GBDT isotonic-calibrated | 0.0026 | 0.0027 | 0.0004 | 0.00140 |
| Logistic regression (class-weighted) | 0.0101 | 0.0027 | 0.0074 | 0.00581 |

Isotonic calibration fixes the level almost exactly; the one visible miss is
the top bin (predicted 0.85, observed 0.77), because the calibration window
is easier than the drifted test window. Logistic regression is the most
overconfident model here despite its reputation for calibrated outputs —
class weighting breaks that property.

Alert economics, assuming $15 review cost per alert and $300 prevented loss
per caught fraud (account-level value; the flagged transaction amount is
the wrong measure when late-stage fraud is $1–$15 probing):

| Alerts k | Precision@k | Recall@k | Net $ |
|---:|---:|---:|---:|
| 100 | 0.740 | 0.132 | $20,700 |
| 500 | 0.662 | 0.592 | $91,800 |
| 1,000 | 0.477 | 0.853 | $128,100 |
| 1,500 | 0.339 | 0.911 | $130,200 |
| 3,000 | 0.170 | 0.911 | $107,700 |

The net-optimal volume is k = 1,282 alerts (precision 0.40, recall 0.91).
Recall caps at 0.911 at any volume: the remaining fraud sits in the score
floor, tied with ~200k legit transactions and unrankable by this model —
a feature/representation limit, which is what the sequence stages attack.
The optimum is also insensitive to the value assumption above $300/catch
(k stays 1,282 at $600), because past that point there is simply no more
rankable fraud to buy.

## Background

Built by a quantitative modeling practitioner with experience in fraud
detection, consumer credit risk, and marketing mix modeling, as a structured
way to evaluate modern sequence architectures against the tabular methods that
still run most production fraud systems.
