"""
Stage 2 evaluation: calibration and the alert-cost tradeoff.

Ranking metrics (PR-AUC) say whether fraud scores above legit traffic.
Operations needs two more answers:

1. Calibration — when the model says "30% fraud", is it right 30% of the
   time? Expected-loss math and investigator staffing assume the score
   means something. Models trained with class weights rank well but
   their probabilities are systematically inflated.
2. Threshold economics — every alert costs analyst time; every caught
   fraud prevents a loss. The right alert volume is where the marginal
   alert stops paying for itself, not where F1 peaks or at p = 0.5.

Protocol: three-way time split. Train on the first 55% of the timeline,
fit isotonic calibration on the next 15%, evaluate on the last 30%.
Calibration never sees test data. Note the training cutoff is earlier
than in baseline.py (70%), so the model sees almost none of the drifted
small-amount fraud pattern — ranking quality drops accordingly, which
is itself a finding (drift gets its own stage later).

Run:  pip install numpy scikit-learn && python evaluation.py
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baseline import build_features, generate_transactions

REVIEW_COST = 15.0   # illustrative $ per alert reviewed by an analyst
# Illustrative prevented loss per caught fraud alert. Transaction amount
# is the wrong measure here: late-stage fraud in this data is $1-$15
# probing, and in production the value of catching an alert is mostly
# account-level (stop the burst, reissue the card, avoid chargeback
# operations), not the amount of the flagged transaction.
VALUE_PER_CATCH = 300.0
PROB_BINS = [0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 1.0]


def print_calibration(name, y_true, probs):
    """Fixed probability bins: mean predicted vs observed fraud rate.

    Fixed bins (not quantiles) because class-weighted scores pile up at
    a floor value — quantile bins would hide exactly the region where
    the miscalibration lives.
    """
    idx = np.clip(np.searchsorted(PROB_BINS, probs, side="right") - 1,
                  0, len(PROB_BINS) - 2)
    ece = 0.0
    print(f"\n{name}: Brier={brier_score_loss(y_true, probs):.5f}  "
          f"mean predicted={probs.mean():.4f}  "
          f"observed rate={y_true.mean():.4f}")
    print("| predicted-probability bin | count | mean predicted | "
          "observed fraud rate |")
    print("|---|---:|---:|---:|")
    for b in range(len(PROB_BINS) - 1):
        m = idx == b
        if m.sum() == 0:
            continue
        mean_pred, obs = probs[m].mean(), y_true[m].mean()
        ece += m.mean() * abs(mean_pred - obs)
        print(f"| [{PROB_BINS[b]:.3f}, {PROB_BINS[b + 1]:.3f}) | "
              f"{m.sum():,} | {mean_pred:.4f} | {obs:.4f} |")
    print(f"ECE (fixed bins) = {ece:.4f}")


def alert_economics(y_true, scores):
    """Net benefit of reviewing the top-k alerts.

    Net(k) = value_per_catch * true positives in top k
             - review_cost * k.
    The optimum over all k is in-sample on the test window, so treat it
    as an upper bound on what a fixed threshold chosen in advance can
    achieve; the sensitivity rows show how the optimum moves with the
    assumed value of a catch.
    """
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    tp_cum = np.cumsum(y_sorted)

    def net(k, value):
        return value * tp_cum[k - 1] - REVIEW_COST * k

    print(f"\nAlert economics (review cost ${REVIEW_COST:.0f}/alert, "
          f"value ${VALUE_PER_CATCH:.0f}/caught fraud):")
    print("| alerts k | precision@k | recall@k | net $ |")
    print("|---:|---:|---:|---:|")
    for k in (100, 250, 500, 750, 1000, 1500, 2000, 3000):
        print(f"| {k:,} | {y_sorted[:k].mean():.3f} | "
              f"{tp_cum[k - 1] / y_true.sum():.3f} | "
              f"${net(k, VALUE_PER_CATCH):,.0f} |")

    print("\nSensitivity of the net-optimal alert volume:")
    for value in (100.0, 300.0, 600.0):
        net_all = value * tp_cum - REVIEW_COST * np.arange(1, len(y_true) + 1)
        k_star = int(np.argmax(net_all)) + 1
        print(f"  value ${value:,.0f}/catch -> optimal k={k_star:,} "
              f"(precision {y_sorted[:k_star].mean():.3f}, "
              f"recall {tp_cum[k_star - 1] / y_true.sum():.3f}, "
              f"net ${net_all[k_star - 1]:,.0f})")


def main():
    data = generate_transactions()
    X, y, t = build_features(data)
    print(f"transactions={len(y):,}  fraud={y.sum():,}  "
          f"fraud rate={y.mean():.3%}")

    # Three-way time split: train / calibrate / test.
    c1, c2 = np.quantile(t, [0.55, 0.70])
    train, calib, test = t <= c1, (t > c1) & (t <= c2), t > c2
    for name, m in (("train", train), ("calib", calib), ("test", test)):
        print(f"{name:6s} n={m.sum():,}  fraud={y[m].sum():,}")

    gbdt = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, max_depth=None,
        class_weight="balanced", random_state=42)
    gbdt.fit(X[train], y[train])
    raw_calib = gbdt.predict_proba(X[calib])[:, 1]
    raw_test = gbdt.predict_proba(X[test])[:, 1]

    isotonic = IsotonicRegression(out_of_bounds="clip")
    isotonic.fit(raw_calib, y[calib])
    cal_test = isotonic.predict(raw_test)

    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000,
                                          class_weight="balanced"))
    lr.fit(X[train], y[train])
    lr_test = lr.predict_proba(X[test])[:, 1]

    print("\nRanking on test (isotonic calibration is monotone, so it "
          "cannot change PR-AUC):")
    for name, s in (("Logistic regression", lr_test),
                    ("Gradient boosting", raw_test)):
        print(f"  {name:22s} PR-AUC={average_precision_score(y[test], s):.4f}")
    print("  (baseline.py reported GBDT PR-AUC 0.89 training through "
          "70% of the timeline;\n   training only through 55% excludes "
          "nearly all drifted fraud, hence the drop.)")

    print_calibration("GBDT raw probabilities", y[test], raw_test)
    print_calibration("GBDT isotonic-calibrated", y[test], cal_test)
    print_calibration("Logistic regression (class-weighted)", y[test], lr_test)

    alert_economics(y[test], cal_test)


if __name__ == "__main__":
    main()
