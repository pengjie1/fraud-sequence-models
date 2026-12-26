"""
Stage 1 baseline: logistic regression + gradient boosting on tabular features.

Synthetic transaction data with the structure that matters for fraud:
per-account sequences, ~0.3% fraud rate, amount/velocity/channel signals,
and a fraud pattern that drifts over time. No real customer data.

Evaluation is time-based (train early, test late) and reports PR-AUC,
ROC-AUC, and precision/recall at fixed alert volumes.

Run:  pip install numpy scikit-learn && python baseline.py
"""

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RNG = np.random.default_rng(42)

N_ACCOUNTS = 4_000
DAYS = 180


def generate_transactions():
    """Synthetic transactions: legit behavior per account + injected fraud."""
    rows = []
    for acct in range(N_ACCOUNTS):
        # Per-account legit profile
        base_amount = RNG.lognormal(mean=3.5, sigma=0.7)      # typical spend
        tx_per_day = RNG.gamma(shape=1.2, scale=0.8)          # activity level
        home_channel = RNG.choice(3, p=[0.6, 0.25, 0.15])     # card/ecom/atm
        n_tx = RNG.poisson(tx_per_day * DAYS)
        times = np.sort(RNG.uniform(0, DAYS, size=n_tx))
        for t in times:
            amount = RNG.lognormal(mean=np.log(base_amount), sigma=0.6)
            channel = home_channel if RNG.random() < 0.9 else RNG.choice(3)
            hour = int(np.clip(RNG.normal(14, 4), 0, 23))
            rows.append((t, acct, amount, channel, hour, 0))

        # Fraud: ~8% of accounts get compromised once; burst of transactions.
        # Pattern drifts: early fraud = large amounts, late fraud = small
        # probing amounts on a different channel (concept drift on purpose).
        if RNG.random() < 0.08:
            t0 = RNG.uniform(10, DAYS - 2)
            drift = t0 / DAYS  # 0 early -> 1 late
            n_fraud = RNG.integers(3, 10)
            for i in range(n_fraud):
                t = t0 + i * RNG.uniform(0.01, 0.3)
                if drift < 0.5:
                    amount = base_amount * RNG.uniform(4, 12)
                else:
                    amount = RNG.uniform(1, 15)  # small probing transactions
                channel = (home_channel + 1) % 3  # off-profile channel
                hour = int(RNG.integers(0, 5))    # overnight
                rows.append((t, acct, amount, channel, hour, 1))

    rows.sort(key=lambda r: r[0])
    return np.array(rows, dtype=float)


def build_features(data):
    """Tabular features incl. simple per-account history aggregates.

    History uses only transactions strictly before the current one
    (expanding window per account), so no future leakage.
    """
    t, acct, amount, channel, hour, y = data.T
    n = len(data)
    log_amount = np.log1p(amount)
    feats = [log_amount, hour, (channel == 1).astype(float),
             (channel == 2).astype(float), (hour < 5).astype(float)]

    # Per-account expanding history: count, mean amount, amount ratio,
    # time since previous transaction, tx in last 1 day (approx via count
    # of prior tx with t > t_now - 1, tracked with a per-account queue).
    hist_count = np.zeros(n)
    amount_ratio = np.ones(n)
    time_since_prev = np.full(n, 30.0)
    tx_last_day = np.zeros(n)
    state = {}  # acct -> [count, sum_amount, last_t, list of recent times]
    for i in range(n):
        a = acct[i]
        if a in state:
            cnt, s, last_t, recent = state[a]
            hist_count[i] = cnt
            amount_ratio[i] = amount[i] / max(s / cnt, 1e-9)
            time_since_prev[i] = t[i] - last_t
            recent = [x for x in recent if x > t[i] - 1.0]
            tx_last_day[i] = len(recent)
            recent.append(t[i])
            state[a] = [cnt + 1, s + amount[i], t[i], recent]
        else:
            state[a] = [1, amount[i], t[i], [t[i]]]
    feats += [np.log1p(hist_count), np.log1p(amount_ratio),
              np.log1p(time_since_prev), tx_last_day]
    return np.column_stack(feats), y.astype(int), t


def evaluate(name, y_true, scores):
    pr_auc = average_precision_score(y_true, scores)
    roc_auc = roc_auc_score(y_true, scores)
    order = np.argsort(-scores)
    out = [f"{name:28s} PR-AUC={pr_auc:.4f}  ROC-AUC={roc_auc:.4f}"]
    for k in (100, 500, 1000):
        top = y_true[order[:k]]
        out.append(f"precision@{k}={top.mean():.3f} "
                   f"recall@{k}={top.sum() / y_true.sum():.3f}")
    print("  ".join(out))
    return pr_auc


def main():
    data = generate_transactions()
    X, y, t = build_features(data)
    print(f"transactions={len(y):,}  fraud={y.sum():,}  "
          f"fraud rate={y.mean():.3%}")

    # Time-based split: train on first 70% of the timeline, test on the rest.
    # The fraud pattern drifts, so this also tests robustness to drift.
    cutoff = np.quantile(t, 0.7)
    train, test = t <= cutoff, t > cutoff
    print(f"train={train.sum():,} (fraud {y[train].sum():,})  "
          f"test={test.sum():,} (fraud {y[test].sum():,})")

    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=1000,
                                          class_weight="balanced"))
    lr.fit(X[train], y[train])
    evaluate("Logistic regression", y[test], lr.predict_proba(X[test])[:, 1])

    gbdt = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                          max_depth=None, class_weight="balanced", random_state=42)
    gbdt.fit(X[train], y[train])
    evaluate("Gradient boosting", y[test], gbdt.predict_proba(X[test])[:, 1])

    print("\nNote: PR-AUC is the headline metric at ~0.3% fraud rate; "
          "ROC-AUC flatters both models.")


if __name__ == "__main__":
    main()
