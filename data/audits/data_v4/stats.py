"""AUROC helpers: cluster-bootstrap CI and grouped-CV logistic regression."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

SEED = 0


def auroc_ci(y, s, g, n=2000):
    y, s, g = map(np.asarray, (y, s, g))
    rng = np.random.default_rng(SEED)
    u = np.unique(g)
    rows = {k: np.flatnonzero(g == k) for k in u}
    b = []
    for _ in range(n):
        idx = np.concatenate([rows[k] for k in rng.choice(u, len(u))])
        if y[idx].min() != y[idx].max():
            b.append(roc_auc_score(y[idx], s[idx]))
    return roc_auc_score(y, s), *np.percentile(b, [2.5, 97.5])


def cv_auroc(X, y, g, k=5):
    """Grouped-CV AUROC of a logistic regression on X (dense array or sparse)."""
    y, g = np.asarray(y), np.asarray(g)
    k = min(k, len(np.unique(g)))
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        if len(np.unique(y[tr])) < 2:
            p[te] = y[tr].mean()
            continue
        p[te] = LogisticRegression(max_iter=3000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, p)


def onehot(df, cols):
    return pd.get_dummies(df[cols].astype(str)).to_numpy(float)
