"""Evaluation metrics. pred and true are (perturbations x genes) arrays of Δ, the mean expression change versus controls."""
import numpy as np
from scipy.stats import pearsonr


def pearson_rows(pred, true):
    """Pearson correlation of each row."""
    u = pred - pred.mean(1, keepdims=True)
    v = true - true.mean(1, keepdims=True)
    den = np.maximum(np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1), 1e-12)
    return (u * v).sum(1) / den


def centered_pearson_rows(pred, true, mu_tr):
    """Centered correlation: Pearson correlation of the deviations from the training mean."""
    return pearson_rows(pred - mu_tr[None], true - mu_tr[None])


def mse_rows(pred, true):
    """Mean squared error of each row."""
    return np.mean((pred - true) ** 2, axis=1)


def spread(pred):
    """Square root of the mean, across genes, of the variance across perturbations."""
    return float(np.sqrt(np.mean(np.var(pred, axis=0, ddof=0))))


def retrieval_rows(pred, queries, candidate_names, candidate_delta):
    """Normalized retrieval rank of each row, as in the public TxPert RetrievalMetric.

    Fraction of candidates whose measured Δ correlates less with the prediction than the measured Δ
    of the query itself. Ties are broken alphabetically by name. Chance level is about 0.5.
    """
    names = np.asarray(candidate_names).astype(str)
    truth = np.asarray(candidate_delta, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    p = pred - pred.mean(1, keepdims=True)
    t = truth - truth.mean(1, keepdims=True)
    pn = np.linalg.norm(p, axis=1)
    tn = np.linalg.norm(t, axis=1)
    if (pn <= 1e-12).any() or (tn <= 1e-12).any():
        raise ValueError('Pearson correlation is undefined for constant vectors')
    sims = (p / pn[:, None]) @ (t / tn[:, None]).T
    lookup = {n: i for i, n in enumerate(names)}
    out = np.empty(len(queries))
    for row, q in enumerate(queries):
        qi = lookup[q]
        v = sims[row]
        own = v[qi]
        # recompute near-ties with scipy so that the order matches the public implementation
        near = np.flatnonzero(np.abs(v - own) < 1e-10)
        if len(near) > 1:
            for j in near:
                v[j] = pearsonr(pred[row], truth[j]).statistic
            own = v[qi]
        below = (v < own) | ((v == own) & (names < q))
        out[row] = below.sum() / len(names)
    return out
