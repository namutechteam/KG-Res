"""KG-Res: add the mean-centered measured responses of knowledge-graph neighbors to a frozen prediction.

Training-free post-processing for unseen perturbation predictors. Inputs:
  train_delta   measured Δ of the training perturbations (perturbations x genes)
  train_names   row names of train_delta
  neighbors     {perturbation: [one-hop neighbors]} (undirected, without self-loops)
  base_pred     frozen prediction of Δ for the query perturbations (perturbations x genes)

For a query p with training neighbors N_tr(p), n_p = |N_tr(p)| and training mean mu_tr,
  z_p(tau) = sum_{j in N_tr(p)} (Δ_j - mu_tr) / (n_p + tau)      (0 if n_p = 0)
  KG-Res   = base_pred_p + lam * z_p(tau)                         (default lam = 0.20, tau = 1)

Example:
    from kgres import NeighborDeviation, kg_res
    nb = NeighborDeviation(train_delta, train_names, neighbors, query_names)
    corrected = kg_res(base_pred, nb, lam=0.20, tau=1.0)
"""
import numpy as np

DEFAULT_LAMBDA = 0.20
DEFAULT_TAU = 1.0


class NeighborDeviation:
    """Collect the responses of the one-hop training neighbors of each query perturbation."""

    def __init__(self, train_delta, train_names, neighbors, test_names):
        self.train_delta = np.asarray(train_delta, dtype=np.float64)
        self.train_names = [str(n) for n in train_names]
        self.test_names = [str(n) for n in test_names]
        self.mu_tr = self.train_delta.mean(axis=0)
        index = {n: i for i, n in enumerate(self.train_names)}
        # membership[i, j] = 1 if training perturbation j is a one-hop neighbor of query i
        self.membership = np.zeros((len(self.test_names), len(self.train_names)))
        for i, q in enumerate(self.test_names):
            for nb in neighbors.get(q, ()):
                if nb in index and nb != q:
                    self.membership[i, index[nb]] = 1.0
        self.n_neighbors = self.membership.sum(axis=1).astype(int)

    def _aggregate(self, membership, values, tau):
        n = membership.sum(axis=1)
        z = membership @ values
        has = n > 0
        z[has] /= (n[has] + tau)[:, None]
        z[~has] = 0.0
        return z

    def z(self, tau=DEFAULT_TAU):
        """Neighbor deviation z_p(tau), centered on the training mean."""
        return self._aggregate(self.membership, self.train_delta - self.mu_tr[None, :], tau)

    def z_uncentered(self, tau=DEFAULT_TAU):
        """Control: aggregate the raw neighbor responses without subtracting the training mean."""
        return self._aggregate(self.membership, self.train_delta, tau)

    def z_random(self, rng, tau=DEFAULT_TAU):
        """Control: replace the neighbors by the same number of randomly drawn training perturbations.

        The draws follow the order of the query perturbations and skip those without neighbors.
        """
        index = {n: i for i, n in enumerate(self.train_names)}
        membership = np.zeros_like(self.membership)
        for i, n in enumerate(self.n_neighbors):
            if n > 0:
                picked = rng.choice(self.train_names, size=int(n), replace=False)
                membership[i, [index[str(p)] for p in picked]] = 1.0
        return self._aggregate(membership, self.train_delta - self.mu_tr[None, :], tau)


def kg_res(base_pred, nb, lam=DEFAULT_LAMBDA, tau=DEFAULT_TAU):
    """KG-Res: base_pred + lam * z_p(tau). Predictions without training neighbors are unchanged."""
    return np.asarray(base_pred, dtype=np.float64) + lam * nb.z(tau)


# Reference predictors and ablation controls

def kg_only(nb, tau):
    """Standalone neighbor predictor mu_tr + z_p(tau)."""
    return nb.mu_tr[None, :] + nb.z(tau)


def mean_baseline(nb):
    """Predict the training mean for every query."""
    return np.tile(nb.mu_tr, (len(nb.test_names), 1))


def weighted_average(base_pred, nb, lam=DEFAULT_LAMBDA, tau=DEFAULT_TAU):
    """(1 - lam) * base_pred + lam * kg_only(tau)."""
    return (1.0 - lam) * np.asarray(base_pred, dtype=np.float64) + lam * kg_only(nb, tau)


def uncentered_sum(base_pred, nb, lam=DEFAULT_LAMBDA, tau=DEFAULT_TAU):
    """base_pred + lam * shrunken mean of the raw neighbor responses."""
    return np.asarray(base_pred, dtype=np.float64) + lam * nb.z_uncentered(tau)


def random_neighbor_sum(base_pred, nb, rng, lam=DEFAULT_LAMBDA, tau=DEFAULT_TAU):
    """KG-Res with randomly drawn training perturbations instead of graph neighbors."""
    return np.asarray(base_pred, dtype=np.float64) + lam * nb.z_random(rng, tau)


def scale_deviation(base_pred, mu_tr, alpha):
    """Dispersion scaling: mu_tr + alpha * (base_pred - mu_tr)."""
    base_pred = np.asarray(base_pred, dtype=np.float64)
    return mu_tr[None, :] + alpha * (base_pred - mu_tr[None, :])


def spread_preserving_ensemble(pred_a, pred_b):
    """Mean of two predictions, rescaled to the cross-perturbation spread of pred_a."""
    pred_a = np.asarray(pred_a, dtype=np.float64)
    pred_b = np.asarray(pred_b, dtype=np.float64)
    ens = 0.5 * (pred_a + pred_b)
    center = ens.mean(0, keepdims=True)
    dev = ens - center
    target = np.sqrt(np.mean((pred_a - pred_a.mean(0, keepdims=True)) ** 2))
    current = np.sqrt(np.mean(dev ** 2))
    return center + dev * (target / max(current, 1e-8))
