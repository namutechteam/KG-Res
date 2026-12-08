"""Export predicted Δ for test perturbations from a trained TxPert model and build the measured Δ.

- BulkEvaluator: for each test perturbation, average (prediction for a batch - control mean of that
  batch) weighted by cell number, giving one 5,000-gene Δ. In evaluation mode TxPert predicts the
  same value for all cells of a perturbation in a batch, so this equals the per-cell average.
- reference_delta: measured Δ (mean over cells of expression minus the control mean of the same
  batch) for every perturbation, computed by cache_perturbation_means of the public TxPert code.
"""
import numpy as np
import pandas as pd
import torch

from runtime import ROOT  # noqa: F401  (adds third_party/TxPert to sys.path)
from gspp import metrics as upstream


class BulkEvaluator:
    def __init__(self, dm, split='test'):
        self.targets = sorted(dm.splits[split])
        self.dm = dm
        self.target_index = {p: i for i, p in enumerate(self.targets)}
        batches = sorted(dm.control_means)
        self.batch_index = {b: i for i, b in enumerate(batches)}
        self.controls = np.stack([dm.control_means[b] for b in batches])
        labels = dm.labels
        b = dm.batches
        self.keys = []
        self.counts = np.zeros(len(self.targets), dtype=int)
        self.true = np.zeros((len(self.targets), dm.input_dim), np.float64)
        for p in self.targets:
            ti = self.target_index[p]
            rows = np.flatnonzero(labels == p)
            for batch in sorted(set(b[rows])):
                r = rows[b[rows] == batch]
                n = len(r)
                bi = self.batch_index[batch]
                self.keys.append((ti, bi, n))
                self.counts[ti] += n
                self.true[ti] += (np.asarray(dm.adata.X[r].sum(0)).ravel().astype(np.float64)
                                  - n * self.controls[bi])
        self.true /= self.counts[:, None]
        self.keys = np.asarray(self.keys, dtype=int)

    @torch.no_grad()
    def predict(self, model, z):
        """z is the graph encoder output, model.model.pert_model()."""
        device = z.device
        t = model.model
        base, _, _ = t.cntr_model(torch.tensor(self.controls, device=device))
        ids = torch.tensor([self.dm.pert2id[p] for p in self.targets], device=device)
        pert = z[ids] + z[-1]
        sums = np.zeros_like(self.true)
        for start in range(0, len(self.keys), 512):
            keys = self.keys[start:start + 512]
            ti = torch.tensor(keys[:, 0], device=device)
            bi = torch.tensor(keys[:, 1], device=device)
            pred = t.decoder(base[bi] + pert[ti]).cpu().numpy()
            delta = pred - self.controls[keys[:, 1]]
            np.add.at(sums, keys[:, 0], delta * keys[:, 2, None])
        return sums / self.counts[:, None]

    def metrics(self, pred):
        p = pred - pred.mean(1, keepdims=True)
        t = self.true - self.true.mean(1, keepdims=True)
        den = np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1)
        corr = np.divide((p * t).sum(1), den, out=np.full(len(p), np.nan), where=den > 1e-12)
        mse = np.mean((pred - self.true) ** 2, axis=1)
        return pd.DataFrame({'perturbation': self.targets, 'cells': self.counts,
                             'mse_delta': mse, 'pearson_delta': corr})


def reference_delta(dm):
    """Measured Δ of every perturbation in the cell line, as a DataFrame indexed by perturbation."""
    upstream.PERT_MEANS.clear()
    upstream.cache_perturbation_means(dm.adata, dm.cell_line)
    ref = upstream.PERT_MEANS[dm.cell_line]
    if set(ref.index) != set(dm.labels) - {'control'}:
        raise ValueError('Reference candidate mismatch')
    return ref
