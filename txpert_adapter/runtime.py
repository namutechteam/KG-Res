"""Data module and model builder that connect the preprocessed h5ad files to the public TxPert code.

The model architecture and loss come unchanged from third_party/TxPert (gspp). This file
1. reads the preprocessed sparse h5ad cell by cell in the TxPert input format,
2. computes the validation metric as the Pearson correlation of per-perturbation mean expression
   changes (the public code also scores the test set every epoch; here only validation is scored),
3. builds the TxPert (Exphormer) model on the STRING and GO graphs.
"""
import copy
import hashlib
import json
import sys
from pathlib import Path

import anndata as ad
import h5py
import lightning as L
import numpy as np
import pandas as pd
import torch
from anndata.io import read_elem
from scipy import sparse
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
TXPERT = ROOT / 'third_party/TxPert'
sys.path.insert(0, str(TXPERT))

from gspp.data.data_utils import collate_fn  # noqa: E402
from gspp.data.graphmodule import GSPGraph  # noqa: E402
from gspp.predictor import PertPredictor  # noqa: E402

SPLIT_KEYS = ('train', 'val', 'test')


def resolve(path):
    """Resolve relative paths against the repository root."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p


def check_splits(splits, targets):
    """Check that train/val/test (+excluded) are disjoint and cover every perturbation in the h5ad."""
    unknown = set(splits) - set(SPLIT_KEYS) - {'excluded'}
    if unknown:
        raise ValueError(f'Unknown split keys: {sorted(unknown)}')
    parts = {k: list(splits[k]) for k in SPLIT_KEYS}
    parts['excluded'] = list(splits.get('excluded', []))
    sets = {k: set(v) for k, v in parts.items()}
    if any(not sets[k] for k in SPLIT_KEYS):
        raise ValueError('Empty split')
    for k, v in parts.items():
        if len(sets[k]) != len(v):
            raise ValueError(f'Duplicate perturbation in {k}')
    names = list(parts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sets[a] & sets[b]
            if overlap:
                raise ValueError(f'Perturbation in both {a} and {b}: {sorted(overlap)[:5]}')
    union = set().union(*sets.values())
    if union != set(targets):
        missing = sorted(set(targets) - union)
        extra = sorted(union - set(targets))
        raise ValueError('Splits plus excluded must exactly cover observed perturbations; '
                         f'missing={missing[:5]} extra={extra[:5]}')


def topology_hash(pert_model):
    """sha256 of the graph edges, used to check that a checkpoint was trained on the same graph."""
    h = hashlib.sha256()
    for x in (pert_model.edge_index, pert_model.edge_type_multihot, pert_model.local_edge_index):
        if x is not None:
            h.update(x.detach().cpu().numpy().tobytes())
    return h.hexdigest()


class SparseCells(Dataset):
    """Return one cell as a TxPert input tuple."""

    def __init__(self, dm, rows):
        self.dm = dm
        self.rows = np.asarray(rows, dtype=int)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        i = self.rows[index]
        d = self.dm
        p = d.labels[i]
        b = d.batches[i]
        # Public TxPert adds the control embedding (-1) for both controls and single perturbations.
        ids = [-1] if p == 'control' else [d.pert2id[p], -1]
        return (torch.from_numpy(d.adata.X[i].toarray().ravel()),
                torch.from_numpy(d.control_means[b]),
                torch.zeros(2), ids, p, '1+1', str(d.adata.obs_names[i]), d.cell_line, b)


class CustomDataModule(L.LightningDataModule):
    """Read one preprocessed h5ad (one cell line) and one split file.

    Required cfg keys: cell_line, input_h5ad, split_file, node_genes_file, batch_size.
    """

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.cell_line = cfg['cell_line']
        self.batch_size = int(cfg['batch_size'])
        self.loaded = False

    def prepare_data(self):
        if self.loaded:
            return
        source = resolve(self.cfg['input_h5ad'])
        with h5py.File(source) as f:
            x = read_elem(f['X'])
            obs = read_elem(f['obs'])
            var = read_elem(f['var'])
        x = sparse.csr_matrix(x, dtype=np.float32)
        if not np.isfinite(x.data).all():
            raise ValueError('Non-finite expression')
        if obs[['perturbation', 'batch']].isna().any().any():
            raise ValueError('Missing perturbation/batch')
        if not obs.index.is_unique or not var.index.is_unique:
            raise ValueError('Duplicate cell/gene IDs')
        self.labels = obs.perturbation.astype(str).to_numpy()
        self.batches = obs.batch.astype(str).to_numpy()
        if any('+' in p for p in self.labels):
            raise ValueError('Only single-gene conditions are supported')
        if (x.data < 0).any():
            raise ValueError('Expected nonnegative log-normalized expression')
        self.adata = ad.AnnData(x, obs=obs, var=var)
        self.adata.obs['cell_line'] = self.cell_line
        self.adata.obs['control'] = (self.labels == 'control').astype(int)
        self.adata.obs['condition'] = np.where(
            self.labels == 'control', 'ctrl', np.char.add(self.labels.astype(str), '+ctrl'))
        self.adata.obs['condition_name'] = (
            self.cell_line + '_' + self.adata.obs.condition.astype(str) + '_1+1')
        self.splits = json.loads(resolve(self.cfg['split_file']).read_text())
        targets = set(self.labels) - {'control'}
        check_splits(self.splits, targets)
        genes = json.loads(resolve(self.cfg['node_genes_file']).read_text())
        if len(genes) != len(set(genes)):
            raise ValueError('Duplicate node genes')
        if targets - set(genes):
            raise ValueError(f'Unmapped perturbations: {sorted(targets - set(genes))}')
        self.pert2id = {g: i for i, g in enumerate(genes)}
        self.pert2id['ctrl'] = -1
        self.id2pert = {i: g for g, i in self.pert2id.items()}
        self.gene2id = {g: i for i, g in enumerate(var.index.astype(str))}
        self.input_dim = self.output_dim = self.adata_output_dim = x.shape[1]
        # Mean control expression per batch. Δ subtracts the control mean of the same batch.
        self.control_means = {}
        controls = self.labels == 'control'
        for b in sorted(set(self.batches)):
            ids = np.flatnonzero(controls & (self.batches == b))
            if not len(ids):
                raise ValueError(f'No control cells in batch {b}')
            self.control_means[b] = np.asarray(x[ids].mean(axis=0)).ravel().astype(np.float32)
        # Signature used to check that a checkpoint matches the data, genes, graph nodes and split.
        source_stat = source.stat()
        signature = {'cell_line': self.cell_line, 'source_bytes': source_stat.st_size,
                     'source_mtime_ns': source_stat.st_mtime_ns,
                     'genes': var.index.astype(str).tolist(), 'node_genes': genes,
                     'splits': self.splits}
        self.experiment_signature = hashlib.sha256(
            json.dumps(signature, sort_keys=True).encode()).hexdigest()
        self.loaded = True

    def setup(self, stage=None):
        self.prepare_data()
        for split in SPLIT_KEYS:
            mask = np.isin(self.labels, self.splits[split])
            if split == 'train':
                mask |= self.labels == 'control'
            setattr(self, f'{split}_data', SparseCells(self, np.flatnonzero(mask)))

    def loader(self, split):
        return DataLoader(getattr(self, f'{split}_data'), batch_size=self.batch_size,
                          shuffle=split == 'train', drop_last=split == 'train',
                          num_workers=int(self.cfg.get('num_workers', 0)), collate_fn=collate_fn)

    def train_dataloader(self):
        return self.loader('train')

    def val_dataloader(self):
        return self.loader('val')

    def test_dataloader(self):
        return self.loader('test')


class DeltaAccumulator:
    """Accumulate the cell means of predicted and measured Δ per perturbation."""

    def __init__(self):
        self.values = {}

    def add(self, labels, pred, true, control):
        pred = (pred - control).detach().cpu().numpy()
        true = (true - control).detach().cpu().numpy()
        for p in sorted(set(labels)):
            m = np.array(labels) == p
            if p not in self.values:
                self.values[p] = [np.zeros(pred.shape[1], np.float64),
                                  np.zeros(pred.shape[1], np.float64), 0]
            record = self.values[p]
            record[0] += pred[m].sum(0, dtype=np.float64)
            record[1] += true[m].sum(0, dtype=np.float64)
            record[2] += int(m.sum())

    def frame(self):
        rows = []
        for p, (ps, ts, n) in sorted(self.values.items()):
            pred = ps / n
            true = ts / n
            u = pred - pred.mean()
            v = true - true.mean()
            den = np.linalg.norm(u) * np.linalg.norm(v)
            corr = float(u @ v / den) if den > 1e-12 else np.nan
            rows.append({'perturbation': p, 'cells': n,
                         'mse_delta': float(np.mean((pred - true) ** 2)), 'pearson_delta': corr})
        return pd.DataFrame(rows)


class CustomPredictor(PertPredictor):
    """Public PertPredictor with a different validation metric and learning-rate scheduler."""

    def configure_optimizers(self):
        args = self.lr_scheduler_args
        if args.get('type') != 'plateau':
            return super().configure_optimizers()
        optimizer = torch.optim.AdamW(
            (p for p in self.parameters() if p.requires_grad),
            lr=self.lr, weight_decay=self.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=args['factor'], patience=args['patience'],
            threshold=0.0, threshold_mode='abs', min_lr=args['min_lr'])
        return {'optimizer': optimizer, 'lr_scheduler': {
            'scheduler': scheduler, 'monitor': 'val_pearson_delta',
            'interval': 'epoch', 'frequency': args.get('frequency', 1), 'strict': True}}

    def on_save_checkpoint(self, checkpoint):
        checkpoint['custom_data_signature'] = self.experiment_signature
        checkpoint['graph_signature'] = getattr(self, 'graph_signature', None)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get('custom_data_signature') != self.experiment_signature:
            raise ValueError('Checkpoint does not match cell line, source data, genes, graph nodes or split')
        if checkpoint.get('graph_signature') != getattr(self, 'graph_signature', None):
            raise ValueError('Checkpoint graph topology does not match')

    def forward(self, cntr, pert_idxs, p_emb):
        # During evaluation the graph encoder output is computed once and reused.
        cached = getattr(self, '_eval_graph_cache', None)
        if self.training or cached is None:
            return super().forward(cntr, pert_idxs, p_emb)
        pm = self.model.pert_model
        original = pm.forward
        pm.forward = lambda: cached
        try:
            return super().forward(cntr, pert_idxs, p_emb)
        finally:
            pm.forward = original

    def on_train_epoch_start(self):
        self._eval_graph_cache = None

    def on_validation_epoch_start(self):
        self.val_acc = DeltaAccumulator()
        self._eval_graph_cache = self.model.pert_model.forward().detach()

    def validation_step(self, batch, batch_idx):
        pred, _, _ = self(batch.control, batch.pert_idxs, batch.p)
        self.val_acc.add(batch.pert_cond_names, pred, batch.x, batch.control)

    def on_validation_epoch_end(self):
        # The public code also scores the test set here; this code scores validation only.
        self._finish('val', self.val_acc)
        self._eval_graph_cache = None

    def on_test_epoch_start(self):
        self.test_acc = DeltaAccumulator()
        self._eval_graph_cache = self.model.pert_model.forward().detach()

    def test_step(self, batch, batch_idx):
        pred, _, _ = self(batch.control, batch.pert_idxs, batch.p)
        self.test_acc.add(batch.pert_cond_names, pred, batch.x, batch.control)

    def on_test_epoch_end(self):
        self._finish('test', self.test_acc)
        self._eval_graph_cache = None

    def _finish(self, stage, acc):
        df = acc.frame()
        if df.empty:
            raise ValueError(f'No {stage} observations')
        for metric in ('mse_delta', 'pearson_delta'):
            self.log(f'{stage}_{metric}', float(df[metric].mean()), prog_bar=True)
        self.log(f'{stage}_undefined_pearson', float(df.pearson_delta.isna().sum()))
        if self.trainer.is_global_zero and not self.trainer.sanity_checking:
            out = Path(self.trainer.default_root_dir)
            out.mkdir(parents=True, exist_ok=True)
            df.to_csv(out / f'{stage}_per_perturbation_epoch{self.current_epoch:03d}.csv', index=False)


def build_graph(cfg, pert2id, gene2id):
    """Build the TxPert graph object from the config (STRING top_20 + GO top_20)."""
    graphs = copy.deepcopy(cfg['graph'])
    graphs['cache_dir'] = str(TXPERT / 'data/graphs')
    graph = GSPGraph(pert2id=pert2id, gene2id=gene2id, **graphs)
    for name, (edge, _, n) in graph.graph_dict.items():
        if n != len(pert2id) or not edge.numel():
            raise ValueError(f'Invalid/empty graph: {name}')
        if int(edge.min()) < 0 or int(edge.max()) >= n:
            raise ValueError(f'Invalid node index: {name}')
    return graph


def build_model(cfg, dm, device):
    """Return the TxPert model and the connectivity of each graph."""
    graph = build_graph(cfg, dm.pert2id, dm.gene2id)
    model = CustomPredictor(
        input_dim=dm.input_dim, output_dim=dm.output_dim, adata_output_dim=dm.adata_output_dim,
        model_args=copy.deepcopy(cfg['model']), graph=graph, lr=cfg['train']['lr'],
        weight_decay=cfg['train']['weight_decay'],
        lr_scheduler_args=copy.deepcopy(cfg['train'].get('lr_scheduler', {})),
        match_cntr_for_eval=True, device=device).to(device)
    model.graph_signature = topology_hash(model.model.pert_model)
    model.experiment_signature = dm.experiment_signature
    coverage = {}
    targets = sorted(set(dm.labels) - {'control'})
    for name, (edges, _, n) in graph.graph_dict.items():
        connected = set(edges.numpy().ravel().tolist())
        missing = [p for p in targets if dm.pert2id[p] not in connected]
        coverage[name] = {'nodes': n, 'edges': edges.shape[1],
                          'isolated_observed_perturbations': missing}
    coverage['_configuration'] = {'topology_sha256': model.graph_signature}
    return model, coverage
