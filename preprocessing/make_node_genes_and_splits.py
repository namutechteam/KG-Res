"""Build the TxPert graph node list and the five repeated splits from the preprocessed h5ad files.

1. data/node_genes.json
   Node genes of the public TxPert graphs (third_party/TxPert/data/gears_gene_set.csv), followed by
   the perturbations observed in the four cell lines that are missing from that list.
2. data/splits/<cell line>/split_<0-4>.json and classification.csv
   25% of perturbations are drawn as test, then 20% of the rest as validation, giving
   60% training, 15% validation and 25% test. Sampling is stratified by reliability class.
   "excluded" lists perturbations left out of training; it is always empty here.

Input: data/processed/<dataset>.h5ad and data/reliability_classification/classification_<dataset>.csv

Usage: python preprocessing/make_node_genes_and_splits.py [--out-dir data]
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from anndata.io import read_elem

ROOT = Path(__file__).resolve().parents[1]
CELLS = {'K562': 'Replogle_K562essential', 'RPE1': 'Replogle_RPE1essential',
         'HepG2': 'Nadig_HepG2', 'Jurkat': 'Nadig_Jurkat'}
CLASSES = ('Unreliable', 'Specific', 'Shared')
TEST_FRAC = 0.25
VAL_FRAC = 0.20
N_SPLITS = 5
SEED = 20261110
RHO_COL = 'sb_from_median_all_genes'


def observed_counts(data, cell):
    with h5py.File(data / 'processed' / f'{CELLS[cell]}.h5ad') as f:
        obs = read_elem(f['obs'])
    return obs.perturbation.astype(str).value_counts()


def make_node_genes(data):
    official = pd.read_csv(ROOT / 'third_party/TxPert/data/gears_gene_set.csv',
                           index_col=0).iloc[:, 0].astype(str).tolist()
    targets = set()
    for cell in CELLS:
        targets |= set(observed_counts(data, cell).index) - {'control'}
    nodes = official + sorted(targets - set(official))
    if len(nodes) != len(set(nodes)):
        raise ValueError('Duplicate public graph genes')
    return nodes


def load_cell(data, cell, nodes):
    """Class and cell number of perturbations that are in the h5ad and in the graph."""
    counts = observed_counts(data, cell)
    c = pd.read_csv(data / 'reliability_classification' / f'classification_{CELLS[cell]}.csv')
    c = c.loc[:, ~c.columns.duplicated()]
    c = c[c.perturbation.isin(set(counts.index) - {'control'})]
    c = c[c.perturbation.isin(set(nodes))]
    if c.triage_2d.isna().any():
        raise ValueError(f'{cell}: perturbations without a class')
    if not set(c.triage_2d) <= set(CLASSES):
        raise ValueError(f'{cell}: unexpected classes {sorted(set(c.triage_2d) - set(CLASSES))}')
    out = c[['perturbation', 'triage_2d', RHO_COL, 'n_ko_cells', 'norm_delta_p']].copy()
    out.columns = ['perturbation', 'label', 'rho', 'n_ko_cells', 'effect']
    out['cells'] = counts.reindex(out.perturbation).to_numpy()
    out['ctrl_cells'] = int(counts.get('control', 0))
    return out.sort_values('perturbation').reset_index(drop=True)


def stratified_take(rng, frame, frac):
    """Sample a fraction while keeping the class proportions."""
    total = len(frame)
    want = int(round(total * frac))
    groups = {k: g.perturbation.to_numpy() for k, g in frame.groupby('label')}
    # allocate proportionally, then add the remainder one by one starting with the largest class
    quota = {k: int(np.floor(len(v) * want / total)) for k, v in groups.items()}
    short = want - sum(quota.values())
    for k in sorted(groups, key=lambda k: -len(groups[k]))[:max(short, 0)]:
        quota[k] += 1
    picked = []
    for k in sorted(groups):
        v = groups[k].copy()
        rng.shuffle(v)
        picked.extend(v[:quota[k]].tolist())
    return sorted(picked)


def cell_seed(cell):
    """Deterministic seed from the cell line name (Python hash() changes between runs)."""
    return int(hashlib.sha256(cell.encode()).hexdigest()[:8], 16) % 1000


def build_splits(cell, frame):
    splits = []
    for s in range(N_SPLITS):
        rng = np.random.default_rng(SEED + 1000 * s + cell_seed(cell))
        test = stratified_take(rng, frame, TEST_FRAC)
        rest = frame[~frame.perturbation.isin(test)]
        val = stratified_take(rng, rest, VAL_FRAC)
        train = sorted(set(rest.perturbation) - set(val))
        splits.append({'train': train, 'val': val, 'test': test, 'excluded': []})
    return splits


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, default=ROOT / 'data', help='input folder')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'data', help='output folder')
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    nodes = make_node_genes(args.data)
    (args.out_dir / 'node_genes.json').write_text(json.dumps(nodes, indent=2) + '\n')
    print(f'{len(nodes)} graph node genes')
    for cell in CELLS:
        frame = load_cell(args.data, cell, nodes)
        d = args.out_dir / 'splits' / cell
        d.mkdir(parents=True, exist_ok=True)
        frame.to_csv(d / 'classification.csv', index=False)
        for s, payload in enumerate(build_splits(cell, frame)):
            (d / f'split_{s}.json').write_text(json.dumps(payload, indent=2) + '\n')
        print(f'  {cell:7s} {len(frame):>5d} perturbations: {len(payload["train"])} training, '
              f'{len(payload["val"])} validation, {len(payload["test"])} test')


if __name__ == '__main__':
    main()
