"""Paths and data loading shared by the analysis scripts."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / 'data'
CELLS = ('HepG2', 'RPE1', 'Jurkat', 'K562')
SPLITS = (0, 1, 2, 3, 4)
DATASET = {'HepG2': 'Nadig_HepG2', 'Jurkat': 'Nadig_Jurkat',
           'RPE1': 'Replogle_RPE1essential', 'K562': 'Replogle_K562essential'}


def parse_args(doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--predictions-dir', type=Path, default=DATA / 'txpert_predictions')
    ap.add_argument('--out', type=Path, default=ROOT / 'results')
    args = ap.parse_args()
    (args.out / 'intermediate').mkdir(parents=True, exist_ok=True)
    return args


def load_reference(cell):
    """Measured Δ of every perturbation, indexed by perturbation."""
    z = np.load(DATA / f'reference_delta/{cell}.npz', allow_pickle=True)
    return pd.DataFrame(z['delta'].astype(np.float64), index=z['names'].astype(str))


def load_neighbors(cell):
    """One-hop neighbors in the union of the STRING and GO graphs."""
    return json.loads((DATA / f'kg/{cell}_one_hop_neighbors.json').read_text())['neighbors']


def load_split(cell, split):
    return json.loads((DATA / f'splits/{cell}/split_{split}.json').read_text())


def load_prediction(pred_dir, cell, split, seed=0, targets=None):
    """Names of the test perturbations and the predicted Δ, optionally in the order of targets."""
    z = np.load(pred_dir / f'{cell}_split{split}_seed{seed}.npz', allow_pickle=True)
    names, pred = [str(x) for x in z['perturbations']], z['delta'].astype(np.float64)
    if targets is not None:
        order = {t: i for i, t in enumerate(names)}
        names, pred = list(targets), pred[[order[t] for t in targets]]
    return names, pred
