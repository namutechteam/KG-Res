"""Compute the split-half reliability and class (Unreliable, Specific, Shared) of every perturbation.

The classes are used to stratify the splits (make_node_genes_and_splits.py) and for the post hoc
analysis in Fig. 4. They are not used in model training, neighbor selection or scoring.

The computation calls the public functions of Wang et al. (2026):
  - reliability: cells of the perturbation and controls are split into disjoint halves, the two Δ are
    correlated (median of 100 repeats) and Spearman-Brown adjusted (sb_from_median_all_genes);
  - class (triage_2d): Unreliable if the reliability is below 0.5; otherwise Shared if the cosine
    with the average response is at least 1/sqrt(2), else Specific.
Only the functions are used, applied to the h5ad files produced by preprocess.py.

Requires scReliability_paper (https://github.com/cbg-ethz/scReliability_paper,
commit c4bba9eac088aad3e09f4e445f18aea5e82f4cc4, MIT), which is not included here.
Pass the location of the clone with --screliability-dir.

Output in data/reliability_classification/: classification_<dataset>.csv and intermediate files.

Usage: python preprocessing/compute_reliability_classification.py --dataset all --screliability-dir <clone>
One dataset takes tens of minutes to several hours on 8 CPU cores.
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['NUMBA_NUM_THREADS'] = '8'
import argparse
import gc
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCRELIABILITY = ROOT / 'third_party/scReliability_paper'
DATASETS = ('Replogle_K562essential', 'Replogle_RPE1essential', 'Nadig_HepG2', 'Nadig_Jurkat')


def load(name, path):
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Pass the scReliability_paper clone with --screliability-dir.')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run(key, rel, sysmet, processed, out, workers):
    cfg = {'path': str(processed / f'{key}.h5ad'), 'pert_col': 'perturbation',
           'ctrl_label': 'control', 'skip_norm': True, 'category': 'genetic'}
    args = SimpleNamespace(n_repeats=100, expr_k=1000, workers=workers, seed=42, reliability_dir=str(out))
    rel.N_HALF_FIXED = []  # only the value using the maximum number of cells is needed, not the curve over cell numbers
    summary_path = out / f'reliability_summary_{key}.csv'
    if not summary_path.exists():
        long, summary, _ = rel.process_dataset(key, cfg, args)
        assert not (long.n_mode == 'ERROR').any()
        assert np.isfinite(summary.sb_from_median_all_genes).all()
        long.to_csv(out / f'reliability_{key}.csv', index=False)
        summary.to_csv(summary_path, index=False)
        del long, summary
        gc.collect()
    met = sysmet.compute_systema_metrics(key, cfg, args)
    met.to_csv(out / f'systema_{key}.csv', index=False)
    merged = sysmet.merge_with_reliability(met, out, key)
    rho = merged.sb_from_median_all_genes
    assert np.isfinite(rho).all() and rho.between(0, 1).all()
    assert merged.loc[rho >= .5, 'cos_sim'].notna().all()
    expected = np.where(rho < .5, 'Unreliable',
                        np.where(merged.cos_sim >= 1 / np.sqrt(2), 'Shared', 'Specific'))
    assert (merged.triage_2d == expected).all()
    assert merged.perturbation.is_unique
    merged.to_csv(out / f'classification_{key}.csv', index=False)
    print(f'DONE {key}: {dict(merged.triage_2d.value_counts())}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['all'] + list(DATASETS), default='all')
    ap.add_argument('--screliability-dir', type=Path, default=DEFAULT_SCRELIABILITY)
    ap.add_argument('--processed-dir', type=Path, default=ROOT / 'data/processed')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'data/reliability_classification')
    ap.add_argument('--workers', type=int, default=8)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    scripts = args.screliability_dir / 'scripts/01_reliability'
    rel = load('screliability_genetic', scripts / 'compute_reliability_genetic_context.py')
    sysmet = load('screliability_systema', scripts / 'compute_reliability_genetic_context_systema.py')
    for key in (DATASETS if args.dataset == 'all' else [args.dataset]):
        run(key, rel, sysmet, args.processed_dir, args.out_dir, args.workers)


if __name__ == '__main__':
    main()
