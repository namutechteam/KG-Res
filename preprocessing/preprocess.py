"""Preprocess raw count h5ad files with the scPerturBench defaults into data/processed/<dataset>.h5ad.

Calls preData of the public scPerturBench code with its default arguments:
  1. remove cells with fewer than 200 detected genes and genes detected in fewer than 10 cells
  2. keep cells with a mitochondrial count fraction below 10% (below 15% if at most half of the cells pass)
  3. remove perturbations with fewer than 50 cells (controls are kept; no upper limit on cells)
  4. normalize each cell to 10,000 counts and apply log1p
  5. select 5,000 highly variable genes over all remaining cells (scanpy default, Seurat flavor)
No filter for strong responders is applied.

In the output, X holds normalized log expression of the selected genes, layers['counts'] their counts,
and obs the columns perturbation ('control' for controls) and batch.

Requires scPerturBench (https://github.com/bm2-lab/scPerturBench,
commit 63fd9b95071b894c4f39c8f7eb2bd42ca9a70a77, GPL-3.0), which is not included here.
Pass the location of the clone with --scperturbench-dir.

Usage: python preprocessing/preprocess.py --dataset all --scperturbench-dir <clone>
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
os.environ['NUMBA_NUM_THREADS'] = '8'
import argparse
import gc
import importlib.util
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCPERTURBENCH = ROOT / 'third_party/scPerturBench'
# dataset: (display name, raw file, count location, perturbation column, batch column, control label)
SOURCES = {
    'Replogle_K562essential': ('Replogle K562 essential', 'replogle_2022_k562_essential.h5ad',
                               'X', 'perturbation', 'batch', 'control'),
    'Replogle_RPE1essential': ('Replogle RPE1', 'replogle_2022_rpe1.h5ad',
                               'X', 'perturbation', 'batch', 'control'),
    'Nadig_HepG2': ('Nadig HepG2', 'GSE264667_hepg2_raw_singlecell_01.h5ad',
                    'X', 'gene', 'gem_group', 'non-targeting'),
    'Nadig_Jurkat': ('Nadig Jurkat', 'GSE264667_jurkat_raw_singlecell_01.h5ad',
                     'X', 'gene', 'gem_group', 'non-targeting'),
}


def load_predata(scperturbench_dir):
    path = Path(scperturbench_dir) / 'Perturbation_generalization/Genetic/myUtil1.py'
    if not path.is_file():
        raise FileNotFoundError(f'{path} not found. Pass the scPerturBench clone with --scperturbench-dir.')
    spec = importlib.util.spec_from_file_location('scperturbench_myutil1', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules['scperturbench_myutil1'] = module
    spec.loader.exec_module(module)
    return module.preData


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(path)


def prepare(key, pre_data, raw_dir, out_dir, record_dir):
    name, source, layer, label, batch, ctrl = SOURCES[key]
    dest = out_dir / f'{key}.h5ad'
    if dest.exists():
        print(f'Already exists, skipped: {dest}', flush=True)
        return dest
    print('PREPARE', name, flush=True)
    raw = ad.read_h5ad(raw_dir / source)
    obs = pd.DataFrame(index=raw.obs_names.copy())
    obs['source_row'] = np.arange(raw.n_obs)
    obs['perturbation'] = raw.obs[label].astype(str).replace({ctrl: 'control'})
    assert not raw.obs[label].isna().any()
    obs['batch'] = raw.obs[batch].astype(str)
    obs['cell_line'] = name
    for col in ['gene_transcript', 'guide_id', 'sgID_AB', 'guide_identity', 'good_coverage']:
        if col in raw.obs:
            obs[col] = raw.obs[col].copy()
    var = pd.DataFrame(index=raw.var_names.astype(str))
    var['source_gene_id'] = raw.var_names.astype(str)
    if key.startswith('Nadig'):
        # The Nadig files use Ensembl IDs; switch to gene symbols and keep the original IDs.
        symbols = raw.var['gene_name'].astype(str)
        assert not raw.var['gene_name'].isna().any()
        var.index = pd.Index(symbols.values, name='gene_symbol')
    mat = raw.X if layer == 'X' else raw.layers[layer]
    mat = sparse.csr_matrix(mat, dtype=np.float32)
    mat.eliminate_zeros()
    before = obs.perturbation.value_counts()
    a = ad.AnnData(mat, obs=obs, var=var)
    del raw, mat
    gc.collect()
    initial = a.shape
    np.random.seed(42)
    stages = pre_data(a)  # public defaults: at least 50 cells per perturbation and 10 per gene, no upper limit
    a = stages[-1]
    # preData only flags highly variable genes; keep the 5,000 selected genes here.
    hvg = a.var['highly_variable_5000'].to_numpy(bool)
    hvg_genes = int(hvg.sum())
    assert 4900 <= hvg_genes <= 5100, hvg_genes
    selected = a[:, hvg].copy()
    if 'logNor' in selected.layers:
        del selected.layers['logNor']
    stage_counts = [int(n) for n in stages[:4]]
    del a, stages
    gc.collect()
    after = selected.obs.perturbation.value_counts()
    audit = pd.concat([before.rename('cells_before'), after.rename('cells_after')], axis=1).fillna(0).astype(int)
    audit['status'] = np.where(audit.cells_after > 0, 'retained', 'excluded_by_preprocessing')
    audit.index.name = 'perturbation'
    audit.to_csv(record_dir / f'{key}_perturbation_retention.csv')
    assert (after.drop('control') >= 50).all()
    assert after['control'] >= 16
    x = selected.X.data if sparse.issparse(selected.X) else selected.X
    assert np.isfinite(x).all() and (x >= 0).all()
    assert selected.obs_names.is_unique and selected.var_names.is_unique
    selected.uns['processing_protocol'] = 'scPerturBench preData public defaults; explicit 5000-HVG subset'
    temp = dest.with_suffix('.tmp.h5ad')
    selected.write_h5ad(temp, compression='lzf')
    temp.replace(dest)
    write_json(record_dir / f'{key}_preprocessing.json', {
        'dataset': name, 'source': source, 'count_location': layer, 'input_shape': list(initial),
        'output_shape': list(selected.shape),
        'stage_cell_counts': dict(zip(['valid_identity', 'min_genes200_and_gene_min_cells10',
                                       'adaptive_mito_filter', 'perturbation_min50'], stage_counts)),
        'controls': int(after['control']), 'perturbations': int(len(after) - 1),
        'excluded_perturbations': int(((audit.cells_after == 0) & (audit.index != 'control')).sum()),
        'settings': {'min_genes_per_cell': 200, 'min_cells_per_gene': 10,
                     'min_cells_per_perturbation': 50, 'perturbation_cell_cap': 0,
                     'control_cell_cap': 0, 'target_sum': 10000, 'hvg_requested': 5000,
                     'hvg_flavor': 'scanpy default seurat', 'hvg_scope': 'all retained cells',
                     'mito_rule': 'retain pct_counts_mt<10; if <=50% pass 10, retain <15 instead',
                     'mito_source': 'counts of MT-/mt- symbols in current gene matrix'},
        'scanpy_version': sc.__version__})
    print(f'DONE {name}: {initial} -> {selected.shape}, {len(after) - 1} perturbations', flush=True)
    del selected
    gc.collect()
    return dest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--dataset', choices=['all'] + list(SOURCES), default='all')
    ap.add_argument('--scperturbench-dir', type=Path, default=DEFAULT_SCPERTURBENCH)
    ap.add_argument('--raw-dir', type=Path, default=ROOT / 'data/raw')
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'data/processed')
    ap.add_argument('--record-dir', type=Path, default=None,
                    help='Where to write cell counts per step (default: <out-dir>/../preprocessing_records).')
    args = ap.parse_args()
    record_dir = args.record_dir or args.out_dir.parent / 'preprocessing_records'
    args.out_dir.mkdir(parents=True, exist_ok=True)
    record_dir.mkdir(parents=True, exist_ok=True)
    pre_data = load_predata(args.scperturbench_dir)
    for key in (list(SOURCES) if args.dataset == 'all' else [args.dataset]):
        prepare(key, pre_data, args.raw_dir, args.out_dir, record_dir)


if __name__ == '__main__':
    main()
