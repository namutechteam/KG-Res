"""Compare TxPert, KG-Res, reference predictors and controls on the 20 splits (Tables 1-3).

Writes to results/intermediate/
  per_split_metrics.csv   split means of 13 predictors (Tables 2 and 3)
  dataset_summary.csv     split sizes, graph coverage and spread (Table 1)
  lambda_sweep.csv        sensitivity to lambda and tau
  hepg2_seeds.csv         KG-Res on a second TxPert seed and on a two-seed ensemble (HepG2)
"""
from common import CELLS, SPLITS, load_neighbors, load_prediction, load_reference, load_split, parse_args

import numpy as np
import pandas as pd

from kgres import method as M
from kgres.metrics import centered_pearson_rows, mse_rows, pearson_rows, retrieval_rows, spread

SWEEP_LAMBDAS = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00)


def score(pred, targets, ref, mu):
    true = ref.loc[targets].to_numpy()
    constant = spread(pred) < 1e-12              # training mean: centered correlation is undefined
    return {'retrieval': retrieval_rows(pred, targets, ref.index.to_numpy(), ref.to_numpy()).mean(),
            'retrieval_test_candidates': retrieval_rows(pred, targets, np.asarray(targets), true).mean(),
            'pearson': pearson_rows(pred, true).mean(),
            'pearson_centered': np.nan if constant else centered_pearson_rows(pred, true, mu).mean(),
            'mse': mse_rows(pred, true).mean(), 'spread': spread(pred)}


def predictors(base, nb, split):
    kgres = M.kg_res(base, nb)
    alpha = spread(kgres) / spread(base)
    return alpha, {
        'txpert': base,
        'kg_res': kgres,
        'scaled': M.scale_deviation(base, nb.mu_tr, alpha),
        'random': M.random_neighbor_sum(base, nb, np.random.default_rng(10000 + split * 100)),
        'weighted_average': M.weighted_average(base, nb),
        'uncentered': M.uncentered_sum(base, nb),
        'kg_res_tau0': M.kg_res(base, nb, tau=0.0),
        'kg_only_tau1': M.kg_only(nb, 1.0),
        'kg_only_tau0': M.kg_only(nb, 0.0),
        'mean': M.mean_baseline(nb),
        'kg_res_lambda0.10': M.kg_res(base, nb, lam=0.10),
        'kg_res_lambda0.30': M.kg_res(base, nb, lam=0.30),
        'kg_res_lambda0.50': M.kg_res(base, nb, lam=0.50)}


def main():
    args = parse_args(__doc__)
    rows, sweep, info, seeds = [], [], [], []
    for cell in CELLS:
        ref, neighbors = load_reference(cell), load_neighbors(cell)
        tested = set()
        for split in SPLITS:
            sp = load_split(cell, split)
            train = sorted(sp['train'])
            targets, base = load_prediction(args.predictions_dir, cell, split)
            if set(targets) != set(sp['test']):
                raise ValueError(f'{cell} split {split}: predictions do not match the test split')
            tested.update(targets)
            nb = M.NeighborDeviation(ref.loc[train].to_numpy(), train, neighbors, targets)
            alpha, preds = predictors(base, nb, split)
            key = {'cell_line': cell, 'split': split}
            for name, pred in preds.items():
                rows.append({**key, 'method': name, **score(pred, targets, ref, nb.mu_tr)})
            for tau in (0.0, 1.0):
                for lam in SWEEP_LAMBDAS:
                    sweep.append({**key, 'tau': tau, 'lambda': lam,
                                  **score(M.kg_res(base, nb, lam, tau), targets, ref, nb.mu_tr)})
            info.append({**key, 'targets': len(ref), 'train': len(train), 'val': len(sp['val']),
                         'test': len(targets), 'isolated': (nb.n_neighbors == 0).mean(),
                         'mean_train_neighbors': nb.n_neighbors.mean(), 'alpha': alpha,
                         'observed_spread': spread(ref.loc[targets].to_numpy()), 'txpert_spread': spread(base)})
            if cell == 'HepG2':
                _, second = load_prediction(args.predictions_dir, cell, split, 1, targets)
                for name, b in (('seed0', base), ('seed1', second),
                                ('ensemble', M.spread_preserving_ensemble(base, second))):
                    for variant, pred in (('txpert', b), ('kg_res', M.kg_res(b, nb))):
                        seeds.append({'base_model': name, 'split': split, 'variant': variant,
                                      **score(pred, targets, ref, nb.mu_tr)})
        for r in info:
            if r['cell_line'] == cell:
                r['distinct_test'] = len(tested)
        print(cell, 'done', flush=True)
    out = args.out / 'intermediate'
    for name, table in (('per_split_metrics', rows), ('lambda_sweep', sweep),
                        ('dataset_summary', info), ('hepg2_seeds', seeds)):
        pd.DataFrame(table).to_csv(out / f'{name}.csv', index=False)


if __name__ == '__main__':
    main()
