"""Build Tables 1-3 and Additional file 1 (Tables S1-S4) from the output of evaluate.py and extended.py.

Writes results/Table1.csv, Table2.csv, Table3.csv and Additional_file_1.xlsx.
"""
from common import CELLS, load_neighbors, parse_args

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

METRICS = {'retrieval': 'Retrieval', 'pearson': 'Pearson', 'mse': 'MSE', 'pearson_centered': 'Centered Pearson'}
COMPARISONS = [
    ('kg_res', 'txpert', 'KG-Res vs TxPert'),
    ('kg_res', 'scaled', 'KG-Res vs dispersion-matched scaling'),
    ('kg_res', 'random', 'KG-Res vs random neighbors'),
    ('ridge_kg_res', 'ridge', 'Ridge + KG-Res (λ=0.20) vs ridge'),
    ('ridge_kg_res_val', 'ridge', 'Ridge + KG-Res (validation λ) vs ridge'),
    ('kg_res_go', 'txpert', 'KG-Res (GO edges) vs TxPert'),
    ('kg_res_string_excl', 'txpert', 'KG-Res (STRING-only edges) vs TxPert')]
TABLE3 = {'txpert': 'TxPert', 'kg_res': 'KG-Res (τ = 1)', 'scaled': 'Dispersion-matched scaling',
          'random': 'Random neighbors', 'weighted_average': 'Weighted average', 'uncentered': 'Uncentered addition',
          'kg_res_tau0': 'KG-Res (τ = 0)', 'kg_only_tau1': 'Neighbor average (τ = 1)',
          'kg_only_tau0': 'Neighbor average (τ = 0)', 'mean': 'Training mean'}
README = [
    ('Table S1', 'Paired two-sided Wilcoxon signed-rank tests on distinct test targets (scores averaged across splits), '
                 'bootstrap 95% CIs (2,000 resamples), Holm correction over all 112 tests'),
    ('Table S2', 'Targets with the 15 largest gains and 10 largest losses per cell line in centered Pearson correlation '
                 'from KG-Res (lambda=0.20, tau=1) over TxPert, with reliability class and graph neighbors'),
    ('Table S3', 'Split-level means for all predictors and metrics'),
    ('Table S4', 'Per-target gains for every test target-split pair')]


def paired_tests(scores):
    """One observation per distinct target; differences below 1e-12 are rounding noise and count as zero."""
    rng, rows = np.random.default_rng(1), []
    for cell in CELLS:
        unique = scores[scores.cell_line == cell].groupby(['method', 'perturbation'])[list(METRICS)].mean()
        for a, b, name in COMPARISONS:
            x, y = unique.loc[a], unique.loc[b].loc[unique.loc[a].index]
            for col, metric in METRICS.items():
                diff = (x[col] - y[col]).to_numpy()
                diff = np.where(np.abs(diff) > 1e-12, diff, 0.0)
                boot = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
                rows.append([cell, name, metric, len(diff), diff.mean(), *np.percentile(boot, [2.5, 97.5]),
                             ((diff < 0) if col == 'mse' else (diff > 0)).mean(), wilcoxon(diff[diff != 0]).pvalue])
    t = pd.DataFrame(rows, columns=['Cell line', 'comparison', 'metric', 'Distinct test targets', 'Mean difference',
                                    '95% CI lower', '95% CI upper', 'Fraction of targets improved', 'Wilcoxon P'])
    p = t['Wilcoxon P'].sort_values()
    holm = (p * np.arange(len(p), 0, -1)).clip(upper=1).cummax()
    t['Holm-adjusted P'] = holm.reindex(t.index)
    return t


def per_target_gains(scores):
    key = ['cell_line', 'split', 'perturbation']
    tx = scores[scores.method == 'txpert'].set_index(key)
    kg = scores[scores.method == 'kg_res'].set_index(key)
    cols = ['n_train_neighbors', 'cos_residual_z', 'lambda_star',
            'reliability', 'label', 'neighbor_reliability', 'norm_true_dev']
    g = tx[cols].copy()
    for col in ('retrieval', 'pearson', 'mse', 'pearson_centered'):
        g[f'd_{col}'] = kg[col] - tx[col]
    return g.reset_index()


def extreme_targets(gains):
    u = gains.groupby(['cell_line', 'perturbation']).agg(
        label=('label', 'first'), splits=('split', 'nunique'), mean_train_neighbors=('n_train_neighbors', 'mean'),
        cos_residual_z=('cos_residual_z', 'mean'), lambda_star=('lambda_star', 'mean'),
        d_centered_pearson=('d_pearson_centered', 'mean'), d_retrieval=('d_retrieval', 'mean'),
        d_mse=('d_mse', 'mean'), reliability=('reliability', 'first')).reset_index()
    graphs = {c: load_neighbors(c) for c in CELLS}
    u['graph_neighbors'] = [', '.join(graphs[c][p]) for c, p in zip(u.cell_line, u.perturbation)]
    s = u.sort_values('d_centered_pearson', ascending=False)
    top = s.groupby('cell_line').head(15).assign(group='largest gains')
    low = s[::-1].groupby('cell_line').head(10).assign(group='largest losses')
    return pd.concat([top, low], ignore_index=True)


def main():
    args = parse_args(__doc__)
    mid = args.out / 'intermediate'
    scores = pd.read_csv(mid / 'per_target_scores.csv')
    splits = pd.read_csv(mid / 'per_split_metrics.csv')
    gains = per_target_gains(scores)

    # Table 1
    d = pd.read_csv(mid / 'dataset_summary.csv')
    g = d.groupby('cell_line')
    t1 = g[['targets', 'train', 'val', 'test', 'distinct_test']].first()
    t1['isolated_percent'] = g.isolated.mean() * 100
    t1['mean_train_neighbors'] = g.mean_train_neighbors.mean()
    t1['txpert_spread_percent_of_observed'] = g.txpert_spread.mean() / g.observed_spread.mean() * 100
    t1 = t1.join(gains.groupby('cell_line').label.value_counts(normalize=True).unstack()[['Unreliable', 'Specific', 'Shared']] * 100)
    t1.loc[list(CELLS)].round(1).to_csv(args.out / 'Table1.csv')

    # Tables 2 and 3
    cols = ['retrieval', 'pearson', 'pearson_centered', 'mse']
    m = splits[splits.method.isin(['txpert', 'kg_res'])].groupby(['cell_line', 'method'])[cols].agg(['mean', 'std'])
    m.columns = ['_'.join(c) for c in m.columns]
    m.loc[[(c, k) for c in CELLS for k in ('txpert', 'kg_res')]].to_csv(args.out / 'Table2.csv', float_format='%.6f')
    m = splits.groupby(['cell_line', 'method'])[cols].mean().loc[[(c, k) for c in CELLS for k in TABLE3]].reset_index()
    m.insert(1, 'predictor', m.pop('method').map(TABLE3))
    m.to_csv(args.out / 'Table3.csv', index=False, float_format='%.6f')

    # Additional file 1
    s3 = (scores.groupby(['cell_line', 'split', 'method'])
          [['retrieval', 'pearson', 'mse', 'pearson_centered', 'spread']]
          .mean().reset_index())
    tables = (
        ('Table S1', paired_tests(scores)),
        ('Table S2', extreme_targets(gains)),
        ('Table S3', s3),
        ('Table S4', gains),
    )
    with pd.ExcelWriter(args.out / 'Additional_file_1.xlsx') as x:
        pd.DataFrame(README, columns=['Sheet', 'Content']).to_excel(x, sheet_name='README', index=False)
        for name, table in tables:
            table.to_excel(x, sheet_name=name, index=False)


if __name__ == '__main__':
    main()
