"""Per-target scores, graph-source analysis and transfer to a ridge predictor (Figs. 2-5, Tables S1-S4).

The union graph is split into GO edges, rebuilt with the procedure used for TxPert, and STRING-only edges
(union minus GO). The second predictor is a ridge regression from a 128-dimensional spectral embedding of
the GO graph. Needs third_party/TxPert/data/graphs/go/go_top_50.csv (see README).

Writes to results/intermediate/
  per_target_scores.csv   every test target, split and predictor
  ridge_selection.csv     ridge penalty and lambda selected on validation targets
  graph_coverage.csv      isolated targets and training neighbors by graph source
"""
import json

from common import CELLS, DATA, DATASET, ROOT, SPLITS, load_neighbors, load_prediction, load_reference, load_split, parse_args

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import svds

from kgres import method as M
from kgres.metrics import centered_pearson_rows, mse_rows, pearson_rows, retrieval_rows, spread

LAMBDAS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1.00)
RIDGE_PENALTIES = (1e-2, 1e-1, 1, 10, 100)


def split_graph(go, union):
    """Split the union graph into GO edges (top 20 per target gene) and the remaining STRING-only edges."""
    nodes = set(json.loads((DATA / 'node_genes.json').read_text()))
    go = go[go.source.isin(nodes) & go.target.isin(nodes)]
    go = go.sort_values('importance', ascending=False, kind='stable').groupby('target', sort=False).head(20)
    adj = {p: set() for p in union}
    for a, b in zip(go.source, go.target):
        if a != b and a in adj and b in adj:
            adj[a].add(b)
            adj[b].add(a)
    if any(adj[p] - set(union[p]) for p in union):
        raise ValueError('Rebuilt GO edges are missing from the union graph')
    return {p: sorted(adj[p]) for p in union}, {p: sorted(set(union[p]) - adj[p]) for p in union}


def go_embedding(go, dim=128):
    """Return a function that maps gene names to the spectral embedding of the GO graph (zero if absent)."""
    names = sorted(set(go.source) | set(go.target))
    index = {g: i for i, g in enumerate(names)}
    a = coo_matrix((go.importance.to_numpy(), (go.source.map(index), go.target.map(index))),
                   shape=(len(names), len(names))).tocsr()
    u, s, _ = svds(((a + a.T) * 0.5).astype(float), k=dim)
    emb = u * np.sqrt(np.abs(s))[None]

    def embed(genes):
        x = np.zeros((len(genes), dim))
        for i, g in enumerate(genes):
            if g in index:
                x[i] = emb[index[g]]
        return x
    return embed


def ridge(x, y, x_new, penalty):
    return x_new @ np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


def main():
    args = parse_args(__doc__)
    go = pd.read_csv(ROOT / 'third_party/TxPert/data/graphs/go/go_top_50.csv')
    embed = go_embedding(go)
    rows, selection, coverage = [], [], []
    for cell in CELLS:
        ref, union = load_reference(cell), load_neighbors(cell)
        go_nb, string_nb = split_graph(go, union)
        rel = pd.read_csv(DATA / f'reliability_classification/classification_{DATASET[cell]}.csv').set_index('perturbation')
        rho, label = rel['sb_from_median_all_genes'], rel['triage_2d']
        for split in SPLITS:
            sp = load_split(cell, split)
            train, val = sorted(sp['train']), sorted(sp['val'])
            targets, base = load_prediction(args.predictions_dir, cell, split)
            true, y_train = ref.loc[targets].to_numpy(), ref.loc[train].to_numpy()
            nb = M.NeighborDeviation(y_train, train, union, targets)
            nb_go = M.NeighborDeviation(y_train, train, go_nb, targets)
            nb_string = M.NeighborDeviation(y_train, train, string_nb, targets)
            nb_val = M.NeighborDeviation(y_train, train, union, val)
            mu, z = nb.mu_tr, nb.z()
            kgres = M.kg_res(base, nb)

            # ridge penalty, then lambda, selected by validation MSE
            x, x_val, dev, y_val = embed(train), embed(val), y_train - mu[None], ref.loc[val].to_numpy()
            val_pred = {a: mu[None] + ridge(x, dev, x_val, a) for a in RIDGE_PENALTIES}
            penalty = min(RIDGE_PENALTIES, key=lambda a: mse_rows(val_pred[a], y_val).mean())
            z_val = nb_val.z()
            lam_val = min(LAMBDAS, key=lambda l: mse_rows(val_pred[penalty] + l * z_val, y_val).mean())
            ridge_pred = mu[None] + ridge(x, dev, embed(targets), penalty)
            selection.append({'cell_line': cell, 'split': split, 'ridge_penalty': penalty,
                              'lambda_selected_on_validation': lam_val})

            preds = {
                'txpert': base, 'kg_res': kgres, 'kg_only_tau1': M.kg_only(nb, 1.0),
                'scaled': M.scale_deviation(base, mu, spread(kgres) / spread(base)),
                'random': M.random_neighbor_sum(base, nb, np.random.default_rng(10000 + split * 100)),
                'kg_res_go': M.kg_res(base, nb_go), 'kg_res_string_excl': M.kg_res(base, nb_string),
                'ridge': ridge_pred, 'ridge_kg_res': ridge_pred + M.DEFAULT_LAMBDA * z,
                'ridge_kg_res_val': ridge_pred + lam_val * z, 'mean': M.mean_baseline(nb)}

            # alignment of the neighbor deviation with the TxPert residual, and the optimal lambda per target
            e, zn = true - base, np.linalg.norm(z, axis=1)
            ez = (e * z).sum(1)
            cos = np.where(zn > 0, ez / np.maximum(np.linalg.norm(e, axis=1) * zn, 1e-12), np.nan)
            lam_star = np.where(zn > 0, ez / np.maximum(zn ** 2, 1e-12), np.nan)
            nb_rel = [rho.reindex([train[j] for j in np.flatnonzero(m)]).mean() if m.any() else np.nan
                      for m in nb.membership]
            for name, pred in preds.items():
                df = pd.DataFrame({
                    'cell_line': cell, 'split': split, 'method': name, 'perturbation': targets,
                    'n_train_neighbors': nb.n_neighbors,
                    'retrieval': retrieval_rows(pred, targets, ref.index.to_numpy(), ref.to_numpy()),
                    'pearson': pearson_rows(pred, true), 'mse': mse_rows(pred, true),
                    'pearson_centered': centered_pearson_rows(pred, true, mu), 'spread': spread(pred)})
                if name == 'txpert':
                    df = df.assign(cos_residual_z=cos, lambda_star=lam_star,
                                   reliability=rho.reindex(targets).to_numpy(),
                                   label=label.reindex(targets).to_numpy(), neighbor_reliability=nb_rel,
                                   norm_true_dev=np.linalg.norm(true - mu[None], axis=1))
                rows.append(df)
            cov_row = {'cell_line': cell, 'split': split}
            for src, n in (('union', nb), ('go', nb_go), ('string_only', nb_string)):
                cov_row[f'isolated_{src}'] = (n.n_neighbors == 0).mean()
                cov_row[f'mean_neighbors_{src}'] = np.mean(n.n_neighbors)
            coverage.append(cov_row)
        print(cell, 'done', flush=True)
    out = args.out / 'intermediate'
    pd.concat(rows).to_csv(out / 'per_target_scores.csv', index=False)
    pd.DataFrame(selection).to_csv(out / 'ridge_selection.csv', index=False)
    pd.DataFrame(coverage).to_csv(out / 'graph_coverage.csv', index=False)


if __name__ == '__main__':
    main()
