"""Build the two KG-Res inputs from the preprocessed h5ad files and the TxPert graphs.

1. data/reference_delta/<cell line>.npz
   Measured Δ of every perturbation: names (perturbations) and delta (perturbations x 5,000 genes).
   Training rows supply the neighbor responses; all rows are retrieval candidates.
2. data/kg/<cell line>_one_hop_neighbors.json
   Undirected one-hop neighbors in the union of the graphs used by TxPert (STRING top_20 + GO top_20),
   without self-loops, restricted to perturbations observed in the cell line.

Needs the TxPert code (torch). Rerun only after changing the preprocessing or the graph settings.

Usage: python txpert_adapter/export_reference_and_graph.py [--cell-line HepG2] [--out-dir data]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import yaml

from runtime import ROOT, CustomDataModule, build_graph
from evaluation import reference_delta

CELLS = ('HepG2', 'RPE1', 'Jurkat', 'K562')


def one_hop_neighbors(graph, pert2id, observed):
    """Undirected one-hop neighbors over all graphs, restricted to the observed perturbations."""
    id2pert = {i: p for p, i in pert2id.items() if i >= 0}
    adj = {p: set() for p in observed}
    for _, (edge_index, _, _) in graph.graph_dict.items():
        ei = edge_index.numpy()
        for u, v in zip(ei[0], ei[1]):
            if u == v:
                continue
            pu, pv = id2pert[int(u)], id2pert[int(v)]
            if pu in adj and pv in adj:
                adj[pu].add(pv)
                adj[pv].add(pu)
    return {p: sorted(v) for p, v in sorted(adj.items())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell-line', choices=CELLS, nargs='+', default=list(CELLS))
    ap.add_argument('--out-dir', type=Path, default=ROOT / 'data')
    args = ap.parse_args()
    (args.out_dir / 'reference_delta').mkdir(parents=True, exist_ok=True)
    (args.out_dir / 'kg').mkdir(parents=True, exist_ok=True)
    for cell in args.cell_line:
        cfg = yaml.safe_load((HERE / 'configs' / f'{cell}.yaml').read_text())
        cfg['split_file'] = f"{cfg['split_dir']}/split_0.json"  # the reference and graph do not depend on the split
        dm = CustomDataModule(cfg)
        dm.prepare_data()
        ref = reference_delta(dm)
        np.savez_compressed(args.out_dir / 'reference_delta' / f'{cell}.npz',
                            names=ref.index.to_numpy(dtype=str), delta=ref.to_numpy())
        graph = build_graph(cfg, dm.pert2id, dm.gene2id)
        observed = sorted(set(dm.labels) - {'control'})
        adj = one_hop_neighbors(graph, dm.pert2id, observed)
        payload = {
            'description': 'Undirected one-hop neighbors in the union of STRING (top_20) and GO (top_20), without '
                           'self-loops, restricted to perturbations observed in this cell line.',
            'graph_config': cfg['graph'],
            'n_perturbations': len(adj),
            'n_undirected_edges': sum(len(v) for v in adj.values()) // 2,
            'neighbors': adj,
        }
        (args.out_dir / 'kg' / f'{cell}_one_hop_neighbors.json').write_text(
            json.dumps(payload, indent=1) + '\n')
        print(f'{cell}: {len(adj)} perturbations, {payload["n_undirected_edges"]} undirected edges, '
              f'reference {ref.shape}', flush=True)


if __name__ == '__main__':
    main()
