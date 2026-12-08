"""Train TxPert (STRING + GO) on one split of one cell line and save the predicted Δ of test perturbations.

The public TxPert repository has no training code. The training settings follow the public AdaPert
configuration (https://github.com/qkrdmsghk/AdaPert, configs/adapert-k562.yaml), except batch size
512 instead of 64, and were not tuned.

Settings are in txpert_adapter/configs/<cell line>.yaml. The manuscript used
  - at most 200 epochs, validation every 2 epochs, early stopping after 25 validations without an
    improvement in validation Pearson delta, and the checkpoint with the highest value;
  - batch size 512 and AdamW with learning rate 0.001 (plateau scheduler: halved after 10 stalled
    validations, minimum 1e-6);
  - model seed 0, plus a second run with seed 1 for HepG2.

Output in runs/txpert/<cell line>_split<split>_seed<seed>/:
  predictions.npz    delta (test perturbations x 5,000 genes) and perturbations (names)
  test_scores.csv    Pearson delta and MSE per test perturbation
  fit_complete.json  selected checkpoint and validation score
predictions.npz is also copied to runs/txpert_predictions/. To evaluate KG-Res on new predictions,
pass --predictions-dir runs/txpert_predictions to the scripts in analysis/.

Examples:
  python txpert_adapter/train_txpert.py --cell-line HepG2 --split 0
  python txpert_adapter/train_txpert.py --cell-line HepG2 --split 0 --smoke --out-root runs/smoke
  python txpert_adapter/train_txpert.py --cell-line HepG2 --split 0 --eval-checkpoint <ckpt> --out-root runs/recheck
"""
import os
os.environ.setdefault('OMP_NUM_THREADS', '4')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import numpy as np
import torch
import yaml
from lightning import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger

from runtime import ROOT, CustomDataModule, build_model
from evaluation import BulkEvaluator, reference_delta

CELLS = ('HepG2', 'RPE1', 'Jurkat', 'K562')
SPLITS = (0, 1, 2, 3, 4)


def atomic(path, obj):
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str) + '\n')
    tmp.replace(path)


def load_config(cell, split, seed, device, out, smoke=False):
    cfg = yaml.safe_load((HERE / 'configs' / f'{cell}.yaml').read_text())
    cfg['split_file'] = f"{cfg['split_dir']}/split_{split}.json"
    cfg.update(model_seed=seed, device=device)
    cfg['train']['output_dir'] = str(out)
    if smoke:
        cfg['train'].update(max_epochs=2, limit_train_batches=2, limit_val_batches=2,
                            check_val_every_n_epoch=1)
    return cfg


class EpochTiming(Callback):
    """Append the time and validation metrics of each epoch to epoch_timing.jsonl."""

    def on_train_epoch_start(self, trainer, pl_module):
        self.start = time.time()

    def on_validation_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            return
        row = {'epoch': trainer.current_epoch, 'seconds': time.time() - self.start,
               'global_step': trainer.global_step,
               'val_mse_delta': float(trainer.callback_metrics.get('val_mse_delta', float('nan'))),
               'val_pearson_delta': float(trainer.callback_metrics.get('val_pearson_delta', float('nan'))),
               'learning_rate': float(trainer.optimizers[0].param_groups[0]['lr'])}
        with open(Path(trainer.default_root_dir) / 'epoch_timing.jsonl', 'a') as f:
            f.write(json.dumps(row) + '\n')


def prepare_evaluation(model, device):
    """Lightning moves parameters to the CPU after fit; move everything back before evaluation."""
    model.to(device)
    model.model.device = str(device)
    pm = model.model.pert_model
    pm.device = str(device)
    # Public Exphormer keeps edge tensors as plain attributes, so .to() does not move them.
    for name in ('edge_index', 'edge_type_multihot', 'edge_type', 'local_edge_index',
                 'local_edge_weight', 'expander_edge_index'):
        value = getattr(pm, name, None)
        if isinstance(value, torch.Tensor):
            setattr(pm, name, value.to(device))
    model.eval()
    model._eval_graph_cache = None


def fit(cfg, dm, model, out, device):
    train = cfg['train']
    checkpoint = ModelCheckpoint(dirpath=out / 'checkpoints', monitor='val_pearson_delta',
                                 mode='max', save_top_k=1, save_last=True,
                                 filename='epoch{epoch:03d}')
    callbacks = [EpochTiming(), checkpoint,
                 EarlyStopping(monitor='val_pearson_delta', mode='max',
                               patience=train['early_stopping_patience'], min_delta=0.0,
                               check_on_train_epoch_end=False),
                 LearningRateMonitor(logging_interval='epoch')]
    trainer = Trainer(accelerator='gpu' if device == 'cuda' else 'cpu', devices=1,
                      default_root_dir=str(out), max_epochs=train['max_epochs'],
                      limit_train_batches=train.get('limit_train_batches', 1.0),
                      limit_val_batches=train.get('limit_val_batches', 1.0),
                      logger=CSVLogger(str(out), name='logs'), enable_progress_bar=False,
                      log_every_n_steps=25, callbacks=callbacks,
                      check_val_every_n_epoch=train['check_val_every_n_epoch'],
                      num_sanity_val_steps=0)
    last = out / 'checkpoints' / 'last.ckpt'
    trainer.fit(model, datamodule=dm, ckpt_path=str(last) if last.exists() else None)
    if not checkpoint.best_model_path or checkpoint.best_model_score is None:
        raise ValueError('No best validation checkpoint')
    return {'best_checkpoint': checkpoint.best_model_path,
            'best_val_pearson_delta': float(checkpoint.best_model_score),
            'selection_metric': 'val_pearson_delta', 'selection_mode': 'max',
            'training_epochs': trainer.current_epoch}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cell-line', choices=CELLS, required=True)
    ap.add_argument('--split', type=int, choices=SPLITS, required=True)
    ap.add_argument('--model-seed', type=int, default=0, help='Model seed (0 in the manuscript).')
    ap.add_argument('--out-root', type=Path, default=ROOT / 'runs',
                    help='Output root; txpert/ and txpert_predictions/ are created below it.')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--smoke', action='store_true',
                    help='Check that the code runs (2 epochs, 2 batches). Needs a separate --out-root.')
    ap.add_argument('--eval-checkpoint', type=Path, default=None,
                    help='Skip training and only export predictions from this checkpoint.')
    args = ap.parse_args()

    out_root = args.out_root.resolve()
    if args.smoke and out_root == (ROOT / 'runs').resolve():
        raise ValueError('--smoke needs a separate --out-root')
    name = f'{args.cell_line}_split{args.split}_seed{args.model_seed}'
    out = out_root / 'txpert' / name
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'completion.json').exists():
        raise ValueError(f'Refusing to overwrite a finished run: {out}')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable')
    torch.set_num_threads(4)
    started = time.time()

    cfg = load_config(args.cell_line, args.split, args.model_seed, args.device, out, args.smoke)
    seed_everything(args.model_seed, workers=True)
    dm = CustomDataModule(cfg)
    dm.setup('fit')
    model, coverage = build_model(cfg, dm, args.device)
    (out / 'resolved_config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
    atomic(out / 'graph_coverage.json', coverage)

    fitfile = out / 'fit_complete.json'
    if args.eval_checkpoint is not None:
        atomic(fitfile, {'best_checkpoint': str(args.eval_checkpoint.resolve()),
                         'evaluated_existing_checkpoint': True})
    elif not fitfile.exists():
        atomic(fitfile, fit(cfg, dm, model, out, args.device))

    result = json.loads(fitfile.read_text())
    ckpt = torch.load(result['best_checkpoint'], map_location=args.device, weights_only=False)
    model.on_load_checkpoint(ckpt)  # fails if the data, split or graph signature differs
    model.load_state_dict(ckpt['state_dict'])
    prepare_evaluation(model, args.device)

    ev = BulkEvaluator(dm)
    ref = reference_delta(dm)
    np.testing.assert_allclose(ref.loc[ev.targets].to_numpy(), ev.true, rtol=2e-4, atol=3e-6)
    with torch.no_grad():
        pred = ev.predict(model, model.model.pert_model())
    scores = ev.metrics(pred)
    if not np.isfinite(scores[['pearson_delta', 'mse_delta']].to_numpy(dtype=float)).all():
        raise ValueError('Non-finite test metrics')
    scores.insert(0, 'model_seed', args.model_seed)
    scores.insert(0, 'split', args.split)
    scores.insert(0, 'cell_line', args.cell_line)
    scores.to_csv(out / 'test_scores.csv', index=False)
    np.savez_compressed(out / 'predictions.npz', delta=pred, perturbations=np.asarray(ev.targets))
    shared = out_root / 'txpert_predictions'
    shared.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out / 'predictions.npz', shared / f'{name}.npz')
    atomic(out / 'completion.json', {
        'status': 'complete', 'cell_line': args.cell_line, 'split': args.split,
        'model_seed': args.model_seed, 'smoke': args.smoke, **result,
        'test_pearson_delta_mean': float(scores.pearson_delta.mean()),
        'test_mse_delta_mean': float(scores.mse_delta.mean()),
        'seconds_this_invocation': time.time() - started})
    print(f'COMPLETE {out}  pearson_delta={scores.pearson_delta.mean():.4f} '
          f'mse_delta={scores.mse_delta.mean():.5f}', flush=True)


if __name__ == '__main__':
    main()
