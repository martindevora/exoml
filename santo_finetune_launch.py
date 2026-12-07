"""
Fine-tunes a trained SANTO model on a packed real-curve set (santo_real_data_generator) and compares it with the
starting model on the validation split. The test split is never read here: it is scored once, with
SANTO.evaluate_packed, after the model is chosen.

Outputs in --output-dir: SANTO_finetuned.keras (best epoch by validation PR AUC), history.csv,
validation_<model>_summary.csv (transit recall, false regions, by mission / cadence / duration) and provenance.json.

Usage (GPU):
    ./santo_gpu.sh python santo_finetune_launch.py --dataset-dir /mnt/e/data/scratch/ml/santo/training_data \
        --model /mnt/e/data/scratch/exoml/exoml/SANTO_model/SANTO_model_chk.h5 \
        --output-dir /mnt/e/data/scratch/ml/santo/finetune_<date>
"""
import argparse
import json
import logging
import os
import subprocess
import sys

import keras
import numpy as np
import tensorflow as tf
from keras.losses import BinaryCrossentropy

from exoml.ml.model.base_model import HyperParams
from exoml.santo.SANTO import SANTO, weighted_binary_crossentropy_param
from exoml.santo.santo_evaluation import evaluate_packed
from exoml.santo.santo_generator import SantoArrayGenerator


def git_state(here):
    commit = subprocess.run(['git', '-C', here, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', here, 'status', '--porcelain', '--untracked-files=no'],
                                capture_output=True, text=True).stdout.strip())
    return commit, dirty


def make_loss(name):
    if name == 'bce':
        return BinaryCrossentropy()
    if name == 'focal':
        return keras.losses.BinaryFocalCrossentropy(apply_class_balancing=True, alpha=0.75, gamma=2.0)
    if name.startswith('weighted:'):
        return weighted_binary_crossentropy_param(float(name.split(':', 1)[1]))
    raise ValueError(f"Unknown loss {name}")


def validation_summary(model, args, name):
    summary, transits, _ = evaluate_packed(model, args.dataset_dir, 'validation', args.threshold,
                                           args.batch_size, args.evaluation_limit)
    summary.to_csv(os.path.join(args.output_dir, f"validation_{name}_summary.csv"), index=False)
    transits.to_csv(os.path.join(args.output_dir, f"validation_{name}_transits.csv"), index=False)
    overall = summary[summary['group'] == 'all'].iloc[0].to_dict()
    logging.info(f"Validation {name}: {json.dumps(overall, default=float)}")
    return overall


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset-dir', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--seed', type=int, default=20261121)
    parser.add_argument('--training-limit', type=int, default=None, help='windows (smoke tests)')
    parser.add_argument('--evaluation-limit', type=int, default=None, help='validation windows (smoke tests)')
    parser.add_argument('--lr-patience', type=int, default=2,
                        help='epochs without val_loss improvement before halving the learning rate (0: never)')
    parser.add_argument('--from-scratch', action='store_true',
                        help='new SANTO network (SANTO.build_model) with fresh weights instead of fine-tuning --model')
    parser.add_argument('--dropout', type=float, default=0.2, help='--from-scratch only')
    parser.add_argument('--spatial-dropout', type=float, default=0.2, help='--from-scratch only')
    parser.add_argument('--l2', type=float, default=0.0, help='--from-scratch only (dense layers)')
    parser.add_argument('--augment', action='store_true',
                        help='random time reversal, shift and depth scaling of the training batches')
    parser.add_argument('--loss', default='bce',
                        help="bce, focal (class-balanced, alpha 0.75, gamma 2) or weighted:<positive weight>")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)-8s %(message)s',
                        handlers=[logging.StreamHandler(sys.stdout)])
    keras.utils.set_random_seed(args.seed)
    logging.info(f"GPUs: {tf.config.list_physical_devices('GPU')}")
    santo = SANTO()
    if args.from_scratch:
        hyperparams = HyperParams(dropout_rate=args.dropout, spatial_dropout_rate=args.spatial_dropout,
                                  l2_regularization=args.l2, l1_regularization=0.0)
        flux = np.load(f"{args.dataset_dir}/validation_flux.npy", mmap_mode='r')
        model = santo.build_model(hyperparams, input_dim=flux.shape[1])
        santo.set_model(model)
    else:
        santo.load_model(args.model)
        model = santo.model
    baseline = validation_summary(model, args, 'start')
    train = SantoArrayGenerator(args.dataset_dir, 'train', args.batch_size, shuffle=True, seed=args.seed,
                                limit=args.training_limit, augment=args.augment)
    validation = SantoArrayGenerator(args.dataset_dir, 'validation', args.batch_size, shuffle=False,
                                     limit=args.evaluation_limit)
    model.compile(optimizer=keras.optimizers.Adam(args.learning_rate, clipnorm=2.0), loss=make_loss(args.loss),
                  # PrecisionAtRecall of Keras 3.3 calls numpy inside the compiled graph and fails: left out
                  metrics=[m for m in santo.instance_metrics() if not isinstance(m, keras.metrics.PrecisionAtRecall)])
    best = os.path.join(args.output_dir, 'SANTO_finetuned.keras')
    callbacks = [keras.callbacks.ModelCheckpoint(best, monitor='val_pr_auc', mode='max', save_best_only=True),
                 keras.callbacks.EarlyStopping(monitor='val_pr_auc', mode='max', patience=args.patience,
                                               restore_best_weights=True),
                 keras.callbacks.CSVLogger(os.path.join(args.output_dir, 'history.csv'))]
    if args.lr_patience > 0:
        callbacks.append(keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=args.lr_patience))
    model.fit(train, validation_data=validation, epochs=args.epochs, callbacks=callbacks, verbose=2)
    finetuned = validation_summary(model, args, 'finetuned')
    commit, dirty = git_state(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(args.output_dir, 'provenance.json'), 'w') as handle:
        json.dump({'arguments': vars(args), 'exoml_commit': commit, 'exoml_dirty': dirty,
                   'tensorflow': tf.__version__, 'keras': keras.__version__,
                   'validation_start': baseline, 'validation_finetuned': finetuned}, handle, indent=2, default=float)


if __name__ == '__main__':
    main()
