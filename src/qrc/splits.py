from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import SplitConfig
from .data import Dataset


@dataclass(frozen=True)
class OuterFold:
    fold: int
    block_idx: np.ndarray
    train_idx: np.ndarray
    val_idx: np.ndarray
    refit_idx: np.ndarray
    test_idx: np.ndarray
    purge_gap: int
    inter_fold_gap: int


def make_purged_disjoint_folds(
    *,
    total_n: int,
    n_folds: int,
    train_fraction: float,
    validation_fraction: float,
    gap: int,
    min_train_size: int,
) -> list[OuterFold]:
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    test_fraction = 1.0 - train_fraction - validation_fraction
    if min(train_fraction, validation_fraction, test_fraction) <= 0:
        raise ValueError("Train, validation, and test fractions must be positive")

    inter_fold_gap = int(gap)
    available = total_n - inter_fold_gap * (n_folds - 1)
    if available <= 0:
        raise ValueError("Dataset is too short after inter-fold purge gaps")
    block_sizes = np.full(n_folds, available // n_folds, dtype=int)
    block_sizes[: available % n_folds] += 1

    folds: list[OuterFold] = []
    cursor = 0
    all_used: list[np.ndarray] = []
    for fold_no, block_size in enumerate(block_sizes, start=1):
        block_start = cursor
        block_end = block_start + int(block_size)
        block = np.arange(block_start, block_end, dtype=int)
        usable = len(block) - 2 * gap
        if usable <= 0:
            raise ValueError(f"Fold {fold_no} is too short after purge gaps")

        train_n = int(math.floor(usable * train_fraction))
        val_n = int(math.floor(usable * validation_fraction))
        test_n = usable - train_n - val_n
        if train_n < min_train_size:
            raise ValueError(f"Fold {fold_no} has {train_n} training rows; need {min_train_size}")
        if val_n < 20 or test_n < 20:
            raise ValueError(f"Fold {fold_no} is too small: val={val_n}, test={test_n}")

        train_start = block_start
        train_end = train_start + train_n
        val_start = train_end + gap
        val_end = val_start + val_n
        test_start = val_end + gap
        test_end = block_end

        train = np.arange(train_start, train_end, dtype=int)
        val = np.arange(val_start, val_end, dtype=int)
        test = np.arange(test_start, test_end, dtype=int)
        refit = np.concatenate([train, val])
        if len(test) != test_n:
            raise AssertionError("Fold arithmetic is inconsistent")
        used = np.concatenate([train, val, test])
        for previous in all_used:
            if np.intersect1d(used, previous, assume_unique=True).size:
                raise AssertionError("Outer folds overlap")
        all_used.append(used)
        folds.append(
            OuterFold(
                fold=fold_no,
                block_idx=block,
                train_idx=train,
                val_idx=val,
                refit_idx=refit,
                test_idx=test,
                purge_gap=int(gap),
                inter_fold_gap=inter_fold_gap,
            )
        )
        cursor = block_end + (inter_fold_gap if fold_no < n_folds else 0)

    if cursor != total_n:
        raise AssertionError(f"Fold construction ended at {cursor}, expected {total_n}")
    return folds


def build_folds(dataset: Dataset, cfg: SplitConfig, oof_splits: int) -> list[OuterFold]:
    n = dataset.n
    train_fraction = (
        len(dataset.source_train_idx) / n if cfg.train_fraction is None else cfg.train_fraction
    )
    val_fraction = (
        len(dataset.source_val_idx) / n
        if cfg.validation_fraction is None
        else cfg.validation_fraction
    )
    gap = max(0, dataset.horizon - 1) if cfg.purge_gap is None else int(cfg.purge_gap)
    min_train = max(80, dataset.sequence_length * 5, int(oof_splits) * 20)
    return make_purged_disjoint_folds(
        total_n=n,
        n_folds=int(cfg.n_folds),
        train_fraction=float(train_fraction),
        validation_fraction=float(val_fraction),
        gap=gap,
        min_train_size=min_train,
    )


