"""Deterministic public-request grouped splits for Experiment 5B."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable, Mapping, Sequence

import numpy as np

from load_immutable_inputs import RequestRecord, grouped_fold_id


def fold_manifest(records: Sequence[RequestRecord]) -> list[dict[str, object]]:
    rows = []
    for record in sorted(records, key=lambda row: (row.pool_id, row.suite_id, int(row.request_id))):
        expected = grouped_fold_id(record.pool_id)
        if record.fold_id != expected:
            raise ValueError(f"fold mismatch {record.pool_id}")
        rows.append({
            "pool_id": record.pool_id,
            "dataset": record.dataset,
            "suite_id": record.suite_id,
            "request_id": record.request_id,
            "model": record.model,
            "context_tokens": record.context_tokens,
            "fold_id": record.fold_id,
            "group_key": "pool_id",
        })
    validate_grouping(rows)
    return rows


def validate_grouping(rows: Sequence[Mapping[str, object]]) -> None:
    folds_by_pool: dict[str, set[int]] = defaultdict(set)
    for row in rows:
        folds_by_pool[str(row["pool_id"])].add(int(row["fold_id"]))
    leaks = {pool: folds for pool, folds in folds_by_pool.items() if len(folds) != 1}
    if leaks:
        raise ValueError(f"public source IDs cross folds: {leaks}")


def grouped_cv_splits(rows: Sequence[Mapping[str, object]]) -> list[tuple[np.ndarray, np.ndarray, str]]:
    splits = []
    fold_values = np.asarray([int(row["fold_id"]) for row in rows], dtype=np.int64)
    for fold in range(5):
        test = np.flatnonzero(fold_values == fold)
        train = np.flatnonzero(fold_values != fold)
        assert_no_group_leakage(rows, train, test)
        splits.append((train, test, f"fold_{fold}"))
    return splits


def leave_one_value_out_splits(
    rows: Sequence[Mapping[str, object]],
    field: str,
    values: Iterable[str],
    prefix: str,
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    splits = []
    for value in values:
        test = np.asarray([index for index, row in enumerate(rows) if str(row[field]) == value], dtype=np.int64)
        train = np.asarray([index for index, row in enumerate(rows) if str(row[field]) != value], dtype=np.int64)
        if not len(test) or not len(train):
            raise ValueError(f"empty leave-out split {field}={value}")
        splits.append((train, test, f"{prefix}_{value}"))
    return splits


def grouped_leave_one_suite_out_splits(
    rows: Sequence[Mapping[str, object]], suite_id: str
) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Hold out a suite and cross-fit its public groups to preserve source isolation."""
    output = []
    for fold in range(5):
        test = np.asarray(
            [i for i, row in enumerate(rows) if row["suite_id"] == suite_id and int(row["fold_id"]) == fold],
            dtype=np.int64,
        )
        if not len(test):
            continue
        train = np.asarray(
            [i for i, row in enumerate(rows) if row["suite_id"] != suite_id and int(row["fold_id"]) != fold],
            dtype=np.int64,
        )
        if not len(train):
            raise ValueError(f"empty grouped leave-one-suite training set {suite_id}/fold={fold}")
        assert_no_group_leakage(rows, train, test)
        output.append((train, test, f"leave_{suite_id}_fold_{fold}"))
    return output


def cross_model_splits(rows: Sequence[Mapping[str, object]]) -> list[tuple[np.ndarray, np.ndarray, str]]:
    """Grouped OOF transfer: target-model fold f is unseen in the source-model training rows."""
    output = []
    for source, target in (("model_a", "model_b"), ("model_b", "model_a")):
        for fold in range(5):
            train = np.asarray(
                [i for i, row in enumerate(rows) if row["model"] == source and int(row["fold_id"]) != fold],
                dtype=np.int64,
            )
            test = np.asarray(
                [i for i, row in enumerate(rows) if row["model"] == target and int(row["fold_id"]) == fold],
                dtype=np.int64,
            )
            if not len(test):
                continue
            assert_no_group_leakage(rows, train, test)
            output.append((train, test, f"{source}_to_{target}_fold_{fold}"))
    return output


def assert_no_group_leakage(
    rows: Sequence[Mapping[str, object]],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
) -> None:
    train_groups = {str(rows[int(index)]["pool_id"]) for index in train_indices}
    test_groups = {str(rows[int(index)]["pool_id"]) for index in test_indices}
    overlap = train_groups & test_groups
    if overlap:
        raise AssertionError(f"train/test public-ID leakage: {sorted(overlap)}")


def inner_training_splits(rows: Sequence[Mapping[str, object]], train_indices: Sequence[int]) -> list[tuple[np.ndarray, np.ndarray]]:
    train_set = {int(index) for index in train_indices}
    folds = sorted({int(rows[index]["fold_id"]) for index in train_set})
    output: list[tuple[np.ndarray, np.ndarray]] = []
    for fold in folds:
        validation = np.asarray(sorted(index for index in train_set if int(rows[index]["fold_id"]) == fold), dtype=np.int64)
        inner_train = np.asarray(sorted(index for index in train_set if int(rows[index]["fold_id"]) != fold), dtype=np.int64)
        if not len(validation) or not len(inner_train):
            continue
        assert_no_group_leakage(rows, inner_train, validation)
        output.append((inner_train, validation))
    return output
