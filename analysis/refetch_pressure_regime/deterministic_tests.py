"""Deterministic integrity, causality, grouping, model, and resume tests for Experiment 5B."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from build_prefix_features import build_feature_row, compute_prefix_counts
from grouped_splits import (
    assert_no_group_leakage,
    cross_model_splits,
    fold_manifest,
    grouped_cv_splits,
    grouped_leave_one_suite_out_splits,
)
from load_immutable_inputs import (
    EXPERIMENT5A,
    HERE,
    RESULTS,
    Event,
    RequestEvents,
    RequestRecord,
    checkpoint_metadata,
    checkpoint_valid,
    experiment5a_suite_reference,
    load_plan,
    plan_hash,
    read_csv,
    request_records,
    sha256_file,
    verify_event_payload,
    verify_immutable_inputs,
)
from regime_models import (
    RidgeModel,
    ScalarThresholdModel,
    fit_predict_split,
    grouped_bootstrap_intervals,
    target_regimes,
)
from run_experiment import checkpoint_path, implementation_hash, validate_reproduction


class GuardedExcludedEvent:
    decode_step = 2

    @property
    def layer_id(self):
        raise AssertionError("excluded layer payload accessed")

    @property
    def demand(self):
        raise AssertionError("excluded demand payload accessed")

    @property
    def writes(self):
        raise AssertionError("excluded write payload accessed")

    @property
    def births(self):
        raise AssertionError("excluded birth payload accessed")


def synthetic_request(events, *, capacity=2, pool_id="qasper_10"):
    record = RequestRecord("A1", "10", pool_id, "qasper", "test", "model_a", 1024, 72, capacity, 0)
    return RequestEvents(record, {0: tuple(events)}, tuple(f"b{index}" for index in range(16)))


class Experiment5BDeterministicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = load_plan()
        cls.records = request_records()
        cls.targets = read_csv(RESULTS / "full_horizon_targets.csv")
        cls.features = read_csv(RESULTS / "prefix_features.csv")

    def test_01_sealed_plan_and_all_suite_input_checksums(self):
        expected = (HERE / "experiment_plan.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(sha256_file(HERE / "experiment_plan.json"), expected)
        self.assertEqual(plan_hash(), "ef6bb02e2c01250abd69bf10d1729dc0f020c7954bee61fed47a1dbce67317f1")
        audit = verify_immutable_inputs(verify_payloads=False)
        self.assertEqual(audit["status"], "PASS")
        for suite in ("A1", "A2", "A3", "B1", "B2"):
            record = next(row for row in self.records if row.suite_id == suite)
            self.assertEqual(verify_event_payload(record)["status"], "PASS")

    def test_02_experiment5a_integer_reproduction(self):
        passed, checks = validate_reproduction(self.targets)
        self.assertTrue(passed)
        self.assertTrue(all(row["status"] == "PASS" for row in checks))
        expected = experiment5a_suite_reference()
        for suite in ("A1", "A2", "A3", "B1", "B2"):
            rows = [row for row in self.targets if row["suite_id"] == suite]
            self.assertEqual(sum(int(row["lru_h2d_blocks"]) for row in rows), int(expected[suite]["lru_h2d_blocks"]))

    def test_03_prefix_event_boundary(self):
        request = synthetic_request([
            Event(0, 0, 0, frozenset({0}), frozenset(), frozenset()),
            Event(1, 1, 0, frozenset({0}), frozenset(), frozenset()),
            Event(2, 2, 0, frozenset({1}), frozenset(), frozenset()),
        ])
        counts = compute_prefix_counts(request, 2)
        self.assertEqual(counts.included_events, 2)
        self.assertEqual(counts.prefix_lru_h2d_blocks, 1)

    def test_04_no_post_prefix_payload_access(self):
        request = synthetic_request([
            Event(0, 0, 0, frozenset({0}), frozenset(), frozenset()),
            Event(1, 1, 0, frozenset({0}), frozenset(), frozenset()),
            GuardedExcludedEvent(),
        ])
        self.assertEqual(compute_prefix_counts(request, 2).included_events, 2)

    def test_05_first_touch_accounting(self):
        request = synthetic_request([
            Event(0, 0, 0, frozenset({0}), frozenset(), frozenset()),
            Event(1, 1, 0, frozenset({0}), frozenset(), frozenset()),
        ])
        counts = compute_prefix_counts(request, 2)
        self.assertEqual(counts.prefix_first_touch_h2d_blocks, 1)

    def test_06_repeated_demand_accounting(self):
        request = synthetic_request([
            Event(0, 0, 0, frozenset({0}), frozenset(), frozenset()),
            Event(1, 1, 0, frozenset({0}), frozenset(), frozenset()),
        ])
        counts = compute_prefix_counts(request, 2)
        self.assertEqual(counts.reuse_opportunities, 1)
        self.assertEqual(counts.reuse_hits, 1)
        self.assertEqual(counts.prefix_lru_h2d_blocks, 1)

    def test_07_generated_write_exclusion(self):
        request = synthetic_request([
            Event(0, 0, 0, frozenset({0}), frozenset({0}), frozenset({0})),
            Event(1, 1, 0, frozenset({0}), frozenset(), frozenset()),
        ])
        counts = compute_prefix_counts(request, 2)
        self.assertEqual(counts.prefix_lru_h2d_blocks, 0)
        self.assertEqual(counts.prefix_first_touch_h2d_blocks, 0)
        self.assertEqual(counts.write_references, 1)

    def test_08_prefix_refetch_pressure_formula(self):
        request = synthetic_request([
            Event(0, 0, 0, frozenset({0}), frozenset(), frozenset()),
            Event(1, 1, 0, frozenset({1}), frozenset(), frozenset()),
            Event(2, 2, 0, frozenset({0}), frozenset(), frozenset()),
        ], capacity=1)
        row = build_feature_row(request, 3)
        self.assertEqual(row["prefix_lru_h2d_blocks"], 3)
        self.assertEqual(row["prefix_first_touch_h2d_blocks"], 2)
        self.assertAlmostEqual(row["prefix_refetch_pressure"], 1 / 3)

    def test_09_request_identity_grouping_across_context_variants(self):
        manifest = fold_manifest(self.records)
        folds = {}
        for row in manifest:
            folds.setdefault(row["pool_id"], set()).add(row["fold_id"])
        self.assertEqual(len(folds), 30)
        self.assertTrue(all(len(values) == 1 for values in folds.values()))
        qasper10 = [row for row in manifest if row["pool_id"] == "qasper_10"]
        self.assertEqual({row["suite_id"] for row in qasper10}, {"A1", "A2", "A3", "B1", "B2"})

    def test_10_no_train_test_source_id_leakage(self):
        rows = [dict(row) for row in self.features if row["prefix_horizon"] == "32"]
        for train, test, _ in grouped_cv_splits(rows):
            assert_no_group_leakage(rows, train, test)
        for suite in ("A1", "A2", "A3", "B1", "B2"):
            for train, test, _ in grouped_leave_one_suite_out_splits(rows, suite):
                assert_no_group_leakage(rows, train, test)
        for train, test, _ in cross_model_splits(rows):
            assert_no_group_leakage(rows, train, test)

    def test_11_context_only_baseline(self):
        rows = [
            {"context_tokens": value, "fold_id": index, "pool_id": f"qasper_{10+index}"}
            for index, value in enumerate((1024, 2048, 4096, 1024, 2048))
        ]
        y = np.asarray((0.01, 0.05, 0.10, 0.012, 0.052))
        predicted, regimes, metadata = fit_predict_split(rows, y, "context_only", np.asarray((0, 1, 2, 3)), np.asarray((4,)))
        self.assertTrue(np.isfinite(predicted).all())
        self.assertIn(int(regimes[0]), (0, 1, 2))
        self.assertEqual(metadata["features"], ["context_tokens"])

    def test_12_one_feature_threshold_model(self):
        model = ScalarThresholdModel().fit([0.0, 0.01, 0.02, 0.08, 0.1], [0, 0, 1, 2, 2])
        self.assertEqual(model.predict([0.0, 0.02, 0.1]).tolist(), [0, 1, 2])

    def test_13_feature_module_has_no_future_label_access(self):
        source = (HERE / "build_prefix_features.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        imports = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        imports |= {node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertFalse({"regime_models", "run_experiment", "replacement_replay", "compulsory_floor"} & imports)
        for forbidden in ("full_belady_reduction", "full_horizon_targets", "curve_lookup", "replay_belady"):
            self.assertNotIn(forbidden, source)

    def test_14_regime_boundary_values(self):
        self.assertEqual(target_regimes([0.019999, 0.02, 0.079999, 0.08]).tolist(), [0, 1, 1, 2])

    def test_15_deterministic_folds(self):
        first = fold_manifest(self.records)
        second = fold_manifest(self.records)
        self.assertEqual(first, second)
        mapping = {row["pool_id"]: row["fold_id"] for row in first}
        self.assertEqual(mapping["qasper_10"], 0)
        self.assertEqual(mapping["qasper_19"], 4)

    def test_16_deterministic_grouped_bootstrap(self):
        args = ([0.01, 0.05, 0.1], [0.02, 0.04, 0.09], [1, 1, 2], ["a", "b", "c"], "test")
        first = grouped_bootstrap_intervals(*args, resamples=200)
        second = grouped_bootstrap_intervals(*args, resamples=200)
        self.assertEqual(first, second)

    def test_17_checkpoint_resume_metadata(self):
        impl = implementation_hash()
        self.assertEqual(len(self.records), 84)
        for record in self.records:
            expected = checkpoint_metadata("request_replay_and_prefix", record, impl)
            self.assertTrue(checkpoint_valid(checkpoint_path(record), expected), f"{record.suite_id}/{record.request_id}")

    def test_18_inherited_experiment5a_tests(self):
        result = subprocess.run(
            [sys.executable, str(EXPERIMENT5A / "deterministic_tests.py")],
            cwd=EXPERIMENT5A.parents[1],
            text=True,
            capture_output=True,
            timeout=180,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Ran 13 tests", result.stderr)

    def test_19_feature_population_and_causal_flags(self):
        self.assertEqual(len(self.features), 84 * 4)
        self.assertEqual({int(row["prefix_horizon"]) for row in self.features}, {8, 16, 32, 64})
        self.assertEqual({row["uses_future_information"] for row in self.features}, {"False"})

    def test_20_frozen_verdict_recomputes(self):
        decision = json.loads((RESULTS / "decision.json").read_text(encoding="utf-8"))
        self.assertEqual(decision["research_verdict"], "GO_CAL_NARROW_DESCRIPTIVE_CHARACTERIZATION")
        self.assertTrue(decision["adds_some_value_over_context"])
        self.assertFalse(decision["go_gates"]["each_model_spearman_ge_0_60"])

    def test_21_svg_outputs_are_well_formed(self):
        for name in ("pressure_headroom_scatter.svg", "horizon_sensitivity.svg", "regime_confusion.svg"):
            root = ET.parse(RESULTS / name).getroot()
            self.assertTrue(root.tag.endswith("svg"), name)

    def test_22_conditional_positioning_without_paper_draft(self):
        self.assertTrue((RESULTS / "paper_positioning.md").is_file())
        self.assertTrue((RESULTS / "cal_evidence_plan.md").is_file())
        self.assertFalse((RESULTS / "paper_draft.md").exists())
        self.assertEqual((RESULTS / "validation_failures.jsonl").read_bytes(), b"")


if __name__ == "__main__":
    unittest.main(verbosity=2)
