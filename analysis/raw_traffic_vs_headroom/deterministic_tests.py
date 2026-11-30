"""Deterministic contract tests for Experiment 6C."""

from __future__ import annotations

import json
import math
import unittest

from load_frozen_inputs import (
    HERE,
    REPO,
    load_frozen_variants,
    load_plan,
    plan_hash,
    reproduce_aggregates,
    sha256_file,
    verify_plan_seal,
    verify_protected_inputs,
)
from normalize_traffic import (
    belady_headroom,
    bytes_per_generated_token,
    bytes_per_sparse_event,
    removable_fraction,
)
from pair_search import (
    deterministic_highlight,
    enumerate_eligible_pairs,
    fixed_context_pairs,
    is_within_tolerance,
    pair_tier,
    same_workload_pairs,
    symmetric_relative_difference,
)
from run_experiment import _valid_checkpoint
from statistical_analysis import assign_quintile, grouped_bootstrap_ci, quintile_boundaries


def synthetic_variant(
    variant_id: str,
    source: str,
    traffic: float,
    headroom: float,
    *,
    model: str = "SmolLM2-135M",
    context: int = 2048,
    suite: str = "A2",
    workload: str = "Qasper",
) -> dict[str, object]:
    lru = 1000
    belady = int(round(lru * (1 - headroom)))
    return {
        "variant_id": variant_id,
        "public_source_id": source,
        "h2d_bytes_per_generated_token": traffic,
        "belady_headroom": headroom,
        "removable_fraction": min(1.0, headroom + 0.01),
        "model": model,
        "context_tokens": context,
        "suite_id": suite,
        "workload_display": workload,
        "block_bytes": 4096,
        "lru_h2d_blocks": lru,
        "belady_h2d_blocks": belady,
        "demand_floor_h2d_blocks": max(0, belady - 10),
    }


class Experiment6CDeterministicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan = load_plan()
        cls.variants = load_frozen_variants()
        cls.aggregates = {row["suite_id"]: {} for row in reproduce_aggregates(cls.variants)}
        for row in reproduce_aggregates(cls.variants):
            cls.aggregates[row["suite_id"]][row["metric"]] = row["actual"]

    def test_01_protected_input_checksum_verification(self) -> None:
        self.assertTrue(all(row["status"] == "PASS" for row in verify_plan_seal()))
        for entry in self.plan["inputs"]:
            self.assertEqual(sha256_file(REPO / entry["path"]), entry["sha256"])

    def test_02_a1_aggregate_reproduction(self) -> None:
        self.assertEqual(self.aggregates["A1"], {"lru_h2d_blocks": 43294, "belady_h2d_blocks": 43161, "demand_floor_h2d_blocks": 43161})

    def test_03_a2_aggregate_reproduction(self) -> None:
        self.assertEqual(self.aggregates["A2"], {"lru_h2d_blocks": 60618, "belady_h2d_blocks": 56855, "demand_floor_h2d_blocks": 56753})

    def test_04_a3_aggregate_reproduction(self) -> None:
        self.assertEqual(self.aggregates["A3"], {"lru_h2d_blocks": 165315, "belady_h2d_blocks": 139832, "demand_floor_h2d_blocks": 137758})

    def test_05_b1_aggregate_reproduction(self) -> None:
        self.assertEqual(self.aggregates["B1"], {"lru_h2d_blocks": 95176, "belady_h2d_blocks": 92128, "demand_floor_h2d_blocks": 92078})

    def test_06_b2_aggregate_reproduction(self) -> None:
        self.assertEqual(self.aggregates["B2"], {"lru_h2d_blocks": 67196, "belady_h2d_blocks": 61368, "demand_floor_h2d_blocks": 61241})

    def test_07_bytes_per_token_normalization(self) -> None:
        self.assertEqual(bytes_per_generated_token(128, 4096, 128), 4096.0)

    def test_08_bytes_per_sparse_event_normalization(self) -> None:
        self.assertEqual(bytes_per_sparse_event(100, 4096, 25), 16384.0)

    def test_09_belady_headroom_formula(self) -> None:
        self.assertAlmostEqual(belady_headroom(100, 80), 0.2)

    def test_10_removable_fraction_formula(self) -> None:
        self.assertAlmostEqual(removable_fraction(100, 75), 0.25)

    def test_11_source_grouping(self) -> None:
        source_counts: dict[str, int] = {}
        for row in self.variants:
            source_counts[row.public_source_id] = source_counts.get(row.public_source_id, 0) + 1
        self.assertLess(len(source_counts), len(self.variants))
        self.assertGreater(max(source_counts.values()), 1)

    def test_12_tier1_eligibility(self) -> None:
        a = synthetic_variant("a", "s1", 100, 0.1)
        b = synthetic_variant("b", "s2", 101, 0.2)
        self.assertEqual(pair_tier(a, b), 1)

    def test_13_tier2_eligibility(self) -> None:
        a = synthetic_variant("a", "s1", 100, 0.1, context=1024)
        b = synthetic_variant("b", "s2", 101, 0.2, context=4096)
        self.assertEqual(pair_tier(a, b), 2)

    def test_14_tier3_eligibility(self) -> None:
        a = synthetic_variant("a", "s1", 100, 0.1)
        b = synthetic_variant("b", "s2", 101, 0.2, model="SmolLM2-360M-Instruct", suite="B1")
        self.assertEqual(pair_tier(a, b), 3)

    def test_15_five_percent_symmetric_boundary(self) -> None:
        a = 100.0
        b = a * (2.0 + 0.05) / (2.0 - 0.05)
        self.assertAlmostEqual(symmetric_relative_difference(a, b), 0.05)
        self.assertTrue(is_within_tolerance(a, b, 0.05))

    def test_16_ten_percent_boundary(self) -> None:
        a = 100.0
        b = a * (2.0 + 0.10) / (2.0 - 0.10)
        self.assertAlmostEqual(symmetric_relative_difference(a, b), 0.10)
        self.assertTrue(is_within_tolerance(a, b, 0.10))

    def test_17_reject_above_ten_percent(self) -> None:
        self.assertFalse(is_within_tolerance(100.0, 112.0, 0.10))

    def test_18_no_self_pair(self) -> None:
        rows = [synthetic_variant("a", "same", 100, 0.1), synthetic_variant("b", "same", 101, 0.2)]
        self.assertEqual(enumerate_eligible_pairs(rows), [])

    def test_19_no_duplicate_unordered_pair(self) -> None:
        rows = [synthetic_variant("a", "s1", 100, 0.1), synthetic_variant("b", "s2", 101, 0.2), synthetic_variant("c", "s3", 102, 0.3)]
        pairs = enumerate_eligible_pairs(rows)
        ids = [row["analysis_pair_id"] for row in pairs]
        self.assertEqual(len(ids), len(set(ids)))

    def test_20_retain_all_eligible_pairs(self) -> None:
        rows = [synthetic_variant("a", "s1", 100, 0.1), synthetic_variant("b", "s2", 101, 0.2), synthetic_variant("c", "s3", 102, 0.3)]
        pairs = enumerate_eligible_pairs(rows)
        self.assertEqual(len(pairs), 6)  # three unordered pairs in both nested tolerances

    def test_21_deterministic_highlighted_pair(self) -> None:
        rows = [synthetic_variant("a", "s1", 100, 0.1), synthetic_variant("b", "s2", 101, 0.4), synthetic_variant("c", "s3", 102, 0.2)]
        chosen = deterministic_highlight(enumerate_eligible_pairs(rows))
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["tolerance"], 0.05)
        self.assertEqual({chosen["variant_id_a"], chosen["variant_id_b"]}, {"a", "b"})

    def test_22_quintile_determinism(self) -> None:
        rows = [{"h2d_bytes_per_generated_token": float(value)} for value in range(1, 11)]
        first = quintile_boundaries(rows)
        second = quintile_boundaries(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertEqual(assign_quintile(first[0], first), 1)

    def test_23_same_workload_filtering(self) -> None:
        rows = [synthetic_variant("a", "s1", 100, 0.1, workload="Qasper"), synthetic_variant("b", "s2", 101, 0.2, workload="Qasper"), synthetic_variant("c", "s3", 102, 0.3, workload="HotpotQA")]
        pairs = enumerate_eligible_pairs(rows)
        self.assertTrue(all(row["workload_a"] == row["workload_b"] == "Qasper" for row in same_workload_pairs(pairs, "Qasper")))

    def test_24_fixed_context_filtering(self) -> None:
        rows = [synthetic_variant("a", "s1", 100, 0.1, suite="A2"), synthetic_variant("b", "s2", 101, 0.2, suite="A2"), synthetic_variant("c", "s3", 102, 0.3, suite="A3", context=4096)]
        pairs = enumerate_eligible_pairs(rows)
        self.assertTrue(all(row["suite_a"] == row["suite_b"] == "A2" for row in fixed_context_pairs(pairs, "A2")))

    def test_25_grouped_bootstrap_determinism(self) -> None:
        rows = [
            {"public_source_id": "s1", "x": 1.0, "y": 1.0},
            {"public_source_id": "s1", "x": 2.0, "y": 2.0},
            {"public_source_id": "s2", "x": 3.0, "y": 3.5},
            {"public_source_id": "s3", "x": 4.0, "y": 3.8},
        ]
        a = grouped_bootstrap_ci(rows, "x", "y", "pearson", resamples=200, analysis_key="test")
        b = grouped_bootstrap_ci(rows, "x", "y", "pearson", resamples=200, analysis_key="test")
        self.assertEqual(a, b)

    def test_26_checkpoint_resume(self) -> None:
        integrity = json.loads((HERE / "checkpoints" / "integrity.json").read_text(encoding="utf-8"))
        fingerprint = integrity["input_fingerprint"]
        self.assertTrue(_valid_checkpoint("integrity", fingerprint))
        self.assertTrue(_valid_checkpoint("reproduce", fingerprint))
        self.assertTrue(_valid_checkpoint("analyze", fingerprint))

    def test_27_protected_prior_artifacts_unchanged(self) -> None:
        result = verify_protected_inputs()
        self.assertEqual(result["status"], "PASS - UNCHANGED")
        self.assertEqual(result["added"], [])
        self.assertEqual(result["missing"], [])
        self.assertEqual(result["changed"], [])

    def test_28_all_integer_traffic_values(self) -> None:
        for row in self.variants:
            self.assertIsInstance(row.lru_h2d_blocks, int)
            self.assertIsInstance(row.belady_h2d_blocks, int)
            self.assertIsInstance(row.demand_floor_h2d_blocks, int)

    def test_29_frozen_plan_hash(self) -> None:
        expected = next(line.split()[0] for line in (HERE / "experiment_plan.sha256").read_text(encoding="utf-8").splitlines() if line.endswith("experiment_plan.json"))
        self.assertEqual(plan_hash(), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)

