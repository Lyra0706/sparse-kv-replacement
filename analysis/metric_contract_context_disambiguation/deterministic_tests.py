"""Deterministic acceptance tests for the CPU-only Experiment 5A audit."""

from __future__ import annotations

import csv
import hashlib
import json
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
BLOCK_BYTES = 4096


def read_csv(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def by_key(rows: list[dict[str, str]], *fields: str) -> dict[tuple[str, ...], dict[str, str]]:
    return {tuple(row[field] for field in fields): row for row in rows}


class Experiment5AAcceptanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.plan_bytes = (HERE / "audit_plan.json").read_bytes()
        cls.plan = json.loads(cls.plan_bytes)
        cls.context = read_csv("context_headroom_scaling.csv")
        cls.context_by_suite = {row["suite_id"]: row for row in cls.context}
        cls.oracle = read_csv("oracle_dominance_audit.csv")
        cls.provenance = read_csv("figure_value_provenance.csv")
        cls.workloads = read_csv("per_workload_robustness.csv")
        cls.requests = read_csv("per_request_robustness.csv")
        cls.verdict = json.loads((RESULTS / "verdict_audit.json").read_text(encoding="utf-8"))

    def test_01_plan_hash_and_cpu_contract(self) -> None:
        recorded = (HERE / "audit_plan.sha256").read_text(encoding="utf-8").split()[0]
        self.assertEqual(hashlib.sha256(self.plan_bytes).hexdigest(), recorded)
        self.assertTrue(self.plan["cpu_only"])
        self.assertFalse(self.plan["collect_or_regenerate_gpu_traces"])
        self.assertEqual(self.plan["traffic_allowances"], [0.0, 0.01, 0.02, 0.05])
        self.assertEqual(self.plan["bootstrap"], {"resamples": 10000, "base_seed": 55001, "unit": "request"})

    def test_02_all_frozen_inputs_unchanged(self) -> None:
        self.assertEqual(len(self.plan["inputs"]), 23)
        for item in self.plan["inputs"]:
            path = ROOT / item["path"]
            self.assertTrue(path.is_file(), item["path"])
            payload = path.read_bytes()
            self.assertEqual(len(payload), item["bytes"], item["path"])
            self.assertEqual(hashlib.sha256(payload).hexdigest(), item["sha256"], item["path"])

    def test_03_artifact_location_audit_finds_real_experiment5(self) -> None:
        locations = read_csv("artifact_locations.csv")
        paths = {row["repository_path"] for row in locations}
        required = {
            "analysis/placement_headroom_consolidation/experiment_plan.json",
            "analysis/placement_headroom_consolidation/run_experiment.py",
            "analysis/placement_headroom_consolidation/results/headroom_ladder.csv",
            "analysis/placement_headroom_consolidation/results/decision.json",
            "analysis/placement_headroom_consolidation/results/go_no_go_decision.md",
        }
        self.assertTrue(required.issubset(paths))

    def test_04_requested_figure_values_have_exact_provenance(self) -> None:
        self.assertEqual(len(self.provenance), 18)
        points = by_key(self.provenance, "figure", "suite", "point")
        expected = {
            ("original_mixed_matched_traffic_panel", "A3", "TunedUniform"): (120960, 165315),
            ("original_mixed_matched_traffic_panel", "A3", "OfflineCapacityOracleLRU"): (99270, 165305),
            ("original_mixed_matched_traffic_panel", "A3", "FullLayerProfile"): (104760, 167599),
            ("original_mixed_matched_traffic_panel", "A3", "FourBand"): (117180, 168086),
            ("original_mixed_matched_traffic_panel", "B1", "TunedUniform"): (108000, 95176),
            ("original_mixed_matched_traffic_panel", "B1", "OfflineCapacityOracleLRU"): (89055, 95176),
            ("original_mixed_matched_traffic_panel", "B1", "FullLayerProfile"): (88425, 98596),
            ("original_mixed_matched_traffic_panel", "B1", "FourBand"): (100800, 96543),
        }
        for key, (slots, traffic) in expected.items():
            row = points[key]
            self.assertEqual(int(row["hbm_slots"]), slots, key)
            self.assertEqual(int(row["h2d_blocks"]), traffic, key)
            self.assertEqual(int(row["hbm_bytes"]), slots * BLOCK_BYTES, key)
            self.assertEqual(int(row["h2d_bytes"]), traffic * BLOCK_BYTES, key)
            self.assertTrue(row["source_artifact"])
            self.assertTrue(row["source_row_key"])

    def test_05_same_target_oracle_dominance(self) -> None:
        applicable = [row for row in self.oracle if row["dominance_applicable"] == "True"]
        self.assertTrue(applicable)
        for row in applicable:
            self.assertEqual(row["feasible_for_target"], "True")
            self.assertEqual(row["same_capacity_grid"], "True")
            self.assertEqual(row["oracle_dominance_pass"], "True")
            self.assertLessEqual(int(row["oracle_slots"]), int(row["hbm_slots"]))
        oracle_rows = [row for row in self.oracle if row["mechanism"] == "OfflineCapacityOracleLRU"]
        got = {
            (row["suite_id"], float(row["traffic_allowance"])): (int(row["hbm_slots"]), int(row["h2d_blocks"]))
            for row in oracle_rows
        }
        expected = {
            ("A3", 0.0): (99270, 165305),
            ("A3", 0.01): (98235, 166967),
            ("A3", 0.02): (97272, 168614),
            ("A3", 0.05): (94671, 173571),
            ("B1", 0.0): (89055, 95176),
            ("B1", 0.01): (86445, 96127),
            ("B1", 0.02): (84250, 97077),
            ("B1", 0.05): (79315, 99934),
        }
        self.assertEqual(got, expected)

    def test_06_original_b1_full_bar_is_not_same_target_at_two_percent(self) -> None:
        rows = [row for row in self.oracle if row["original_displayed_b1_full_2pct"] == "True"]
        self.assertEqual(len(rows), 4)
        feasibility = {float(row["traffic_allowance"]): row["feasible_for_target"] for row in rows}
        self.assertEqual(feasibility, {0.0: "False", 0.01: "False", 0.02: "False", 0.05: "True"})
        for row in rows:
            self.assertEqual((int(row["hbm_slots"]), int(row["h2d_blocks"])), (88425, 98596))

    def test_07_fixed_uniform2k_context_ladder_exact_totals(self) -> None:
        self.assertEqual(set(self.context_by_suite), {"A1", "A2", "A3", "B1", "B2"})
        expected = {
            "A1": (43294, 43161, 43161, 43200, 43294, 43161),
            "A2": (60618, 56855, 57312, 58170, 60618, 56753),
            "A3": (165315, 139832, 145505, 149728, 162966, 137758),
            "B1": (95176, 92128, 92170, 93508, 95197, 92078),
            "B2": (67196, 61368, 61845, 62803, 65947, 61241),
        }
        fields = (
            "lru_h2d_blocks",
            "belady_h2d_blocks",
            "capacity_oracle_h2d_blocks",
            "full_layer_h2d_blocks",
            "four_band_h2d_blocks",
            "first_touch_demand_blocks",
        )
        for suite, values in expected.items():
            row = self.context_by_suite[suite]
            self.assertEqual(tuple(int(row[field]) for field in fields), values)
            self.assertEqual(int(row["uniform2_hbm_bytes"]), int(row["uniform2_hbm_slots"]) * BLOCK_BYTES)

    def test_08_context_and_model_effects_are_separated(self) -> None:
        rows = by_key(read_csv("model_context_interaction.csv"), "comparison", "metric")
        self.assertGreater(float(rows[("A1_to_A2", "removable_fraction")]["right_minus_left"]), 0)
        self.assertGreater(float(rows[("A2_to_A3", "removable_fraction")]["right_minus_left"]), 0)
        self.assertGreater(float(rows[("B1_to_B2", "removable_fraction")]["right_minus_left"]), 0)
        self.assertLess(float(rows[("A2_vs_B1_at_2K", "removable_fraction")]["right_minus_left"]), 0)
        self.assertLess(float(rows[("A3_vs_B2_at_4K", "removable_fraction")]["right_minus_left"]), 0)

    def test_09_causality_and_heldout_flags(self) -> None:
        for row in self.context:
            self.assertEqual(row["uses_future_information_belady"], "True")
            self.assertEqual(row["uses_future_information_capacity_oracle"], "True")
            self.assertEqual(row["heldout_data_affected_static_assignment"], "False")
        deployable = [row for row in self.provenance if row["point"] in {"FullLayerProfile", "FourBand"}]
        for row in deployable:
            self.assertEqual(row["uses_future_information"], "False")
            self.assertEqual(row["heldout_data_affected_assignment"], "no")

    def test_10_robustness_populations_and_bootstrap_contract(self) -> None:
        self.assertEqual(len(self.requests), (30 + 15 + 9) * 4)
        self.assertEqual(len(self.workloads), 3 * 3 * 4)
        self.assertEqual({row["suite_id"] for row in self.workloads}, {"A3", "B1", "B2"})
        self.assertEqual({row["dataset"] for row in self.workloads}, {"qasper", "hotpotqa", "gov_report"})
        for row in self.workloads:
            self.assertEqual(row["bootstrap_resamples"], "10000")
            self.assertEqual(row["bootstrap_seed_base"], "55001")
            self.assertEqual(row["statistical_unit"], "request")

    def test_11_corrected_verdict_and_recommendation(self) -> None:
        self.assertEqual(self.verdict["audit_verdict"], "CONSISTENT_DIFFERENT_CONSTRAINTS")
        self.assertEqual(self.verdict["original_experiment5_verdict"], "INCONCLUSIVE_CHARACTERIZATION")
        self.assertEqual(self.verdict["corrected_metric_contract_verdict"], "INCONCLUSIVE_CHARACTERIZATION")
        self.assertTrue(self.verdict["verdicts_agree"])
        self.assertFalse(self.verdict["four_page_cal_supported"])
        self.assertEqual(self.verdict["recommendation"], "CAL_CLAIM_REQUIRES_NARROWER_POSITIONING")

    def test_12_svg_figures_are_well_formed_and_separate_contracts(self) -> None:
        for name in ("context_headroom_figure.svg", "traffic_allowance_figure.svg"):
            root = ET.parse(RESULTS / name).getroot()
            self.assertTrue(root.tag.endswith("svg"), name)
        fixed = read_csv("fixed_hbm_figure_data.csv")
        self.assertTrue(fixed)
        for suite in {row["suite_id"] for row in fixed}:
            comparable = [row for row in fixed if row["suite_id"] == suite and row["hbm_slots"]]
            self.assertEqual(len({row["hbm_slots"] for row in comparable}), 1, suite)
        allowance = read_csv("traffic_allowance_figure_data.csv")
        self.assertTrue(allowance)
        self.assertEqual({float(row["traffic_allowance"]) for row in allowance}, {0.0, 0.01, 0.02, 0.05})

    def test_13_no_recorded_validation_failures(self) -> None:
        self.assertEqual((RESULTS / "validation_failures.jsonl").read_bytes(), b"")


if __name__ == "__main__":
    unittest.main(verbosity=2)
