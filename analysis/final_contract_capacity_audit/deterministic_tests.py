"""Deterministic validation suite for Experiment 7 (35 required checks)."""

from __future__ import annotations

import inspect
import json
import traceback
import unittest
from fractions import Fraction

from audit_protected_inputs import MANIFEST, MANIFEST_HASH, sha256_file, verify_manifest
from belady_exactness import event, exhaustive_belady_h2d, run_exactness
from capacity_sweep import policy_checkpoint_path, replay_one_request
from common import HERE, RATIOS, RESULTS, Event, capacity_for, checkpoint_valid, read_csv
from page_lifecycle import replay_belady_layer, replay_floor_layer, replay_lru_layer
from source_disjoint_matching import exact_lex_matching, exhaustive_matching, validate_exact_matching


NAMES = tuple(f"block_{index:02d}" for index in range(16))
BASELINES = {
    "A1": (43294, 43161, 43161),
    "A2": (60618, 56855, 56753),
    "A3": (165315, 139832, 137758),
    "B1": (95176, 92128, 92078),
    "B2": (67196, 61368, 61241),
}


def _event(index: int, demand=(), writes=(), births=()) -> Event:
    return Event(index, index, 0, frozenset(demand), frozenset(writes), frozenset(births))


def _baseline(suite: str) -> tuple[int, int, int]:
    payload = json.loads((RESULTS / "input_reproduction.json").read_text(encoding="utf-8"))
    row = next(row for row in payload["checks"] if row["suite_id"] == suite)
    actual = row["actual"]
    return actual["lru"], actual["belady"], actual["demand_only_first_fetch_floor"]


class Experiment7DeterministicTests(unittest.TestCase):
    def test_01_protected_input_checksums(self) -> None:
        expected = MANIFEST_HASH.read_text(encoding="utf-8").split()[0]
        self.assertEqual(sha256_file(MANIFEST), expected)
        self.assertTrue(all(row["status"] == "PASS" for row in read_csv(MANIFEST)))

    def test_02_a1_aggregate_reproduction(self) -> None:
        self.assertEqual(_baseline("A1"), BASELINES["A1"])

    def test_03_a2_aggregate_reproduction(self) -> None:
        self.assertEqual(_baseline("A2"), BASELINES["A2"])

    def test_04_a3_aggregate_reproduction(self) -> None:
        self.assertEqual(_baseline("A3"), BASELINES["A3"])

    def test_05_b1_aggregate_reproduction(self) -> None:
        self.assertEqual(_baseline("B1"), BASELINES["B1"])

    def test_06_b2_aggregate_reproduction(self) -> None:
        self.assertEqual(_baseline("B2"), BASELINES["B2"])

    def test_07_initial_residency_classification(self) -> None:
        rows = read_csv(RESULTS / "initial_residency_contract.csv")
        self.assertGreater(len(rows), 0)
        self.assertEqual({row["decode_start_residency"] for row in rows}, {"HOST_ONLY", "NOT_YET_BORN"})
        self.assertNotIn("UNKNOWN", {row["decode_start_residency"] for row in rows})

    def test_08_host_only_prefill_first_fetch(self) -> None:
        events = [_event(0, demand=(0,))]
        self.assertEqual([replay_lru_layer(events, 1, NAMES).h2d_blocks,
                          replay_belady_layer(events, 1, NAMES).h2d_blocks,
                          replay_floor_layer(events, NAMES).h2d_blocks], [1, 1, 1])

    def test_09_initially_resident_first_selection(self) -> None:
        events = [_event(0, demand=(0,))]
        self.assertEqual([replay_lru_layer(events, 1, NAMES, initial_resident=(0,)).h2d_blocks,
                          replay_belady_layer(events, 1, NAMES, initial_resident=(0,)).h2d_blocks,
                          replay_floor_layer(events, NAMES, initial_resident=(0,)).h2d_blocks], [0, 0, 0])

    def test_10_decode_born_retained_first_selection(self) -> None:
        events = [_event(0, writes=(1,), births=(1,)), _event(1, demand=(1,))]
        self.assertEqual(replay_lru_layer(events, 1, NAMES).h2d_blocks, 0)
        self.assertEqual(replay_floor_layer(events, NAMES).h2d_blocks, 0)

    def test_11_decode_born_evicted_before_first_selection(self) -> None:
        events = [_event(0, writes=(1,), births=(1,)), _event(1, writes=(2,), births=(2,)), _event(2, demand=(1,))]
        finite = replay_lru_layer(events, 1, NAMES)
        self.assertEqual(finite.h2d_blocks, 1)
        self.assertEqual(finite.decode_born_pre_first_selection_refetches, 1)
        self.assertEqual(replay_floor_layer(events, NAMES).h2d_blocks, 0)

    def test_12_repeated_demand_refetch(self) -> None:
        events = [_event(0, demand=(0,)), _event(1, demand=(1,)), _event(2, demand=(0,))]
        self.assertEqual(replay_lru_layer(events, 1, NAMES).h2d_blocks, 3)
        self.assertEqual(replay_floor_layer(events, NAMES).h2d_blocks, 2)

    def test_13_partial_page_update(self) -> None:
        events = [_event(0, demand=(1,), writes=(1,), births=(1,)), _event(1, demand=(1,), writes=(1,))]
        result = replay_lru_layer(events, 1, NAMES)
        self.assertEqual((result.h2d_blocks, result.partial_page_updates), (0, 1))

    def test_14_new_page_birth(self) -> None:
        events = [_event(0, demand=(0,)), _event(1, demand=(1,), writes=(1,), births=(1,))]
        result = replay_lru_layer(events, 1, NAMES)
        self.assertEqual((result.generated_birth_h2d, result.evictions, result.occupancy_peak), (0, 1, 1))

    def test_15_current_event_birth_ordering(self) -> None:
        events = [_event(0, demand=(1,), writes=(1,), births=(1,))]
        self.assertEqual(replay_lru_layer(events, 1, NAMES).h2d_blocks, 0)
        self.assertEqual(replay_belady_layer(events, 1, NAMES).h2d_blocks, 0)

    def test_16_zero_generated_birth_h2d(self) -> None:
        rows = read_csv(RESULTS / "per_request_capacity_sweep.csv")
        self.assertEqual(sum(int(row["generated_birth_h2d"]) for row in rows), 0)

    def test_17_zero_decode_origin_floor_h2d(self) -> None:
        rows = read_csv(RESULTS / "per_request_origin_accounting.csv")
        self.assertEqual(sum(int(row["h2d_blocks"]) for row in rows if row["policy"] == "demand_only_first_fetch_floor" and row["origin"] == "DECODE_ORIGIN"), 0)

    def test_18_zero_unknown_page_origin(self) -> None:
        rows = read_csv(RESULTS / "per_request_origin_accounting.csv")
        self.assertEqual(sum(int(row["h2d_blocks"]) for row in rows if row["origin"] == "UNKNOWN"), 0)

    def test_19_floor_starts_from_matched_initial_state(self) -> None:
        events = [_event(0, demand=(0,)), _event(1, demand=(1,))]
        initial = (0,)
        self.assertEqual(replay_lru_layer(events, 1, NAMES, initial_resident=initial).h2d_blocks, 1)
        self.assertEqual(replay_floor_layer(events, NAMES, initial_resident=initial).h2d_blocks, 1)

    def test_20_finite_lru_capacity(self) -> None:
        for row in read_csv(RESULTS / "per_request_capacity_sweep.csv"):
            self.assertLessEqual(int(row["lru_cache_occupancy_peak"]), int(row["capacity_slots"]))

    def test_21_event_atomic_hit_miss_classification(self) -> None:
        events = [_event(0, demand=(0, 1))]
        result = replay_lru_layer(events, 2, NAMES, initial_resident=(0,))
        self.assertEqual((result.demand_hits, result.demand_misses, result.h2d_blocks), (1, 1, 1))

    def test_22_exact_small_trace_belady(self) -> None:
        events = [event(0, (0, 1)), event(1, (2,)), event(2, (0,)), event(3, (1,))]
        self.assertEqual(exhaustive_belady_h2d(events, 2), 3)

    def test_23_scalable_belady_vs_exhaustive_oracle(self) -> None:
        result = run_exactness()
        self.assertEqual((result["status"], result["failures"]), ("PASS", 0))

    def test_24_capacity_mapping(self) -> None:
        self.assertEqual([capacity_for("A1", ratio) for ratio in RATIOS], [72, 108, 144, 216, 288])
        self.assertEqual([capacity_for("B1", ratio) for ratio in RATIOS], [120, 180, 240, 360, 480])

    def test_25_no_future_observed_k_peak(self) -> None:
        rows = read_csv(RESULTS / "per_request_capacity_sweep.csv")
        self.assertEqual({row["capacity_uses_future_k_peak"] for row in rows}, {"False"})

    def test_26_paired_capacity_contrast(self) -> None:
        rows = read_csv(RESULTS / "paired_capacity_contrasts.csv")
        self.assertEqual(len(rows), 84 * 6)
        self.assertEqual({(float(row["capacity_ratio_before"]), float(row["capacity_ratio_after"])) for row in rows}, {(1, 1.5), (1.5, 2), (2, 3), (3, 4), (1, 2), (2, 4)})

    def test_27_traffic_weighted_aggregation(self) -> None:
        members = [row for row in read_csv(RESULTS / "per_request_capacity_sweep.csv") if row["suite_id"] == "A2" and float(row["capacity_ratio"]) == 2]
        expected = (sum(int(row["lru_h2d_blocks"]) for row in members) - sum(int(row["belady_h2d_blocks"]) for row in members)) / sum(int(row["lru_h2d_blocks"]) for row in members)
        actual = next(row for row in read_csv(RESULTS / "weighted_vs_macro.csv") if row["suite_id"] == "A2" and float(row["capacity_ratio"]) == 2)
        self.assertAlmostEqual(float(actual["headroom_weighted"]), expected, places=15)

    def test_28_macro_aggregation(self) -> None:
        members = [row for row in read_csv(RESULTS / "per_request_capacity_sweep.csv") if row["suite_id"] == "A2" and float(row["capacity_ratio"]) == 2]
        expected = sum(float(row["belady_headroom"]) for row in members) / len(members)
        actual = next(row for row in read_csv(RESULTS / "weighted_vs_macro.csv") if row["suite_id"] == "A2" and float(row["capacity_ratio"]) == 2)
        self.assertAlmostEqual(float(actual["headroom_macro"]), expected, places=15)

    def test_29_grouped_bootstrap(self) -> None:
        rows = read_csv(RESULTS / "headroom_aggregate_ci.csv")
        self.assertEqual({row["bootstrap_seed"] for row in rows}, {"77007"})
        self.assertTrue(all(int(row["source_groups"]) <= int(row["requests"]) for row in rows))
        self.assertTrue(all(float(row["source_bootstrap_ci_low"]) <= float(row["estimate"]) <= float(row["source_bootstrap_ci_high"]) for row in rows))

    def test_30_source_id_pairing(self) -> None:
        rows = read_csv(RESULTS / "paired_context_results.csv")
        self.assertEqual({row["source_identity_fixed"] for row in rows}, {"True"})
        self.assertEqual({row["exact_prompt_tokens_fixed"] for row in rows}, {"False"})

    def test_31_one_to_one_matching_exactness(self) -> None:
        self.assertEqual(validate_exact_matching(), 86)
        traffic = {"a": 100, "b": 101, "c": 103, "d": 104}
        self.assertEqual(exact_lex_matching(traffic, Fraction(1, 10)), exhaustive_matching(traffic, Fraction(1, 10)))

    def test_32_no_headroom_read_during_matching(self) -> None:
        self.assertEqual(tuple(inspect.signature(exact_lex_matching).parameters), ("traffic_by_source", "threshold"))
        frozen = json.loads((RESULTS / "source_disjoint_matching_pairs_frozen.json").read_text(encoding="utf-8"))
        self.assertIs(frozen["outcome_fields_read"], False)
        self.assertTrue(all(row["matching_read_headroom"] == "False" for row in read_csv(RESULTS / "source_disjoint_matching.csv")))

    def test_33_metric_protocol_provenance(self) -> None:
        rows = {row["metric_id"]: row for row in read_csv(RESULTS / "metric_provenance.csv")}
        self.assertEqual(float(rows["context_k_mae_grouped_5fold"]["exact_value"]), 3.0877333439730514)
        self.assertEqual(float(rows["context_k_mae_grouped_loso"]["exact_value"]), 3.133118341159908)
        self.assertNotEqual(rows["context_k_mae_grouped_5fold"]["protocol"], rows["context_k_mae_grouped_loso"]["protocol"])

    def test_34_checkpoint_resume(self) -> None:
        path = policy_checkpoint_path("A1", "10", 1.0, "event_atomic_lru")
        payload = json.loads(path.read_text(encoding="utf-8"))
        before = path.stat().st_mtime_ns
        self.assertTrue(checkpoint_valid(path, payload["metadata"]))
        self.assertEqual(len(replay_one_request("A1", "10", resume=True)), 5)
        self.assertEqual(path.stat().st_mtime_ns, before)

    def test_35_protected_prior_artifacts_unchanged(self) -> None:
        verify_manifest()


def run() -> unittest.result.TestResult:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Experiment7DeterministicTests)
    failures: list[dict[str, str]] = []

    class RecordingResult(unittest.TextTestResult):
        def addFailure(self, test, err):  # type: ignore[no-untyped-def]
            super().addFailure(test, err)
            failures.append({"test": str(test), "kind": "failure", "traceback": "".join(traceback.format_exception(*err))})

        def addError(self, test, err):  # type: ignore[no-untyped-def]
            super().addError(test, err)
            failures.append({"test": str(test), "kind": "error", "traceback": "".join(traceback.format_exception(*err))})

    runner = unittest.TextTestRunner(verbosity=2, resultclass=RecordingResult)
    result = runner.run(suite)
    text = "".join(json.dumps(item, sort_keys=True) + "\n" for item in failures)
    from common import atomic_json, atomic_text
    atomic_text(RESULTS / "validation_failures.jsonl", text)
    atomic_json(RESULTS / "deterministic_test_results.json", {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "status": "PASS" if result.wasSuccessful() else "FAIL",
    })
    if result.testsRun != 35:
        raise AssertionError(f"expected 35 tests, ran {result.testsRun}")
    if not result.wasSuccessful():
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    run()
