"""Historical continuity reproduction and architectural scale comparisons."""

from __future__ import annotations

import sys
from typing import Any, Mapping, Sequence

from load_scaled_artifacts import ROOT, read_csv


def historical_policy_rows() -> list[dict[str, str]]:
    rows = read_csv(ROOT / "analysis" / "promotion_regret_characterization" / "results_v3" / "public_characterization" / "policy_summary.csv")
    policies = {"UnifiedHiSparseLRU", "UnifiedSetBelady", "SplitBeladyForcedPromote", "SplitBeladyBypass"}
    selected = [row for row in rows if row["policy"] in policies and row["seed"] == "0"]
    if len(selected) != 24:
        raise ValueError(f"historical continuity rows {len(selected)} != 24")
    return selected


def replacement_at_ratio(rows: Sequence[Mapping[str, str]], ratio: float) -> tuple[int, int]:
    lru = [row for row in rows if row["policy"] == "UnifiedHiSparseLRU" and float(row["capacity_ratio"]) == ratio]
    belady = [row for row in rows if row["policy"] == "UnifiedSetBelady" and float(row["capacity_ratio"]) == ratio]
    if len(lru) != 1 or len(belady) != 1:
        raise ValueError("historical replacement row ambiguity")
    return int(lru[0]["h2d_blocks"]), int(belady[0]["h2d_blocks"])


def reproduce_historical_policies() -> list[dict[str, Any]]:
    """Re-execute the four continuity policies on the prior immutable event cache."""
    module_root = ROOT / "analysis" / "promotion_regret_characterization"
    sys.path.insert(0, str(module_root))
    try:
        from cache_contracts import FutureIndex, simulate_policy
        from event_cache import read_event_cache
        from offline_oracles import get_oracle_policy
        from online_policies import get_online_policy
        events = read_event_cache(module_root / "results_v3" / "public_characterization" / "event_cache")
        future = FutureIndex(events)
        output: list[dict[str, Any]] = []
        for frozen in sorted(historical_policy_rows(), key=lambda row: (float(row["capacity_ratio"]), row["policy"])):
            policy = get_online_policy(frozen["policy"]) if frozen["policy"] == "UnifiedHiSparseLRU" else get_oracle_policy(frozen["policy"])
            result = simulate_policy(events, policy, b_total=int(frozen["b_total"]), k_peak=50, capacity_ratio=float(frozen["capacity_ratio"]), seed=0, future_index=future)
            match = result.h2d_blocks == int(frozen["h2d_blocks"]) and result.h2d_bytes == int(frozen["h2d_bytes"]) and result.feasible == (frozen["feasible"] == "True")
            output.append({"policy": frozen["policy"], "capacity_ratio": frozen["capacity_ratio"], "b_total": frozen["b_total"], "frozen_h2d_blocks": frozen["h2d_blocks"], "replayed_h2d_blocks": result.h2d_blocks, "frozen_h2d_bytes": frozen["h2d_bytes"], "replayed_h2d_bytes": result.h2d_bytes, "frozen_feasible": frozen["feasible"], "replayed_feasible": result.feasible, "exact_match": match, "historical_only": True})
        return output
    finally:
        sys.path.remove(str(module_root))


def build_scale_rows(suite_summaries: Mapping[str, Mapping[str, float]]) -> list[dict[str, Any]]:
    historical = historical_policy_rows()
    small_lru, small_belady = replacement_at_ratio(historical, 2.0)
    rows: list[dict[str, Any]] = []
    rows.append({"metric": "replacement_headroom_percent_at_2K", "historical_small_scale": 100 * (small_lru - small_belady) / small_lru, "A3_scaled": suite_summaries["A3"]["replacement_gap_percent"], "B1_scaled": suite_summaries["B1"]["replacement_gap_percent"], "interpretation": "historical continuity is not an independent primary sample"})
    rows.append({"metric": "allocation_headroom_percent_at_2K", "historical_small_scale": 6.450508, "A3_scaled": suite_summaries["A3"]["allocation_gap_percent"], "B1_scaled": suite_summaries["B1"]["allocation_gap_percent"], "interpretation": "exact flexible allocation relative to uniform LRU"})
    rows.append({"metric": "deployable_fourband_hbm_saving_percent_at_2pct_traffic", "historical_small_scale": 50.0, "A3_scaled": 3.125, "B1_scaled": 6.666666666666665, "interpretation": "frozen train-only FourBand assignments"})
    rows.append({"metric": "cross_context_transfer_h2d_regression_percent", "historical_small_scale": "not_applicable", "A3_scaled": 8.811662583552615, "B1_scaled": "not_measured", "interpretation": "A1 1K→A3 4K; A2 2K→A3 is 1.981671%"})
    rows.append({"metric": "64_to_128_step_h2d_regression_percent", "historical_small_scale": "not_applicable", "A3_scaled": 3.6106826361794075, "B1_scaled": 5.479322518281915, "interpretation": "frozen horizon transfer"})
    return rows
