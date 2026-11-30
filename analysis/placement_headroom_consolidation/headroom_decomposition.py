"""Aggregation, frozen-profile evaluation, request statistics, and SVG output."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from load_scaled_artifacts import BLOCK_BYTES, ROOT, atomic_write_text, read_csv, selected_request_rows, suite_spec


FAMILY_LABELS = {
    "FullLayerProfile": "FullLayerProfile",
    "SevenBandEqualDepthProfile": "SevenBand",
    "FourBandEqualDepthProfile": "FourBand",
    "TwoBandProfile": "TwoBand",
}


def ratio_label(ratio: float) -> str:
    return f"{ratio:g}K"


def group_sum(rows: Iterable[Mapping[str, Any]], keys: Sequence[str], numeric: Sequence[str]) -> list[dict[str, Any]]:
    grouped: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        key = tuple(row[name] for name in keys)
        target = grouped.setdefault(key, {name: value for name, value in zip(keys, key)})
        target["rows"] = target.get("rows", 0) + 1
        for name in numeric:
            target[name] = target.get(name, 0) + int(row[name])
    return list(grouped.values())


def curve_table(suite_id: str, request_ids: set[str]) -> tuple[dict[tuple[str, int, int], int], dict[tuple[str, int], dict[str, str]], list[int]]:
    path = ROOT / "analysis" / "layer_profile_scaleup" / "results" / f"domain_curves_{suite_id}.csv"
    lookup: dict[tuple[str, int, int], int] = {}
    metadata: dict[tuple[str, int], dict[str, str]] = {}
    capacities: set[int] = set()
    for row in read_csv(path):
        request_id = row["request_id"]
        if request_id not in request_ids or int(row["end_step"]) != 127:
            continue
        layer = int(row["layer_id"])
        capacity = int(row["capacity_slots"])
        lookup[(request_id, layer, capacity)] = int(row["h2d_blocks"])
        metadata[(request_id, layer)] = row
        capacities.add(capacity)
    return lookup, metadata, sorted(capacities)


def frozen_profile_capacities(suite_id: str, family: str, *, objective: str, allowance: float | None = None) -> dict[int, int]:
    rows = read_csv(ROOT / "analysis" / "layer_profile_scaleup" / "results" / "profile_allocations.csv")
    selected = []
    for row in rows:
        expected_reference = "TunedUniform@2pct" if objective == "matched_hbm" else "TunedUniform"
        if row["suite_id"] != suite_id or row["fold_id"] != "primary" or row["reference"] != expected_reference:
            continue
        if row["family"] != family or row["objective"] != objective or row["request_id"]:
            continue
        if allowance is not None and not math.isclose(float(row["allowance"]), allowance, abs_tol=1e-12):
            continue
        selected.append(row)
    capacities = {int(row["layer_id"]): int(row["capacity_slots"]) for row in selected}
    expected_layers = set(suite_spec(suite_id).layers)
    if set(capacities) != expected_layers:
        raise ValueError(f"missing frozen {family}/{objective} capacities for {suite_id}")
    return capacities


def evaluate_capacities(lookup: Mapping[tuple[str, int, int], int], request_ids: Iterable[str], capacities_by_layer: Mapping[int, int]) -> dict[str, int]:
    result: dict[str, int] = {}
    for request_id in request_ids:
        result[request_id] = sum(lookup[(request_id, layer, capacity)] for layer, capacity in capacities_by_layer.items())
    return result


def frozen_matched_hbm_profiles(suite_id: str) -> dict[str, dict[str, Any]]:
    request_rows = selected_request_rows(suite_id)
    request_ids = {row["request_id"] for row in request_rows}
    dataset = {row["request_id"]: row["pool_id"].rsplit("_", 1)[0] for row in request_rows}
    lookup, _, _ = curve_table(suite_id, request_ids)
    spec = suite_spec(suite_id)
    uniform_capacity = int(2 * spec.k_bound)
    uniform = {request_id: sum(lookup[(request_id, layer, uniform_capacity)] for layer in spec.layers) for request_id in request_ids}
    profiles: dict[str, dict[str, Any]] = {
        "TunedUniform": {"label": "TunedUniform", "slots": uniform_capacity * len(spec.layers) * len(request_ids), "request_h2d": uniform}
    }
    aggregate_rows = read_csv(ROOT / "analysis" / "layer_profile_scaleup" / "results" / "matched_hbm_results.csv")
    for family, label in FAMILY_LABELS.items():
        caps = frozen_profile_capacities(suite_id, family, objective="matched_hbm")
        request_h2d = evaluate_capacities(lookup, request_ids, caps)
        matching = [row for row in aggregate_rows if row["suite_id"] == suite_id and row["fold_id"] == "primary" and row["reference"] == "TunedUniform@2pct" and row["family"] == family]
        if len(matching) != 1:
            raise ValueError(f"ambiguous matched-HBM result {suite_id}/{family}")
        frozen = matching[0]
        if sum(request_h2d.values()) != int(frozen["h2d_blocks"]):
            raise ValueError(f"frozen profile reproduction mismatch {suite_id}/{family}")
        profiles[label] = {"label": label, "slots": int(frozen["slots"]), "request_h2d": request_h2d, "profile_checksum": frozen["profile_checksum"]}
    for profile in profiles.values():
        by_workload: dict[str, int] = defaultdict(int)
        for request_id, h2d in profile["request_h2d"].items():
            by_workload[dataset[request_id]] += h2d
        profile["workload_h2d"] = dict(sorted(by_workload.items()))
        profile["h2d_blocks"] = sum(profile["request_h2d"].values())
    return profiles


def matched_traffic_frozen_rows(suite_id: str) -> dict[str, dict[str, Any]]:
    rows = read_csv(ROOT / "analysis" / "layer_profile_scaleup" / "results" / "matched_traffic_results.csv")
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["suite_id"] != suite_id or row["fold_id"] != "primary" or row["reference"] != "TunedUniform" or row["allowance"] != "0.02":
            continue
        if row["family"] in ("FullLayerProfile", "FourBandEqualDepthProfile"):
            selected[FAMILY_LABELS[row["family"]]] = row
    if set(selected) != {"FullLayerProfile", "FourBand"}:
        raise ValueError(f"missing matched-traffic rows for {suite_id}")
    return selected


def stable_bootstrap_summary(values: Sequence[float], *, group_key: str, resamples: int = 10_000, base_seed: int = 52005) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        raise ValueError("statistics require requests")
    offset = int(hashlib.sha256(group_key.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.default_rng((base_seed + offset) % (2**32))
    if len(array) == 1:
        boot = np.repeat(array[0], resamples)
    else:
        indices = rng.integers(0, len(array), size=(resamples, len(array)))
        boot = array[indices].mean(axis=1)
    q1, median, q3 = np.quantile(array, [0.25, 0.5, 0.75])
    low, high = np.quantile(boot, [0.025, 0.975])
    return {
        "n_requests": len(array),
        "mean": float(array.mean()),
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "bootstrap_ci_low": float(low),
        "bootstrap_ci_high": float(high),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
    }


def render_ladder_svg(path: Path, ladder_rows: Sequence[Mapping[str, Any]]) -> None:
    width, height = 1180, 650
    panels = [("fixed_hbm", 65, 105, 500, 470), ("matched_traffic", 635, 105, 500, 470)]
    colors = {"online_causal": "#167D8D", "offline_oracle": "#E07A2D", "architectural_diagnostic": "#6B5CA5"}
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">', '<rect width="100%" height="100%" fill="#fbfaf7"/>', '<text x="40" y="45" font-family="Arial" font-size="25" font-weight="700" fill="#17242b">Experiment 5 placement-headroom ladder</text>']
    for ladder, x, y, panel_width, panel_height in panels:
        rows = [row for row in ladder_rows if row["ladder"] == ladder]
        parts.append(f'<text x="{x}" y="{y-22}" font-family="Arial" font-size="18" font-weight="700" fill="#17242b">{"Fixed Uniform2K HBM: H2D blocks" if ladder == "fixed_hbm" else "Matched TunedUniform traffic: HBM slots"}</text>')
        suites = ["A3", "B1"]
        for suite_index, suite_id in enumerate(suites):
            suite_rows = [row for row in rows if row["suite_id"] == suite_id]
            values = [float(row["h2d_blocks"] if ladder == "fixed_hbm" else row["hbm_slots"]) for row in suite_rows if str(row["h2d_blocks"] if ladder == "fixed_hbm" else row["hbm_slots"]) not in ("", "None")]
            scale = max(values, default=1.0)
            base_y = y + suite_index * 230
            parts.append(f'<text x="{x}" y="{base_y+18}" font-family="Arial" font-size="16" font-weight="700" fill="#17242b">{suite_id}</text>')
            for index, row in enumerate(suite_rows):
                value_raw = row["h2d_blocks"] if ladder == "fixed_hbm" else row["hbm_slots"]
                label_y = base_y + 48 + index * 32
                parts.append(f'<text x="{x}" y="{label_y+14}" font-family="Arial" font-size="12" fill="#25343b">{row["point"]}</text>')
                if str(value_raw) not in ("", "None"):
                    value = float(value_raw)
                    bar_x = x + 190
                    bar_width = max(1.0, 275 * value / scale)
                    color = colors[str(row["semantic_class"])]
                    parts.append(f'<rect x="{bar_x}" y="{label_y}" width="{bar_width:.2f}" height="20" rx="3" fill="{color}"/>')
                    parts.append(f'<text x="{bar_x+bar_width+6:.2f}" y="{label_y+14}" font-family="Arial" font-size="11" fill="#25343b">{int(value):,}</text>')
                else:
                    parts.append(f'<text x="{x+190}" y="{label_y+14}" font-family="Arial" font-size="11" fill="#6e777b">unbounded / diagnostic</text>')
    legend_x = 320
    for index, (label, color) in enumerate(colors.items()):
        x = legend_x + index * 215
        parts.append(f'<rect x="{x}" y="615" width="16" height="16" rx="3" fill="{color}"/><text x="{x+23}" y="628" font-family="Arial" font-size="12" fill="#25343b">{label.replace("_", " ")}</text>')
    parts.append("</svg>\n")
    atomic_write_text(path, "".join(parts))
