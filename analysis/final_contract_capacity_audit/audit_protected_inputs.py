"""Protected-input inventory and integrity verification for Experiment 7.

This module is intentionally self-contained so the inventory can be created before
any new scientific result is evaluated.  Event payloads are checked against their
already-sealed per-request manifests; protected directory trees receive a
metadata-only fingerprint because several trees contain very large immutable
artifacts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Iterable


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
MANIFEST = HERE / "protected_input_manifest.csv"
MANIFEST_HASH = HERE / "protected_input_manifest.sha256"
SUITES = ("A1", "A2", "A3", "B1", "B2")

PROTECTED_ROOTS = (
    "source/original",
    "analysis/quest_reference_trace",
    "analysis/promotion_regret_characterization",
    "analysis/hbm_capacity_allocation_characterization",
    "analysis/layer_profile_transferability",
    "analysis/layer_profile_scaleup",
    "analysis/placement_headroom_consolidation",
    "analysis/metric_contract_context_disambiguation",
    "analysis/refetch_pressure_regime",
    "analysis/raw_traffic_vs_headroom",
    "analysis/cross_family_long_context_validation",
    "papers",
)

SCIENTIFIC_FILES = (
    "analysis/layer_profile_scaleup/experiment_plan.json",
    "analysis/layer_profile_scaleup/analysis_code_manifest.csv",
    "analysis/layer_profile_scaleup/results/split_manifest.csv",
    "analysis/layer_profile_scaleup/results/selector_bound_proof.json",
    "analysis/layer_profile_scaleup/results/uniform_baselines.csv",
    "analysis/layer_profile_scaleup/results/domain_curves_A1.csv",
    "analysis/layer_profile_scaleup/results/domain_curves_A2.csv",
    "analysis/layer_profile_scaleup/results/domain_curves_A3.csv",
    "analysis/layer_profile_scaleup/results/domain_curves_B1.csv",
    "analysis/layer_profile_scaleup/results/domain_curves_B2.csv",
    "analysis/placement_headroom_consolidation/experiment_plan.json",
    "analysis/placement_headroom_consolidation/replacement_replay.py",
    "analysis/placement_headroom_consolidation/compulsory_floor.py",
    "analysis/placement_headroom_consolidation/results/scaled_replacement_results.csv",
    "analysis/placement_headroom_consolidation/results/compulsory_traffic.csv",
    "analysis/metric_contract_context_disambiguation/audit_plan.json",
    "analysis/metric_contract_context_disambiguation/results/context_headroom_scaling.csv",
    "analysis/metric_contract_context_disambiguation/results/per_request_robustness.csv",
    "analysis/promotion_regret_characterization/event_builder.py",
    "analysis/promotion_regret_characterization/cache_contracts.py",
    "analysis/promotion_regret_characterization/exhaustive_oracle.py",
    "analysis/raw_traffic_vs_headroom/results/per_request_metrics.csv",
    "analysis/raw_traffic_vs_headroom/results/all_eligible_pairs.csv",
    "analysis/raw_traffic_vs_headroom/results/same_workload_pairs.csv",
    "analysis/raw_traffic_vs_headroom/results/fixed_context_results.csv",
    "analysis/refetch_pressure_regime/experiment_plan.json",
    "analysis/refetch_pressure_regime/regime_models.py",
    "analysis/refetch_pressure_regime/grouped_splits.py",
    "analysis/refetch_pressure_regime/results/statistical_summary.csv",
    "analysis/refetch_pressure_regime/results/continuous_prediction.csv",
    "analysis/refetch_pressure_regime/results/fold_manifest.csv",
    "analysis/refetch_pressure_regime/results/leave_one_suite_out.csv",
    "analysis/refetch_pressure_regime/results/leave_one_workload_out.csv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def atomic_csv(path: Path, rows: Iterable[dict[str, object]]) -> None:
    rows = list(rows)
    names = [
        "path", "artifact_type", "integrity_method", "bytes", "mtime_ns",
        "sha256", "expected_sha256", "file_count", "status", "notes",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=names, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def selected_pool_ids() -> set[str]:
    rows = read_csv(ROOT / "analysis/layer_profile_scaleup/results/split_manifest.csv")
    return {
        row["pool_id"] for row in rows
        if row["partition"] == "test" and row["primary_frozen_test"] == "1"
    }


def metadata_tree_row(relative: str) -> dict[str, object]:
    base = ROOT / relative
    digest = hashlib.sha256()
    count = 0
    total = 0
    newest = 0
    for path in sorted((p for p in base.rglob("*") if p.is_file()), key=lambda p: p.as_posix()):
        stat = path.stat()
        rel = path.relative_to(ROOT).as_posix()
        digest.update(f"{rel}\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode("utf-8"))
        count += 1
        total += stat.st_size
        newest = max(newest, stat.st_mtime_ns)
    return {
        "path": relative,
        "artifact_type": "protected_directory_tree",
        "integrity_method": "metadata_tree_sha256",
        "bytes": total,
        "mtime_ns": newest,
        "sha256": digest.hexdigest(),
        "expected_sha256": digest.hexdigest(),
        "file_count": count,
        "status": "PASS",
        "notes": "metadata-based integrity checking: canonical relative path/size/mtime_ns inventory",
    }


def file_row(relative: str, *, expected: str | None = None, method: str = "sha256") -> dict[str, object]:
    path = ROOT / relative
    if not path.is_file():
        return {
            "path": relative, "artifact_type": "scientific_input", "integrity_method": method,
            "bytes": -1, "mtime_ns": -1, "sha256": "MISSING", "expected_sha256": expected or "",
            "file_count": 0, "status": "FAIL", "notes": "missing protected input",
        }
    stat = path.stat()
    actual = sha256_file(path)
    status = "PASS" if expected is None or actual == expected else "FAIL"
    return {
        "path": relative, "artifact_type": "scientific_input", "integrity_method": method,
        "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": actual,
        "expected_sha256": expected or actual, "file_count": 1, "status": status,
        "notes": "full SHA-256",
    }


def event_rows() -> list[dict[str, object]]:
    accepted = selected_pool_ids()
    output: list[dict[str, object]] = []
    for suite in SUITES:
        rollup_rel = f"analysis/layer_profile_scaleup/event_caches/{suite}/event_cache_rollup.csv"
        output.append(file_row(rollup_rel))
        selected = [row for row in read_csv(ROOT / rollup_rel) if row["pool_id"] in accepted]
        for row in sorted(selected, key=lambda item: int(item["request_id"])):
            request = int(row["request_id"])
            outer = Path(f"analysis/layer_profile_scaleup/event_caches/{suite}/request_{request:03d}")
            manifest_rel = (outer / "event_cache_manifest.json").as_posix()
            manifest = json.loads((ROOT / manifest_rel).read_text(encoding="utf-8"))
            manifest_copy = dict(manifest)
            recorded_suite = str(manifest_copy.pop("suite_checksum"))
            computed_suite = hashlib.sha256(json.dumps(manifest_copy, sort_keys=True).encode("utf-8")).hexdigest()
            if recorded_suite != computed_suite or recorded_suite != row["event_cache_suite_checksum"]:
                output.append(file_row(manifest_rel, expected="INVALID_SUITE_CHECKSUM"))
                continue
            output.append(file_row(manifest_rel))
            manifest_csv_rel = (outer / "event_cache_manifest.csv").as_posix()
            output.append(file_row(manifest_csv_rel, expected=str(manifest["manifest_checksum"])))
            for artifact in manifest["request_artifacts"]:
                inner = outer / str(artifact["artifact_dir"])
                output.append(file_row((inner / "events.jsonl").as_posix(), expected=str(artifact["event_checksum"]), method="sha256_against_nested_manifest"))
                output.append(file_row((inner / "block_id_map.json").as_posix(), expected=str(artifact["block_map_checksum"]), method="sha256_against_nested_manifest"))
    return output


def build_manifest() -> list[dict[str, object]]:
    rows = [metadata_tree_row(relative) for relative in PROTECTED_ROOTS]
    rows.extend(file_row(relative) for relative in SCIENTIFIC_FILES)
    rows.extend(event_rows())
    rows.sort(key=lambda row: (str(row["path"]), str(row["integrity_method"])))
    failures = [row for row in rows if row["status"] != "PASS"]
    atomic_csv(MANIFEST, rows)
    digest = sha256_file(MANIFEST)
    atomic_text(MANIFEST_HASH, f"{digest}  {MANIFEST.name}\n")
    total_bytes = sum(int(row["bytes"]) for row in rows if int(row["bytes"]) >= 0)
    report = [
        "# Protected input audit",
        "",
        "Status: **INPUT_INTEGRITY_FAILURE**" if failures else "Status: **PASS**",
        "",
        f"- Inventory rows: {len(rows)}",
        f"- Full-SHA or nested-manifest checks: {sum(row['integrity_method'] != 'metadata_tree_sha256' for row in rows)}",
        f"- Metadata-tree checks: {sum(row['integrity_method'] == 'metadata_tree_sha256' for row in rows)}",
        f"- Accounted bytes (rows may overlap): {total_bytes}",
        f"- Failed rows: {len(failures)}",
        f"- Manifest SHA-256: `{digest}`",
        "",
        "Large protected trees use metadata-based integrity checking over canonical relative path, size, and mtime. Every selected event payload is additionally hashed in full and compared with its pre-existing nested manifest.",
    ]
    if failures:
        report += ["", "## Failures", ""] + [f"- `{row['path']}`" for row in failures]
    atomic_text(RESULTS / "protected_input_audit.md", "\n".join(report) + "\n")
    if failures:
        raise SystemExit("INPUT_INTEGRITY_FAILURE")
    return rows


def verify_manifest() -> None:
    expected_manifest_hash = MANIFEST_HASH.read_text(encoding="utf-8").split()[0]
    if sha256_file(MANIFEST) != expected_manifest_hash:
        raise SystemExit("INPUT_INTEGRITY_FAILURE: manifest checksum")
    prior = read_csv(MANIFEST)
    current_by_key: dict[tuple[str, str], dict[str, object]] = {}
    for relative in PROTECTED_ROOTS:
        row = metadata_tree_row(relative)
        current_by_key[(relative, str(row["integrity_method"]))] = row
    for row in prior:
        key = (row["path"], row["integrity_method"])
        if row["integrity_method"] == "metadata_tree_sha256":
            current = current_by_key[key]
            if current["sha256"] != row["sha256"]:
                raise SystemExit(f"INPUT_INTEGRITY_FAILURE: {row['path']}")
        else:
            current = file_row(row["path"], expected=row["expected_sha256"], method=row["integrity_method"])
            if current["status"] != "PASS" or str(current["bytes"]) != row["bytes"]:
                raise SystemExit(f"INPUT_INTEGRITY_FAILURE: {row['path']}")
    print(f"PASS protected inputs rows={len(prior)} manifest_sha256={expected_manifest_hash}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify_manifest()
    else:
        rows = build_manifest()
        print(f"PASS protected input inventory rows={len(rows)}")


if __name__ == "__main__":
    main()
