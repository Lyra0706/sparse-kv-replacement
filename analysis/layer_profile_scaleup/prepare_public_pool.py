"""Freeze a cache-outcome-independent 60-request public LongBench pool."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

from transformers import AutoTokenizer


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
PRIOR = REPO / "analysis" / "promotion_regret_characterization"
PUBLIC = PRIOR / "results_v3"
PROVENANCE = PUBLIC / "data_provenance"
RESULTS = HERE / "results"
sys.path.insert(0, str(PRIOR))
from recover_longbench_provenance import (  # noqa: E402
    REQUIRED_DATASETS,
    build_prompt_ids,
    is_schema_eligible,
    sha256_file,
    sha256_text,
)


DATASET_REVISION = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
CODE_REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
MODEL_REVISIONS = {
    "model_a": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "model_b": ("HuggingFaceTB/SmolLM2-360M-Instruct", "a10cc1512eabd3dde888204e902eca88bddb4951"),
}
SETTINGS = {
    "a_1024": ("model_a", 1024),
    "a_2048": ("model_a", 2048),
    "a_4096": ("model_a", 4096),
    "b_2048": ("model_b", 2048),
    "b_4096": ("model_b", 4096),
    "b_128": ("model_b", 128),
    "b_1024": ("model_b", 1024),
}
POOL_PER_DATASET = 20
DEVELOPMENT_ROTATION_BY_FOLD = (0, 3, 6)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def atomic_csv(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    materialized = [dict(row) for row in rows]
    fields: list[str] = []
    for row in materialized:
        for key in row:
            if key not in fields:
                fields.append(key)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(materialized)
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main() -> int:
    args = parse_args()
    output_json = RESULTS / "public_pool_manifest.json"
    output_hash = RESULTS / "public_pool_manifest.sha256"
    if args.resume and output_json.exists() and output_hash.exists():
        expected = output_hash.read_text(encoding="utf-8").split()[0]
        actual = sha256_file(output_json)
        if actual == expected:
            payload = json.loads(output_json.read_text(encoding="utf-8"))
            observed_settings = set(payload.get("settings", {}))
            if len(payload.get("requests", [])) == 60 and observed_settings == set(SETTINGS):
                print(f"public_pool_resume=PASS requests=60 sha256={actual}")
                return 0

    prior_manifest = json.loads((PUBLIC / "public_suite_manifest.json").read_text(encoding="utf-8"))
    excluded_checksums = {str(row["source_row_checksum"]) for row in prior_manifest["requests"]}
    excluded_ids = {str(row["public_id"]) for row in prior_manifest["requests"]}
    prompt_manifest = json.loads((PROVENANCE / "prompt_template_manifest.json").read_text(encoding="utf-8"))
    templates = {key: value["template"] for key, value in prompt_manifest["templates"].items()}
    tokenizers = {
        key: AutoTokenizer.from_pretrained(model_id, revision=revision, trust_remote_code=False)
        for key, (model_id, revision) in MODEL_REVISIONS.items()
    }
    requests = []
    csv_rows = []
    continuity_rows = []
    for row in prior_manifest["requests"]:
        continuity_rows.append({
            "continuity_request_id": row["request_id"],
            "dataset": row["dataset"],
            "public_id": row["public_id"],
            "source_row_index": row["source_row_index"],
            "source_row_checksum": row["source_row_checksum"],
            "excluded_from_primary_pool": 1,
        })
    for dataset, workload in REQUIRED_DATASETS.items():
        raw_rows = load_jsonl(PROVENANCE / "extracted_data" / f"{dataset}.jsonl")
        seen: set[str] = set()
        selected = 0
        for row_index, row in enumerate(raw_rows):
            public_id = str(row.get("_id", ""))
            row_checksum = sha256_text(json.dumps(row, sort_keys=True, ensure_ascii=False))
            if public_id in seen or not is_schema_eligible(row, dataset):
                if public_id:
                    seen.add(public_id)
                continue
            seen.add(public_id)
            if public_id in excluded_ids or row_checksum in excluded_checksums:
                continue
            inputs = {}
            try:
                for setting, (model_key, context_tokens) in SETTINGS.items():
                    built = build_prompt_ids(row, templates[dataset], tokenizers[model_key], context_tokens)
                    if built.final_token_length != context_tokens or not built.question_instruction_survived:
                        raise ValueError("prompt contract failed")
                    inputs[setting] = {
                        "model_key": model_key,
                        "context_tokens": context_tokens,
                        "original_formatted_token_length": built.original_formatted_token_length,
                        "final_input_token_checksum": built.final_input_token_checksum,
                        "formatted_prompt_sha256": built.formatted_prompt_sha256,
                        "final_prompt_text_sha256": built.final_prompt_text_sha256,
                        "prefix_tokens_retained": built.prefix_tokens_retained,
                        "suffix_tokens_retained": built.suffix_tokens_retained,
                        "final_input_ids": built.final_input_ids,
                    }
            except Exception:
                continue
            pool_id = f"{dataset}_{selected:02d}"
            request = {
                "pool_id": pool_id,
                "dataset": dataset,
                "workload_class": workload,
                "public_id": public_id,
                "source_row_index": row_index,
                "source_row_checksum": row_checksum,
                "prompt_template_checksum": sha256_text(templates[dataset]),
                "selection_rank_within_dataset": selected,
                "selection_uses_cache_outcomes": False,
                "experiment4a_continuity_source": False,
                "inputs": inputs,
            }
            requests.append(request)
            flat = {
                key: value for key, value in request.items() if key != "inputs"
            }
            for setting, values in inputs.items():
                flat[f"{setting}_tokens"] = values["context_tokens"]
                flat[f"{setting}_input_checksum"] = values["final_input_token_checksum"]
                flat[f"{setting}_original_tokens"] = values["original_formatted_token_length"]
                flat[f"{setting}_formatted_prompt_sha256"] = values["formatted_prompt_sha256"]
            csv_rows.append(flat)
            selected += 1
            if selected == POOL_PER_DATASET:
                break
        if selected != POOL_PER_DATASET:
            raise RuntimeError(f"selected {selected}/{POOL_PER_DATASET} eligible non-continuity samples for {dataset}")

    split_rows = []
    for dataset in REQUIRED_DATASETS:
        dataset_requests = [row for row in requests if row["dataset"] == dataset]
        for partition, members in {
            "train": dataset_requests[:6],
            "validation": dataset_requests[6:10],
            "test": dataset_requests[10:20],
        }.items():
            for member in members:
                split_rows.append({
                    "fold_id": "primary",
                    "fold_scope": "frozen_public_test",
                    "primary_frozen_test": int(partition == "test"),
                    "partition": partition,
                    "pool_id": member["pool_id"],
                    "dataset": dataset,
                    "workload_class": member["workload_class"],
                    "source_row_checksum": member["source_row_checksum"],
                    "rotation": 0,
                })
        development = dataset_requests[:10]
        for fold_index, rotation in enumerate(DEVELOPMENT_ROTATION_BY_FOLD):
            ordered = development[rotation:] + development[:rotation]
            for partition, members in {
                "train": ordered[:6], "validation": ordered[6:8], "test": ordered[8:10]
            }.items():
                for member in members:
                    split_rows.append({
                        "fold_id": f"cv_fold_{fold_index}",
                        "fold_scope": "development_cross_validation",
                        "primary_frozen_test": 0,
                        "partition": partition,
                        "pool_id": member["pool_id"],
                        "dataset": dataset,
                        "workload_class": member["workload_class"],
                        "source_row_checksum": member["source_row_checksum"],
                        "rotation": rotation,
                    })
    primary_test = {row["pool_id"] for row in split_rows if row["fold_id"] == "primary" and row["partition"] == "test"}
    for fold_id in ("primary", "cv_fold_0", "cv_fold_1", "cv_fold_2"):
        for dataset in REQUIRED_DATASETS:
            rows = [row for row in split_rows if row["fold_id"] == fold_id and row["dataset"] == dataset]
            expected = 20 if fold_id == "primary" else 10
            if len(rows) != expected or len({row["pool_id"] for row in rows}) != expected:
                raise AssertionError("split does not partition its frozen scope")
            partitions = {name: {row["pool_id"] for row in rows if row["partition"] == name} for name in ("train", "validation", "test")}
            if any(partitions[left] & partitions[right] for left in partitions for right in partitions if left < right):
                raise AssertionError("split overlap")
            if fold_id != "primary" and (set().union(*partitions.values()) & primary_test):
                raise AssertionError("primary public test leaked into development cross-validation")

    payload = {
        "schema_version": 1,
        "manifest_time_semantics": "content-addressed; wall-clock creation time intentionally excluded",
        "source": "official_LongBench_v1_pinned_local_provenance",
        "dataset_repository": "THUDM/LongBench",
        "dataset_revision": DATASET_REVISION,
        "longbench_code_revision": CODE_REVISION,
        "raw_dataset_files": {
            dataset: {
                "path": str((PROVENANCE / "extracted_data" / f"{dataset}.jsonl").relative_to(REPO)),
                "sha256": sha256_file(PROVENANCE / "extracted_data" / f"{dataset}.jsonl"),
            } for dataset in REQUIRED_DATASETS
        },
        "prompt_file_sha256": prompt_manifest["prompt_file_sha256"],
        "model_revisions": {
            key: {"model_id": value[0], "revision": value[1]} for key, value in MODEL_REVISIONS.items()
        },
        "settings": {key: {"model_key": value[0], "context_tokens": value[1]} for key, value in SETTINGS.items()},
        "selection_rule": "stable official file order; exclude all Experiment 4A source rows; first 20 schema/prompt eligible rows per workload across every frozen tokenizer/context setting",
        "selection_uses_cache_outcomes": False,
        "experiment4a_excluded_source_checksums_sha256": sha256_text(json.dumps(sorted(excluded_checksums), separators=(",", ":"))),
        "dataset_counts": {dataset: sum(row["dataset"] == dataset for row in requests) for dataset in REQUIRED_DATASETS},
        "requests": requests,
    }
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    atomic_text(output_json, text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    atomic_text(output_hash, f"{digest}  public_pool_manifest.json\n")
    atomic_csv(RESULTS / "public_pool_manifest.csv", csv_rows)
    atomic_csv(RESULTS / "split_manifest.csv", split_rows)
    atomic_csv(RESULTS / "experiment4a_continuity_manifest.csv", continuity_rows)
    print(f"public_pool_status=COMPLETE_VALID requests={len(requests)} per_dataset=20 sha256={digest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
