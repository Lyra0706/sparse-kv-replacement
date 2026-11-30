"""Recover pinned public LongBench v1 data and freeze the public suite manifest.

This script avoids deprecated `datasets.load_dataset(..., trust_remote_code=...)`
paths. It downloads only the pinned `data.zip` artifact from the Hugging Face
dataset repository, safely extracts the required task JSONL files, checks the
official LongBench prompt templates from a pinned code checkout, and writes the
nine-request public suite manifest used by Experiment 2B.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoTokenizer


REQUESTED_DATASET_REPO = "THUDM/LongBench"
PINNED_DATASET_SHA = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
PINNED_CODE_REPO = "https://github.com/THUDM/LongBench.git"
PINNED_CODE_SHA = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
MODEL_ID = "HuggingFaceTB/SmolLM2-135M"
TARGET_INPUT_TOKENS = 1024
REQUIRED_DATASETS = {
    "qasper": "single_document_qa",
    "hotpotqa": "multi_document_qa",
    "gov_report": "long_document_summarization",
}
REQUIRED_FIELDS = ["input", "context", "answers", "length", "dataset", "language", "all_classes", "_id"]
EXECUTABLE_SUFFIXES = {".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".com", ".scr", ".msi"}


@dataclass
class PromptBuild:
    final_input_ids: List[int]
    original_formatted_token_length: int
    final_token_length: int
    prefix_tokens_retained: int
    suffix_tokens_retained: int
    final_input_token_checksum: str
    question_instruction_survived: bool
    formatted_prompt_sha256: str
    final_prompt_text_sha256: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recover public LongBench provenance and freeze public suite manifest.")
    parser.add_argument("--output-root", default="analysis/promotion_regret_characterization/results_v3")
    parser.add_argument("--dataset-repo", default=REQUESTED_DATASET_REPO)
    parser.add_argument("--dataset-revision", default=PINNED_DATASET_SHA)
    parser.add_argument("--code-repo", default=PINNED_CODE_REPO)
    parser.add_argument("--code-revision", default=PINNED_CODE_SHA)
    parser.add_argument("--model-id", default=MODEL_ID)
    parser.add_argument("--target-input-tokens", type=int, default=TARGET_INPUT_TOKENS)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_root)
    provenance_root = output_root / "data_provenance"
    extracted_root = provenance_root / "extracted_data"
    code_root = provenance_root / "LongBench_code_clean"
    provenance_root.mkdir(parents=True, exist_ok=True)
    extracted_root.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    dataset_info = api.dataset_info(args.dataset_repo, revision=args.dataset_revision)
    canonical_id = dataset_info.id
    siblings = [s.rfilename for s in dataset_info.siblings]
    if "data.zip" not in siblings:
        raise FileNotFoundError(f"data.zip not found in {canonical_id}@{args.dataset_revision}")
    data_zip_path = Path(
        hf_hub_download(
            repo_id=canonical_id,
            repo_type="dataset",
            filename="data.zip",
            revision=args.dataset_revision,
        )
    )
    data_zip_sha = sha256_file(data_zip_path)
    data_zip_size = data_zip_path.stat().st_size
    write_json(
        provenance_root / "longbench_repository.json",
        {
            "requested_repository_id": args.dataset_repo,
            "canonical_repository_id": canonical_id,
            "resolved_commit_sha": dataset_info.sha,
            "requested_revision": args.dataset_revision,
            "download_timestamp_utc": utc_timestamp(),
            "artifact": "data.zip",
            "artifact_cache_path": str(data_zip_path),
            "artifact_size_bytes": data_zip_size,
            "artifact_sha256": data_zip_sha,
            "siblings_count": len(siblings),
        },
    )
    (provenance_root / "data_zip.sha256").write_text(f"{data_zip_sha}  data.zip\n", encoding="utf-8")

    zip_manifest, extracted_files = inspect_and_extract_zip(data_zip_path, extracted_root)
    write_json(provenance_root / "data_zip_manifest.json", zip_manifest)
    write_csv(provenance_root / "extracted_file_manifest.csv", extracted_files)

    schema_report, parsed_rows = validate_schemas(extracted_root)
    write_json(provenance_root / "schema_validation.json", schema_report)

    checkout_longbench_code(args.code_repo, args.code_revision, code_root)
    code_info = inspect_code_checkout(code_root, args.code_repo, args.code_revision)
    write_json(provenance_root / "longbench_code_revision.json", code_info)

    prompt_path = code_root / "LongBench" / "config" / "dataset2prompt.json"
    prompt_templates = json.loads(prompt_path.read_text(encoding="utf-8"))
    prompt_manifest = build_prompt_template_manifest(prompt_templates, prompt_path, REQUIRED_DATASETS)
    write_json(provenance_root / "prompt_template_manifest.json", prompt_manifest)
    write_truncation_contract(provenance_root / "truncation_contract.md", args, code_info, prompt_manifest)

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
    public_manifest = build_public_suite_manifest(
        parsed_rows,
        prompt_templates,
        tokenizer,
        target_input_tokens=args.target_input_tokens,
        model_id=args.model_id,
    )
    manifest_json_path = output_root / "public_suite_manifest.json"
    manifest_csv_path = output_root / "public_suite_manifest.csv"
    write_json(manifest_json_path, public_manifest)
    write_csv(manifest_csv_path, public_manifest["requests"], exclude_fields={"final_input_ids"})
    manifest_hash = sha256_file(manifest_json_path)
    (output_root / "public_suite_manifest.sha256").write_text(
        f"{manifest_hash}  public_suite_manifest.json\n",
        encoding="utf-8",
    )
    write_provenance_summary(
        provenance_root / "provenance_summary.md",
        args,
        dataset_info,
        data_zip_sha,
        data_zip_size,
        zip_manifest,
        schema_report,
        code_info,
        prompt_manifest,
        public_manifest,
        manifest_hash,
    )
    print(f"canonical_dataset_repo={canonical_id}")
    print(f"dataset_sha={dataset_info.sha}")
    print(f"data_zip_sha256={data_zip_sha}")
    print(f"public_suite_manifest={manifest_json_path}")
    print(f"public_suite_manifest_sha256={manifest_hash}")
    return 0


def inspect_and_extract_zip(zip_path: Path, extracted_root: Path) -> Tuple[Dict[str, object], List[Dict[str, object]]]:
    with zipfile.ZipFile(zip_path) as zf:
        infos = zf.infolist()
        names = [item.filename for item in infos]
        duplicate_members = sorted({name for name in names if names.count(name) > 1})
        unsafe_members = []
        executable_members = []
        manifest_members = []
        matches: Dict[str, List[zipfile.ZipInfo]] = {name: [] for name in REQUIRED_DATASETS}
        for info in infos:
            normalized = info.filename.replace("\\", "/")
            posix = PurePosixPath(normalized)
            parts = posix.parts
            suffix = Path(posix.name).suffix.lower()
            is_dir = normalized.endswith("/")
            if posix.is_absolute() or any(part == ".." for part in parts):
                unsafe_members.append(normalized)
            if suffix in EXECUTABLE_SUFFIXES and not is_dir:
                executable_members.append(normalized)
            stem = Path(posix.name).stem
            if stem in matches and posix.name == f"{stem}.jsonl":
                matches[stem].append(info)
            manifest_members.append(
                {
                    "archive_path": normalized,
                    "is_dir": is_dir,
                    "file_size": int(info.file_size),
                    "compress_size": int(info.compress_size),
                    "crc": f"{info.CRC:08x}",
                }
            )
        if duplicate_members or unsafe_members or executable_members:
            raise ValueError(
                {
                    "duplicate_members": duplicate_members[:20],
                    "unsafe_members": unsafe_members[:20],
                    "executable_members": executable_members[:20],
                }
            )
        missing = [name for name, found in matches.items() if not found]
        ambiguous = {name: [item.filename for item in found] for name, found in matches.items() if len(found) > 1}
        if missing or ambiguous:
            raise ValueError({"missing_required_datasets": missing, "ambiguous_required_datasets": ambiguous})

        extracted_files: List[Dict[str, object]] = []
        for dataset_name, found in matches.items():
            info = found[0]
            target = extracted_root / f"{dataset_name}.jsonl"
            with zf.open(info, "r") as src, target.open("wb") as dst:
                dst.write(src.read())
            extracted_files.append(
                {
                    "dataset": dataset_name,
                    "archive_path": info.filename.replace("\\", "/"),
                    "extracted_path": str(target),
                    "file_size_bytes": target.stat().st_size,
                    "sha256": sha256_file(target),
                }
            )
    return (
        {
            "zip_path": str(zip_path),
            "member_count": len(manifest_members),
            "duplicate_members": [],
            "unsafe_members": [],
            "executable_members": [],
            "required_dataset_archive_paths": {row["dataset"]: row["archive_path"] for row in extracted_files},
            "members": manifest_members,
        },
        extracted_files,
    )


def validate_schemas(extracted_root: Path) -> Tuple[Dict[str, object], Dict[str, List[Dict[str, object]]]]:
    report: Dict[str, object] = {"required_fields": REQUIRED_FIELDS, "datasets": {}}
    parsed: Dict[str, List[Dict[str, object]]] = {}
    for dataset_name in REQUIRED_DATASETS:
        path = extracted_root / f"{dataset_name}.jsonl"
        rows: List[Dict[str, object]] = []
        malformed = 0
        missing_fields = 0
        empty_context = 0
        empty_instruction = 0
        ids: List[str] = []
        missing_examples: List[Dict[str, object]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_idx, line in enumerate(handle):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    malformed += 1
                    continue
                missing = [field for field in REQUIRED_FIELDS if field not in row]
                if missing:
                    missing_fields += 1
                    if len(missing_examples) < 5:
                        missing_examples.append({"line": line_idx, "missing": missing})
                if not str(row.get("context", "")).strip():
                    empty_context += 1
                if dataset_name != "gov_report" and not str(row.get("input", "")).strip():
                    empty_instruction += 1
                if "_id" in row:
                    ids.append(str(row["_id"]))
                rows.append(row)
        duplicate_ids = sorted({item for item in ids if ids.count(item) > 1})
        report["datasets"][dataset_name] = {
            "path": str(path),
            "total_rows": len(rows),
            "unique_id_count": len(set(ids)),
            "duplicate_id_count": len(duplicate_ids),
            "duplicate_ids_sample": duplicate_ids[:10],
            "malformed_json_rows": malformed,
            "rows_missing_required_fields": missing_fields,
            "missing_field_examples": missing_examples,
            "empty_context_rows": empty_context,
            "empty_instruction_rows": empty_instruction,
            "sha256": sha256_file(path),
        }
        parsed[dataset_name] = rows
    return report, parsed


def checkout_longbench_code(repo_url: str, revision: str, code_root: Path) -> None:
    if not code_root.exists():
        code_root.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", repo_url, str(code_root)])
    run(["git", "-C", str(code_root), "fetch", "--all", "--tags"])
    run(["git", "-C", str(code_root), "checkout", "--detach", revision])


def inspect_code_checkout(code_root: Path, repo_url: str, revision: str) -> Dict[str, object]:
    commit = run_capture(["git", "-C", str(code_root), "rev-parse", "HEAD"]).strip()
    status = run_capture(["git", "-C", str(code_root), "status", "--short"]).strip()
    files = {
        "dataset2prompt": code_root / "LongBench" / "config" / "dataset2prompt.json",
        "pred": code_root / "LongBench" / "pred.py",
        "pred_e": code_root / "LongBench" / "pred_e.py",
    }
    checksums = {name: sha256_file(path) for name, path in files.items() if path.exists()}
    return {
        "repository_url": repo_url,
        "requested_revision": revision,
        "commit_sha": commit,
        "clean_status": status == "",
        "git_status_short": status,
        "checkout_path": str(code_root),
        "checksums": checksums,
        "checked_files": {name: str(path) for name, path in files.items() if path.exists()},
    }


def build_prompt_template_manifest(prompt_templates: Dict[str, str], prompt_path: Path, required: Dict[str, str]) -> Dict[str, object]:
    templates = {}
    for dataset_name in required:
        template = prompt_templates.get(dataset_name)
        if not template:
            raise KeyError(f"missing LongBench prompt template for {dataset_name}")
        templates[dataset_name] = {
            "template": template,
            "sha256": sha256_text(template),
            "has_context_placeholder": "{context}" in template,
            "has_input_placeholder": "{input}" in template,
        }
    return {
        "prompt_file": str(prompt_path),
        "prompt_file_sha256": sha256_file(prompt_path),
        "templates": templates,
    }


def build_public_suite_manifest(
    rows_by_dataset: Dict[str, List[Dict[str, object]]],
    prompt_templates: Dict[str, str],
    tokenizer,
    *,
    target_input_tokens: int,
    model_id: str,
) -> Dict[str, object]:
    requests: List[Dict[str, object]] = []
    rejection_counts: Dict[str, int] = {name: 0 for name in REQUIRED_DATASETS}
    for dataset_name, workload_class in REQUIRED_DATASETS.items():
        selected = 0
        seen_ids = set()
        template = prompt_templates[dataset_name]
        for row_idx, row in enumerate(rows_by_dataset[dataset_name]):
            public_id = str(row.get("_id", ""))
            row_checksum = sha256_text(json.dumps(row, sort_keys=True, ensure_ascii=False))
            if public_id in seen_ids or not is_schema_eligible(row, dataset_name):
                rejection_counts[dataset_name] += 1
                if public_id:
                    seen_ids.add(public_id)
                continue
            seen_ids.add(public_id)
            try:
                prompt_build = build_prompt_ids(row, template, tokenizer, target_input_tokens)
            except Exception:
                rejection_counts[dataset_name] += 1
                continue
            if prompt_build.final_token_length != target_input_tokens or not prompt_build.question_instruction_survived:
                rejection_counts[dataset_name] += 1
                continue
            request_id = str(len(requests))
            requests.append(
                {
                    "request_id": request_id,
                    "dataset": dataset_name,
                    "workload_class": workload_class,
                    "public_id": public_id,
                    "source_row_index": row_idx,
                    "source_row_checksum": row_checksum,
                    "prompt_template_checksum": sha256_text(template),
                    "original_formatted_token_length": prompt_build.original_formatted_token_length,
                    "final_token_length": prompt_build.final_token_length,
                    "prefix_tokens_retained": prompt_build.prefix_tokens_retained,
                    "suffix_tokens_retained": prompt_build.suffix_tokens_retained,
                    "final_input_token_checksum": prompt_build.final_input_token_checksum,
                    "formatted_prompt_sha256": prompt_build.formatted_prompt_sha256,
                    "final_prompt_text_sha256": prompt_build.final_prompt_text_sha256,
                    "question_instruction_survived": prompt_build.question_instruction_survived,
                    "target_context_tokens": target_input_tokens,
                    "model_id": model_id,
                    "source": "longbench_public_v1",
                    "final_input_ids": prompt_build.final_input_ids,
                }
            )
            selected += 1
            if selected == 3:
                break
        if selected != 3:
            raise RuntimeError(f"selected {selected}/3 eligible rows for {dataset_name}")
    return {
        "created_timestamp_utc": utc_timestamp(),
        "model_id": model_id,
        "target_input_tokens": target_input_tokens,
        "selection_rule": "stable public file order, first 3 eligible rows per required dataset",
        "requests": requests,
        "rejection_counts_before_selection_complete": rejection_counts,
        "dataset_counts": {name: sum(1 for row in requests if row["dataset"] == name) for name in REQUIRED_DATASETS},
    }


def is_schema_eligible(row: Dict[str, object], dataset_name: str) -> bool:
    if any(field not in row for field in REQUIRED_FIELDS):
        return False
    if not str(row.get("_id", "")).strip():
        return False
    if not str(row.get("context", "")).strip():
        return False
    if dataset_name != "gov_report" and not str(row.get("input", "")).strip():
        return False
    return True


def build_prompt_ids(row: Dict[str, object], template: str, tokenizer, target_input_tokens: int) -> PromptBuild:
    context = str(row.get("context", ""))
    format_row = dict(row)
    formatted = safe_format(template, format_row)
    original_ids = tokenizer(formatted, add_special_tokens=False).input_ids
    prefix_text, suffix_text = split_template_around_context(template, row)
    suffix_ids = tokenizer(suffix_text, add_special_tokens=False).input_ids
    if len(suffix_ids) >= target_input_tokens:
        raise ValueError("suffix containing question/instruction is too long for target input")

    repeated_context = context
    while True:
        format_row["context"] = repeated_context
        candidate = safe_format(template, format_row)
        candidate_ids = tokenizer(candidate, add_special_tokens=False).input_ids
        if len(candidate_ids) >= target_input_tokens:
            break
        repeated_context = repeated_context + "\n" + context
        if len(repeated_context) > max(1000, len(context)) * 128:
            raise RuntimeError("could not fill target input length by deterministic context repetition")

    prefix_budget = target_input_tokens - len(suffix_ids)
    final_ids = candidate_ids[:prefix_budget] + suffix_ids
    final_text = tokenizer.decode(final_ids, skip_special_tokens=False)
    return PromptBuild(
        final_input_ids=[int(item) for item in final_ids],
        original_formatted_token_length=len(original_ids),
        final_token_length=len(final_ids),
        prefix_tokens_retained=prefix_budget,
        suffix_tokens_retained=len(suffix_ids),
        final_input_token_checksum=sha256_text(json.dumps(final_ids, separators=(",", ":"))),
        question_instruction_survived=final_ids[-len(suffix_ids) :] == suffix_ids if suffix_ids else True,
        formatted_prompt_sha256=sha256_text(formatted),
        final_prompt_text_sha256=sha256_text(final_text),
    )


def split_template_around_context(template: str, row: Dict[str, object]) -> Tuple[str, str]:
    if "{context}" not in template:
        raise ValueError("LongBench prompt template does not contain {context}")
    prefix_template, suffix_template = template.split("{context}", 1)
    format_row = dict(row)
    format_row["context"] = ""
    prefix_text = safe_format(prefix_template, format_row)
    suffix_text = safe_format(suffix_template, format_row)
    return prefix_text, suffix_text


def safe_format(template: str, row: Dict[str, object]) -> str:
    return template.format(**{key: "" if value is None else value for key, value in row.items()})


def write_truncation_contract(path: Path, args: argparse.Namespace, code_info: Dict[str, object], prompt_manifest: Dict[str, object]) -> None:
    lines = [
        "# LongBench Public Suite Truncation Contract",
        "",
        f"- Tokenizer/model: `{args.model_id}`",
        f"- Target tokens: {args.target_input_tokens}",
        f"- LongBench code commit: `{code_info['commit_sha']}`",
        f"- Prompt file SHA-256: `{prompt_manifest['prompt_file_sha256']}`",
        "",
        "## Rule",
        "",
        "The full official LongBench prompt is formatted first. If it is shorter than the target, the public context field is repeated deterministically inside the same template until the prompt can fill the target length. The final input IDs are formed by keeping a prefix from the formatted prompt and appending the exact tokenized suffix after the `{context}` placeholder, which contains the question or instruction and answer cue for these tasks.",
        "",
        "This preserves the beginning of the prompt and the ending task request. The JSON manifest records original length, final length, prefix tokens retained, suffix tokens retained, final input-token checksum, and a boolean suffix-survival check for each request.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_provenance_summary(
    path: Path,
    args: argparse.Namespace,
    dataset_info,
    data_zip_sha: str,
    data_zip_size: int,
    zip_manifest: Dict[str, object],
    schema_report: Dict[str, object],
    code_info: Dict[str, object],
    prompt_manifest: Dict[str, object],
    public_manifest: Dict[str, object],
    manifest_hash: str,
) -> None:
    lines = [
        "# Public LongBench Provenance Summary",
        "",
        "## Dataset",
        "",
        f"- Requested repository: `{args.dataset_repo}`",
        f"- Canonical repository: `{dataset_info.id}`",
        f"- Revision: `{dataset_info.sha}`",
        f"- Artifact: `data.zip`",
        f"- Artifact size: {data_zip_size} bytes",
        f"- Artifact SHA-256: `{data_zip_sha}`",
        f"- Required archive paths: `{json.dumps(zip_manifest['required_dataset_archive_paths'], sort_keys=True)}`",
        "",
        "## Schema Validation",
        "",
    ]
    for dataset_name, item in schema_report["datasets"].items():
        lines.append(
            f"- `{dataset_name}`: rows={item['total_rows']}, unique_ids={item['unique_id_count']}, "
            f"duplicates={item['duplicate_id_count']}, malformed={item['malformed_json_rows']}, "
            f"missing_fields={item['rows_missing_required_fields']}, empty_context={item['empty_context_rows']}"
        )
    lines.extend(
        [
            "",
            "## Prompt Code",
            "",
            f"- Repository: `{code_info['repository_url']}`",
            f"- Commit: `{code_info['commit_sha']}`",
            f"- Clean status: `{code_info['clean_status']}`",
            f"- Prompt file SHA-256: `{prompt_manifest['prompt_file_sha256']}`",
            "",
            "## Frozen Public Suite",
            "",
            f"- Requests: {len(public_manifest['requests'])}",
            f"- Dataset counts: `{json.dumps(public_manifest['dataset_counts'], sort_keys=True)}`",
            f"- Manifest SHA-256: `{manifest_hash}`",
            "",
            "No trace collection or cache-policy characterization is performed by this provenance script.",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: Sequence[Dict[str, object]], exclude_fields: Optional[set[str]] = None) -> None:
    exclude_fields = exclude_fields or set()
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in exclude_fields and key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value for key, value in row.items() if key in fieldnames})


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def utc_timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def run(cmd: Sequence[str]) -> None:
    subprocess.run(list(cmd), check=True)


def run_capture(cmd: Sequence[str]) -> str:
    return subprocess.check_output(list(cmd), text=True)


if __name__ == "__main__":
    raise SystemExit(main())
