"""Isolated, fail-closed local prerequisite audit for bounded external validation.

No scientific stage is allowed while checkpoint access is unresolved. Existing
modules are read without importing them; bytecode is disabled by the CLI.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
LOGS = HERE / "logs"
BASE = "meta-llama/Llama-3.2-1B"
INSTRUCT = "meta-llama/Llama-3.2-1B-Instruct"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def log(kind, value):
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / "audit_events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "kind": kind, **value}, sort_keys=True) + "\n")


def fingerprint(phase):
    """Full content SHA-256 for active paper roots and manifest scientific files.

    A metadata inventory additionally covers every pre-existing workspace file,
    including giant diagnostic archives. It is not called a content checksum.
    """
    if phase == "before" and (RESULTS / "protected_content_before.csv").exists():
        raise RuntimeError("Beginning fingerprint exists; refusing to replace it")
    roots = ["analysis/final_contract_capacity_audit", "analysis/raw_traffic_vs_headroom",
             "analysis/refetch_pressure_regime", "analysis/cross_family_long_context_validation", "papers"]
    protected = set()
    for relative in roots:
        protected.update(p for p in (ROOT / relative).rglob("*") if p.is_file())
    manifest = ROOT / "analysis/final_contract_capacity_audit/protected_input_manifest.csv"
    with manifest.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["integrity_method"] != "metadata_tree_sha256":
                protected.add(ROOT / row["path"])
    protected.update((ROOT / "analysis/quest_reference_trace").glob("*.py"))
    protected.add(ROOT / "analysis/layer_profile_scaleup/results/public_pool_manifest.csv")
    protected.add(ROOT / "analysis/layer_profile_scaleup/results/public_pool_manifest.json")
    protected.add(ROOT / "analysis/layer_profile_scaleup/prepare_public_pool.py")
    protected.add(ROOT / "analysis/layer_profile_scaleup/collect_scale_traces.py")
    protected.add(ROOT / "analysis/layer_profile_scaleup/experiment_plan.json")
    rows = []
    started = time.perf_counter()
    for i, path in enumerate(sorted(protected)):
        stat = path.stat()
        rows.append({"path": path.relative_to(ROOT).as_posix(), "bytes": stat.st_size, "sha256": sha(path)})
        if i % 250 == 0:
            print(f"fingerprint {phase}: {i}/{len(protected)}", flush=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / f"protected_content_{phase}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["path", "bytes", "sha256"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    meta = []
    for path in ROOT.rglob("*"):
        if path.is_file() and HERE not in path.parents:
            stat = path.stat()
            meta.append({"path": path.relative_to(ROOT).as_posix(), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    meta.sort(key=lambda row: row["path"])
    write_json(RESULTS / f"workspace_metadata_{phase}.json", meta)
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    summary = {"phase": phase, "full_content_files": len(rows), "full_content_bytes": sum(r["bytes"] for r in rows),
               "content_aggregate_sha256": hashlib.sha256(canonical).hexdigest(),
               "metadata_files": len(meta), "metadata_bytes": sum(r["bytes"] for r in meta),
               "metadata_aggregate_sha256": hashlib.sha256(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
               "wall_seconds": time.perf_counter() - started}
    if phase == "after":
        with (RESULTS / "protected_content_before.csv").open(encoding="utf-8", newline="") as handle:
            previous = {r["path"]: (int(r["bytes"]), r["sha256"]) for r in csv.DictReader(handle)}
        current = {r["path"]: (r["bytes"], r["sha256"]) for r in rows}
        changed = [key for key in sorted(previous.keys() | current.keys()) if previous.get(key) != current.get(key)]
        previous_meta = {r["path"]: r for r in json.loads((RESULTS / "workspace_metadata_before.json").read_text(encoding="utf-8"))}
        current_meta = {r["path"]: r for r in meta}
        meta_changed = [key for key in sorted(previous_meta.keys() | current_meta.keys()) if previous_meta.get(key) != current_meta.get(key)]
        summary.update(unexpected_content_modifications=changed, unexpected_metadata_modifications=meta_changed,
                       verdict="CURRENT_CAL_INTEGRITY_FAILURE" if changed or meta_changed else "PASS")
    write_json(RESULTS / f"protected_audit_{phase}.json", summary)
    log("fingerprint", summary)
    print(json.dumps(summary), flush=True)
    if summary.get("verdict") == "CURRENT_CAL_INTEGRITY_FAILURE":
        raise SystemExit(3)


def environment():
    import torch
    versions = {}
    for name in ("torch", "transformers", "huggingface_hub", "datasets", "numpy", "safetensors"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    info = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(),
            "packages": versions, "cuda_available": torch.cuda.is_available(),
            "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version()}
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        info["gpu"] = {"name": p.name, "total_memory_bytes": p.total_memory, "capability": [p.major, p.minor],
                       "free_memory_bytes": torch.cuda.mem_get_info()[0], "bf16_supported": torch.cuda.is_bf16_supported()}
        x = torch.arange(16, device="cuda", dtype=torch.bfloat16)
        info["cuda_bf16_sanity"] = {"sum": float(x.float().sum()), "finite": bool(torch.isfinite(x).all())}
        del x
        torch.cuda.empty_cache()
    proc = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free,driver_version", "--format=csv,noheader"], capture_output=True, text=True)
    info["nvidia_smi"] = {"returncode": proc.returncode, "stdout": proc.stdout.strip(), "stderr": proc.stderr.strip()}
    write_json(RESULTS / "environment.json", info)
    log("environment", info)
    print(json.dumps(info), flush=True)


def access():
    from huggingface_hub import HfApi, get_token, hf_hub_download
    token = get_token()
    api = HfApi(token=token)
    report = {"credential_available": bool(token), "candidate_order": [BASE, INSTRUCT], "candidates": []}
    for model_id in (BASE, INSTRUCT):
        entry = {"model_id": model_id}
        try:
            # Revision resolution precedes any checkpoint or outcome inspection.
            info = api.model_info(model_id, files_metadata=True)
            entry.update(revision=info.sha, gated=info.gated, files=[s.rfilename for s in info.siblings])
            assert len(info.sha) == 40
            filenames = {s.rfilename for s in info.siblings}
            weights = "model.safetensors" if "model.safetensors" in filenames else "model.safetensors.index.json"
            entry["required_weight_entry"] = weights
            config_path = hf_hub_download(model_id, "config.json", revision=info.sha, token=token, local_dir=HERE / "model_cache" / model_id.split("/")[-1])
            entry["config"] = json.loads(Path(config_path).read_text(encoding="utf-8"))
            # Check weight access with HEAD before downloading a billion parameters.
            import requests
            headers = {"Authorization": "Bearer " + token} if token else {}
            url = f"https://huggingface.co/{model_id}/resolve/{info.sha}/{weights}"
            response = requests.head(url, headers=headers, allow_redirects=True, timeout=45)
            entry["weight_head_status"] = response.status_code
            entry["accessible"] = response.status_code == 200
        except Exception as exc:
            response = getattr(exc, "response", None)
            # Avoid printing exception text or request headers containing tokens.
            entry.update(accessible=False, error_type=type(exc).__name__, http_status=getattr(response, "status_code", None),
                         reason="Pinned model file retrieval failed under existing local credentials")
        report["candidates"].append(entry)
        log("model_access", entry)
        print(json.dumps(entry), flush=True)
        if entry.get("accessible"):
            report["selected"] = entry
            report["verdict"] = "CHECKPOINT_ACCESS_PASS"
            break
    else:
        report.update(selected=report["candidates"][0], verdict="CROSS_FAMILY_MODEL_UNAVAILABLE")
    write_json(RESULTS / "model_access.json", report)
    print(report["verdict"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["fingerprint-before", "environment", "access", "fingerprint-after"])
    args = parser.parse_args()
    log("command", {"argv": sys.argv, "cwd": os.getcwd(), "python": sys.executable})
    if args.stage.startswith("fingerprint-"):
        fingerprint(args.stage.split("-")[1])
    elif args.stage == "environment":
        environment()
    else:
        access()


if __name__ == "__main__":
    main()
