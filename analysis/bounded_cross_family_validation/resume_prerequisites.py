"""Continuation prerequisites only. Never log, hash, or persist an HF credential."""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESUME = HERE / "resume"
RESULTS = RESUME / "results"
MODEL_ID = "meta-llama/Llama-3.2-1B"
REVISION = "4e20de362430cd3b72f300e6b0f18e50e7166e08"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def note(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value.rstrip() + "\n", encoding="utf-8")


def log(kind, value):
    RESUME.mkdir(parents=True, exist_ok=True)
    with (RESUME / "commands_and_results.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "kind": kind, **value}, sort_keys=True) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_plan():
    for line in (HERE / "experiment_plan.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split(maxsplit=1)
        if sha(HERE / name) != expected:
            raise RuntimeError("Frozen original plan fingerprint mismatch")
    plan = json.loads((HERE / "experiment_plan.json").read_text(encoding="utf-8"))
    assert plan["model_id"] == MODEL_ID and plan["model_revision"] == REVISION
    assert plan["runtime_dtype"] == "bfloat16"
    assert plan["page_size_tokens"] == 16 and plan["page_budget_per_query_head"] == 8
    assert plan["capacity_ratios"] == [1, 2, 4]
    assert plan["x0_decode_steps"] == 32 and plan["x1_decode_steps"] == 128
    assert plan["semantic_gate"]["absolute_tolerance"] == 0.005
    return plan


def environment():
    conda = Path(r"C:\ProgramData\anaconda3\Scripts\conda.exe")
    discovery = []
    for name in ("python", "conda"):
        proc = subprocess.run(["where.exe", name], capture_output=True, text=True)
        discovery.append({"command": ["where.exe", name], "returncode": proc.returncode,
                          "paths": proc.stdout.strip().splitlines(), "stderr": proc.stderr.strip()})
    proc = subprocess.run([str(conda), "env", "list", "--json"], capture_output=True, text=True)
    # Persist only environment paths, never Conda's broad environment-variable dump.
    prefixes = json.loads(proc.stdout)["envs"] if proc.returncode == 0 else []
    discovery.append({"command": [str(conda), "env", "list", "--json"], "returncode": proc.returncode, "envs": prefixes})
    previous = json.loads((HERE / "results/environment.json").read_text(encoding="utf-8"))
    candidates = {Path(prefix) / "python.exe" for prefix in prefixes}
    candidates.add(Path(previous["executable"]))
    for row in discovery:
        if row["command"] == ["where.exe", "python"]:
            candidates.update(Path(path) for path in row["paths"])
    probe = RESUME / "environment_probe.py"
    def inspect(executable):
        command = [str(executable), "-B", str(probe)]
        try:
            proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=90)
            value = json.loads(proc.stdout.strip().splitlines()[-1]) if proc.returncode == 0 else {
                "python_executable": str(executable), "compatible": False, "probe_returncode": proc.returncode}
            # Import warnings are not needed in the environment record.
            value["command"] = command
            return value
        except Exception as exc:
            return {"python_executable": str(executable), "compatible": False, "error_type": type(exc).__name__}
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        environments = list(pool.map(inspect, sorted(path for path in candidates if path.is_file())))
    compatible = [row for row in environments if row.get("compatible")]
    def rank(row):
        versions = row["imports"]
        return (row["python_executable"].lower() == previous["executable"].lower(),
                versions["torch"]["version"] == previous["packages"]["torch"],
                versions["transformers"]["version"] == previous["packages"]["transformers"])
    selected = max(compatible, key=rank) if compatible else None
    result = {"discovery": discovery, "environments": environments, "selected": selected,
              "status": "ENVIRONMENT_SELECTED" if selected else "EXPERIMENT_ENVIRONMENT_REQUIRES_HUMAN_REVIEW"}
    write_json(RESULTS / "environment_resume_audit.json", result)
    lines = ["# Environment resume audit", "", "Existing environments inspected without package changes.", "",
             "| Python executable | Python | torch | CUDA | CUDA available | transformers | HF Hub | NumPy | Project imports |",
             "|---|---|---|---|---|---|---|---|---|"]
    for row in environments:
        packages = row.get("imports", {})
        version = lambda name: packages.get(name, {}).get("version", "unavailable")
        imports = all(packages.get(name, {}).get("status") == "PASS" for name in ("reference_selector", "reference_sparse_attention", "model_adapter", "page_lifecycle"))
        lines.append(f"| {row['python_executable']} | {row.get('python_version', 'unavailable')} | {version('torch')} | {row.get('torch_cuda_version')} | {row.get('cuda_available')} | {version('transformers')} | {version('huggingface_hub')} | {version('numpy')} | {'PASS' if imports else 'FAIL'} |")
    if selected:
        lines.extend(["", f"Selected environment: `{selected['env_name']}` at `{selected['prefix']}`.",
                      f"Exact Python: `{selected['python_executable']}`.", f"GPU: {selected.get('gpu')}.",
                      "Selection favors the compatible environment matching the previous executable and package versions."])
    else:
        lines.extend(["", result["status"]])
    lines.extend(["", "PATH contained no Python executable. Conda's explicit executable and historical logs supplied candidates.",
                  "No environment was created or upgraded; no packages were installed.",
                  "Exact commands and sanitized results are in resume/commands_and_results.jsonl."])
    note(HERE / "environment_resume_audit.md", "\n".join(lines))
    log("environment_discovery", result)
    print(json.dumps(result))


def authentication():
    from huggingface_hub import HfApi, get_token, hf_hub_download
    env = json.loads((RESULTS / "environment_resume_audit.json").read_text(encoding="utf-8"))
    selected = env["selected"]
    if not selected or Path(sys.executable).resolve() != Path(selected["python_executable"]).resolve():
        raise RuntimeError("Authentication must run under the selected experiment environment")
    token = get_token()
    status = {"token_exists": bool(token), "whoami_success": False, "username": None,
              "model_id": MODEL_ID, "model_revision": REVISION, "config_access": False}
    if not token:
        status["checkpoint"] = "HF_AUTHENTICATION_REQUIRED"
        status["reason"] = "No credential found by selected environment's Hugging Face credential resolver"
    else:
        api = HfApi(token=token)
        try:
            identity = api.whoami()
            status.update(whoami_success=True, username=identity.get("name"))
        except Exception as exc:
            response = getattr(exc, "response", None)
            status.update(checkpoint="HF_ACCESS_STILL_UNAVAILABLE", reason="Stored credential could not authenticate",
                          error_type=type(exc).__name__, http_status=getattr(response, "status_code", None))
        if status["whoami_success"]:
            try:
                config_path = hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=token,
                                              local_dir=RESUME / "model_cache")
                info = api.model_info(MODEL_ID, revision=REVISION)
                if info.sha != REVISION:
                    raise RuntimeError("Exact model revision verification failed")
                config = json.loads(Path(config_path).read_text(encoding="utf-8"))
                status.update(config_access=True, confirmed_revision=info.sha, config_sha256=sha(Path(config_path)),
                              checkpoint="AUTHENTICATION_AND_CONFIG_ACCESS_PASS", config=config)
            except Exception as exc:
                response = getattr(exc, "response", None)
                status.update(checkpoint="HF_ACCESS_STILL_UNAVAILABLE", reason="Authenticated account cannot retrieve the frozen config; token read permissions or gated approval for this account are unresolved",
                              error_type=type(exc).__name__, http_status=getattr(response, "status_code", None))
    # The token never enters a persisted object, exception text, hash or command.
    del token
    write_json(RESULTS / "authentication_status.json", status)
    login_command = f"& '{selected['python_executable']}' -B -c \"from huggingface_hub import login; login()\""
    note(HERE / "authentication_status.md", "# Authentication resume checkpoint\n\n" + status["checkpoint"] +
         "\n\nToken exists: " + str(status["token_exists"]) + "; whoami succeeded: " + str(status["whoami_success"]) +
         "; pinned config access: " + str(status["config_access"]) + ".\n\n" + status.get("reason", "Authenticated exact-revision access verified.") +
         "\n\nNo credential was printed, logged, hashed or copied into experiment outputs.\n\n" +
         ("Secure local login command:\n\n```powershell\n" + login_command + "\n```\n\nDo not paste your Hugging Face token into this chat. Run the command in a local interactive terminal, then reply only AUTHENTICATION_COMPLETE.\n\nScientific execution is paused pending authentication, not failed."
          if status["checkpoint"] == "HF_AUTHENTICATION_REQUIRED" else "See the sanitized JSON for account/access status."))
    write_json(RESUME / "resume_state.json", {"checkpoint": status["checkpoint"], "selected_python": selected["python_executable"],
        "model_id": MODEL_ID, "revision": REVISION, "x0_executed": False, "headroom_inspected": False,
        "original_reports_preserved": True})
    integrity_path = RESULTS / "protected_resume_before.json"
    integrity = json.loads(integrity_path.read_text(encoding="utf-8")) if integrity_path.exists() else {}
    note(HERE / "results/final_resume_report.md", "# Resume checkpoint — 2026-10-02\n\n" +
         status["checkpoint"] + ". This is an authentication checkpoint, not a completed experiment verdict.\n\n" +
         f"Selected environment: {selected['env_name']}; Python: {selected['python_executable']}.\n\n" +
         f"Fixed candidate: {MODEL_ID}; exact revision: {REVISION}.\n\n" +
         "Existing reports and experiment_plan.* are preserved. Model architecture and sources remain unresolved until authenticated config/tokenizer access. X0 and X1 have not run; no headroom has been inspected.\n\n" +
         f"Protected current-CAL content audit: {integrity.get('verdict', 'PENDING')}; files={integrity.get('full_content_files', 'unknown')}; aggregate={integrity.get('content_aggregate_sha256', 'unknown')}; unexpected changes={len(integrity.get('unexpected_modifications', []))}.\n\n" +
         "Scientific execution is paused pending secure authentication. No token was logged, hashed or stored in experiment records; no environment changed; Qwen was not reopened; no alternate checkpoint or family was probed; no paper/evidence was modified; no Runpod was started.\n\n" +
         "Continue from resume/resume_state.json after the user confirms AUTHENTICATION_COMPLETE. Verify whoami and the frozen config before downloading tokenizer or weights.\n\n" +
         "Safe local login command:\n\n```powershell\n" + login_command + "\n```\n\nDo not paste your Hugging Face token into this chat.")
    log("authentication", status)
    print(json.dumps(status))


def integrity():
    import run_experiment as legacy
    old_manifest = HERE / "results/protected_content_after.csv"
    with old_manifest.open(encoding="utf-8", newline="") as handle:
        expected = {row["path"]: (int(row["bytes"]), row["sha256"]) for row in csv.DictReader(handle)}
    # Redirect inherited audit outputs, preserving all prior reports and manifests.
    legacy.RESULTS = RESULTS / "integrity_before"
    legacy.LOGS = RESUME / "integrity_logs"
    legacy.fingerprint("before")
    with (legacy.RESULTS / "protected_content_before.csv").open(encoding="utf-8", newline="") as handle:
        current = {row["path"]: (int(row["bytes"]), row["sha256"]) for row in csv.DictReader(handle)}
    changed = [name for name in sorted(expected.keys() | current.keys()) if expected.get(name) != current.get(name)]
    summary = json.loads((legacy.RESULTS / "protected_audit_before.json").read_text(encoding="utf-8"))
    summary.update(comparison="prior accepted protected content after -> resume before",
                   unexpected_modifications=changed, verdict="CURRENT_CAL_INTEGRITY_FAILURE" if changed else "PASS")
    write_json(RESULTS / "protected_resume_before.json", summary)
    log("protected_resume_before", summary)
    print(json.dumps(summary))
    if changed:
        raise SystemExit(3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True, choices=["environment", "authentication", "integrity"])
    args = parser.parse_args()
    verify_plan()
    log("command", {"argv": sys.argv, "python_executable": sys.executable, "cwd": os.getcwd()})
    {"environment": environment, "authentication": authentication, "integrity": integrity}[args.stage]()


if __name__ == "__main__":
    main()
