"""Resolve gated metadata and outcome-blind sources without changing the old plan."""
from __future__ import annotations
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from resume_prerequisites import HERE, ROOT, RESUME, RESULTS, MODEL_ID, REVISION, sha, write_json, note, log, verify_plan


def digest_text(value):
    return hashlib.sha256(value.encode()).hexdigest()


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    plan = verify_plan()
    auth = json.loads((RESULTS / "authentication_status.json").read_text())
    assert auth["config_access"] and auth["confirmed_revision"] == REVISION
    integrity = json.loads((RESULTS / "protected_resume_before.json").read_text())
    assert integrity["verdict"] == "PASS"
    addendum = HERE / "experiment_plan_resume_addendum.json"
    if addendum.exists():
        for line in (HERE / "experiment_plan_resume_addendum.sha256").read_text().splitlines():
            expected, name = line.split(maxsplit=1)
            assert sha(HERE / name) == expected
        print("RESUME_PLAN_ALREADY_FROZEN", flush=True)
        return
    # Preserve replaced header-only/access-blocked records, including old X0 files.
    original_paths = [HERE / "selected_sources.csv"] + list((HERE / "results").glob("*"))
    archive = RESUME / "prior_access_records"
    archive_rows = []
    for source in original_paths:
        if source.is_file() and source.name != "final_resume_report.md":
            relative = source.relative_to(HERE)
            destination = archive / relative
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
            assert sha(source) == sha(destination)
            archive_rows.append({"path": relative.as_posix(), "sha256": sha(destination)})
    write_json(RESUME / "prior_access_records_manifest.json", archive_rows)
    model_dir = RESUME / "model_cache"
    for filename in ["tokenizer_config.json", "tokenizer.json", "special_tokens_map.json", "generation_config.json"]:
        hf_hub_download(MODEL_ID, filename, revision=REVISION, local_dir=model_dir)
        print("pinned metadata available: " + filename, flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
    config = auth["config"]
    assert config["model_type"] == "llama"
    qh, kvh = int(config["num_attention_heads"]), int(config["num_key_value_heads"])
    assert qh % kvh == 0
    architecture = {"layers": int(config["num_hidden_layers"]), "query_heads": qh, "kv_heads": kvh,
                    "hidden_size": int(config["hidden_size"]), "head_dim": int(config["head_dim"]),
                    "gqa_group_size": qh // kvh, "native_context_limit": int(config["max_position_embeddings"]),
                    "model_type": config["model_type"], "rope_theta": config["rope_theta"], "rope_scaling": config["rope_scaling"]}
    assert config["hidden_size"] == qh * architecture["head_dim"]
    assert architecture["native_context_limit"] >= 16384 + plan["x1_decode_steps"]
    # Use accepted primary-test sources only; neither outcomes nor old tokenized IDs.
    pool_path = ROOT / "analysis/layer_profile_scaleup/results/public_pool_manifest.json"
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    split_path = ROOT / "analysis/layer_profile_scaleup/results/split_manifest.csv"
    with split_path.open(encoding="utf-8", newline="") as handle:
        accepted = {row["pool_id"] for row in csv.DictReader(handle)
                    if row["partition"] == "test" and row["primary_frozen_test"] == "1"}
    provenance = ROOT / "analysis/promotion_regret_characterization/results_v3/data_provenance"
    template_manifest = json.loads((provenance / "prompt_template_manifest.json").read_text(encoding="utf-8"))
    datasets = {}
    for dataset, entry in pool["raw_dataset_files"].items():
        path = ROOT / entry["path"]
        assert sha(path) == entry["sha256"]
        datasets[dataset] = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    candidates = []
    prompt_material = {}
    for item in pool["requests"]:
        if item["pool_id"] not in accepted:
            continue
        dataset = item["dataset"]
        row = datasets[dataset][int(item["source_row_index"])]
        assert digest_text(json.dumps(row, sort_keys=True, ensure_ascii=False)) == item["source_row_checksum"]
        assert str(row["_id"]) == item["public_id"]
        template = template_manifest["templates"][dataset]["template"]
        formatted = template.format(**row)
        original_ids = tokenizer(formatted, add_special_tokens=False).input_ids
        _, suffix_template = template.split("{context}", 1)
        suffix = suffix_template.format(**{**row, "context": ""})
        suffix_ids = tokenizer(suffix, add_special_tokens=False).input_ids
        candidate = {"source_id": item["public_id"], "pool_id": item["pool_id"], "workload": dataset,
                     "public_id": item["public_id"], "workload_class": item["workload_class"],
                     "source_row_checksum": item["source_row_checksum"], "source_row_index": item["source_row_index"],
                     "available_input_tokens": len(original_ids), "suffix_tokens": len(suffix_ids),
                     "supports_4K": int(len(original_ids) >= 4096), "supports_8K": int(len(original_ids) >= 8192),
                     "supports_16K": int(len(original_ids) >= 16384)}
        candidates.append(candidate)
        prompt_material[item["pool_id"]] = (original_ids, suffix_ids, digest_text(formatted))
    eligible_x0 = [row for row in candidates if row["supports_4K"]]
    x0 = min(eligible_x0, key=lambda row: (row["workload"], row["public_id"]))
    selected = []
    for workload in plan["source_selection"]["workloads"]:
        eligible = sorted([row for row in candidates if row["workload"] == workload and row["supports_8K"]],
                          key=lambda row: (-row["available_input_tokens"], row["public_id"]))
        selected.extend(eligible[:2])
    remaining = sorted([row for row in candidates if row["supports_8K"] and row not in selected],
                       key=lambda row: (-row["available_input_tokens"], row["workload"], row["public_id"]))
    selected.extend(remaining[:max(0, 6-len(selected))])
    assert len({row["public_id"] for row in selected}) == len(selected) <= 6
    def build_input(row, target):
        original, suffix, prompt_hash = prompt_material[row["pool_id"]]
        assert len(original) >= target and len(suffix) < target
        ids = original[:target-len(suffix)] + suffix
        assert len(ids) == target
        return {"target_input_tokens": target, "actual_input_tokens": len(ids), "input_ids": ids,
                "input_ids_sha256": digest_text(json.dumps(ids, separators=(",", ":"))),
                "formatted_prompt_sha256": prompt_hash, "instruction_suffix_preserved": ids[-len(suffix):] == suffix}
    requests = {row["pool_id"]: {**row, "inputs": {str(n): build_input(row, n) for n in [4096,8192,16384]
                                               if row["available_input_tokens"] >= n}} for row in selected}
    if x0["pool_id"] not in requests:
        requests[x0["pool_id"]] = {**x0, "inputs": {"4096": build_input(x0, 4096)}}
    write_json(RESUME / "frozen_source_inputs.json", {"x0_pool_id": x0["pool_id"], "x1_pool_ids": [r["pool_id"] for r in selected],
               "requests": requests, "model_revision": REVISION, "tokenizer_revision": REVISION})
    fields = list(candidates[0])
    write_csv(RESULTS / "source_eligibility_audit.csv", candidates, fields)
    selected_rows = [{**row, "actual_4096_tokens": 4096, "actual_8192_tokens": 8192,
                      "actual_16384_tokens": 16384 if row["supports_16K"] else "", "selection_status": "FROZEN_PRE_RESULT"} for row in selected]
    selected_fields = ["source_id","pool_id","workload","public_id","available_input_tokens","actual_4096_tokens","actual_8192_tokens","actual_16384_tokens","selection_status"]
    write_csv(HERE / "selected_sources.csv", selected_rows, selected_fields)
    model_files = [{"file": filename, "sha256": sha(model_dir / filename)} for filename in ["config.json","tokenizer_config.json","tokenizer.json","special_tokens_map.json","generation_config.json"]]
    resolved = {"wording": "plan frozen before headroom inspection", "original_plan_sha256": sha(HERE / "experiment_plan.json"),
                "model_id": MODEL_ID, "model_revision": REVISION, "tokenizer_revision": REVISION,
                "architecture": architecture, "k_bound": qh * 8, "capacities": [qh*8*n for n in [1,2,4]],
                "per_kv_head_page_bytes": 2 * 16 * architecture["head_dim"] * 2,
                "tokenizer_metadata": {"class": type(tokenizer).__name__, "model_max_length": tokenizer.model_max_length,
                    "vocab_size": len(tokenizer), "bos_token_id": tokenizer.bos_token_id, "eos_token_id": tokenizer.eos_token_id, "add_special_tokens": False},
                "metadata_files": model_files, "x0_source": x0, "x1_sources": selected_rows,
                "source_inputs_sha256": sha(RESUME / "frozen_source_inputs.json"), "selected_sources_sha256": sha(HERE / "selected_sources.csv"),
                "source_pool_sha256": sha(pool_path), "split_manifest_sha256": sha(split_path),
                "immutable_scientific_fields": {key:plan[key] for key in ["runtime_dtype","page_size_tokens","page_budget_per_query_head","full_layers","x0_decode_steps","x1_decode_steps","capacity_ratios","semantic_gate","source_selection","replay","x1_fixed_semantic_positions"]},
                "execution_ready": True, "semantic_or_headroom_execution_preceded_resolution": False}
    write_json(addendum, resolved)
    note(HERE / "experiment_plan_resume_addendum.md", "# Resume plan addendum\n\n**plan frozen before headroom inspection**.\n\nThe original experiment_plan.* is unchanged. These fields were unresolved during the prior access-blocked run and were resolved after gated access was granted, before semantic or headroom execution.\n\n" + json.dumps({"architecture":architecture,"K_bound":qh*8,"capacities":resolved["capacities"],"X0":x0["pool_id"],"X1":[r["pool_id"] for r in selected]},indent=2) + "\n\nSource ranking uses genuine untruncated Llama-tokenized prompt lengths and public IDs from the accepted primary-test pool only. No padding, repetition, synthetic concatenation or outcome-based selection. Actual 16K anchors comprise only eligible sources; ineligible sources retain paired 4K/8K inputs.")
    note(HERE / "experiment_plan_resume_addendum.sha256", "\n".join(f"{sha(HERE / name)}  {name}" for name in ["experiment_plan_resume_addendum.json","experiment_plan_resume_addendum.md","selected_sources.csv","resume/frozen_source_inputs.json"]))
    note(HERE / "model_access_resume_addendum.md", "# Model access resume addendum\n\nThese fields were unresolved during the prior access-blocked run and were resolved after gated access was granted, before semantic or headroom execution.\n\nAuthenticated account: " + auth["username"] + ". Exact frozen revision verified: " + REVISION + ".\n\n" + json.dumps(architecture,indent=2) + f"\n\nLegal inherited selector bound: QH*page_budget = {qh}*8 = {qh*8}. Each query head selects at most 8 pages; GQA unions cannot exceed their sum. Newest-page overlaps may make this conservative; it remains the inherited normalization. No observed demand peak was used. Transfer bytes per KV-head page: {resolved['per_kv_head_page_bytes']}.\n\nTokenizer files fetched at the identical revision; their checksums are sealed in the addendum. No credential is stored here.")
    write_json(RESUME / "resume_state.json", {"checkpoint":"MODEL_AND_SOURCE_PLAN_FROZEN","selected_python":sys.executable,
        "model_id":MODEL_ID,"revision":REVISION,"x0_executed":False,"headroom_inspected":False,
        "addendum_sha256":sha(addendum)})
    log("model_and_sources_frozen", {"architecture":architecture,"k_bound":qh*8,"x0":x0,"x1":selected_rows,"addendum_sha256":sha(addendum)})
    print(json.dumps({"architecture":architecture,"k_bound":qh*8,"x0":x0,"selected":selected_rows}),flush=True)


if __name__ == "__main__":
    log("command",{"argv":sys.argv,"python":sys.executable})
    main()
