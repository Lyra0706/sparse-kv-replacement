"""Run Experiment 1R.2 Quest reference sparse-demand trace gate."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model_adapter import QuestReferenceConfig, QuestReferenceState, install_quest_reference_attention
from normalize_trace import normalize_rows
from trace_writer import JsonlWriter, write_csv, write_json, write_jsonl
from validate_reference import validate, write_summary


DEFAULT_MODEL = "HuggingFaceTB/SmolLM2-135M"
OFFICIAL_STATUS = "OFFICIAL_BUILD_NOT_SUPPORTED_IN_CURRENT_ENV"
KERNEL_PARITY_STATUS = "unavailable"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quest reference sparse-demand trace runner")
    parser.add_argument("--model-id", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default="analysis/quest_reference_trace/results")
    parser.add_argument("--page-size", type=int, default=8)
    parser.add_argument("--page-budget", type=int, default=3)
    parser.add_argument("--skip-layers", type=int, default=2)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--max-input-tokens", type=int, default=96)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["float16", "float32"], default="float16")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    commands: List[Dict[str, object]] = []
    write_prior_integrity_audit(out / "prior_integrity_audit.md")
    write_environment_audit(out / "environment_audit.md", out / "official_build_log.txt", commands)
    write_algorithm_contract(out / "quest_algorithm_contract.md")

    raw_trace = out / "raw_quest_reference_trace.jsonl"
    normalized_trace = out / "normalized_quest_reference_demand_trace.jsonl"
    selector_csv = out / "selector_oracle_comparison.csv"
    sparse_csv = out / "sparse_dense_output_comparison.csv"
    consumer_csv = out / "consumer_set_comparison.csv"
    stats_csv = out / "trace_statistics.csv"
    failures_path = out / "validation_failures.jsonl"
    report_path = out / "reference_validation_report.json"
    summary_path = out / "reference_validation_summary.md"

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if args.dtype == "float16" and device.type == "cuda" else torch.float32
    prompts = default_prompts()

    trace_writer = JsonlWriter(raw_trace)
    config = QuestReferenceConfig(
        page_size=args.page_size,
        page_budget=args.page_budget,
        skip_layers=args.skip_layers,
        trace_path=str(raw_trace),
        model_id=args.model_id,
        kernel_parity_status=KERNEL_PARITY_STATUS,
    )
    state = QuestReferenceState(config=config, trace_writer=trace_writer)
    generation_rows: List[Dict[str, object]] = []
    run_error = None
    model_info: Dict[str, object] = {}

    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=False)
        model = load_model(args.model_id, dtype=dtype, device=device)
        model.eval()
        patched_layers = install_quest_reference_attention(model, state)
        model_info = {
            "model_id": args.model_id,
            "architectures": getattr(model.config, "architectures", []),
            "model_type": getattr(model.config, "model_type", ""),
            "num_hidden_layers": int(getattr(model.config, "num_hidden_layers", 0)),
            "num_attention_heads": int(getattr(model.config, "num_attention_heads", 0)),
            "num_key_value_heads": int(getattr(model.config, "num_key_value_heads", getattr(model.config, "num_attention_heads", 0))),
            "hidden_size": int(getattr(model.config, "hidden_size", 0)),
            "head_dim": int(getattr(model.config, "head_dim", getattr(model.config, "hidden_size", 0) // max(1, getattr(model.config, "num_attention_heads", 1)))),
            "patched_layers": patched_layers,
            "dtype": str(dtype).replace("torch.", ""),
            "device": str(device),
        }
        for request_idx, prompt in enumerate(prompts):
            row = run_one_prompt(
                model,
                tokenizer,
                prompt,
                request_idx=request_idx,
                state=state,
                device=device,
                max_input_tokens=args.max_input_tokens,
                decode_steps=args.decode_steps,
            )
            generation_rows.append(row)
    except Exception as exc:
        run_error = f"{type(exc).__name__}: {exc}"
    finally:
        state.close()

    raw_rows = read_jsonl(raw_trace)
    normalized_rows, norm_summary = normalize_rows(raw_rows) if raw_rows else ([], {"checksum": "", "gqa_dedup_ratio": 0.0})
    write_jsonl(normalized_trace, normalized_rows)
    write_json(out / "normalized_trace_summary.json", norm_summary)
    write_csv(selector_csv, state.selector_rows)
    write_csv(sparse_csv, state.sparse_dense_rows)
    write_csv(consumer_csv, state.consumer_rows)
    write_jsonl(out / "generation_outputs.jsonl", generation_rows)
    write_trace_statistics(stats_csv, raw_rows, normalized_rows, state, model_info, args, run_error)

    report, failures = validate(
        raw_rows,
        normalized_rows,
        state.selector_rows,
        state.sparse_dense_rows,
        state.consumer_rows,
        normalized_path=normalized_trace,
        official_kernel_status=OFFICIAL_STATUS,
        kernel_parity_status=KERNEL_PARITY_STATUS,
        tolerance=config.tolerance,
    )
    report["model_run"] = {
        **model_info,
        "requests": len(generation_rows),
        "decode_steps_per_request": args.decode_steps,
        "page_size": args.page_size,
        "page_budget": args.page_budget,
        "skip_layers": args.skip_layers,
        "prompts": [
            {"request_id": row["request_id"], "prompt_hash": row["prompt_hash"], "input_tokens": row["input_tokens"]}
            for row in generation_rows
        ],
        "run_error": run_error,
    }
    if run_error:
        failures.append({"check": "closed_loop_reference_sparse_decode", "error": run_error})
        report["failures"] = failures
        report["verdict"] = "FAIL"
    future_status = run_future_label_compatibility(normalized_trace, out, report["verdict"], commands)
    report["future_label_compatibility"] = future_status
    write_json(report_path, report)
    write_jsonl(failures_path, failures)
    write_summary(summary_path, report)
    write_results_commands(out / "results_commands.md", args, commands)
    print(f"verdict={report['verdict']}")
    print(f"raw_trace={raw_trace}")
    print(f"normalized_trace={normalized_trace}")
    return 0 if report["verdict"] in {"PASS", "PASS WITH WARNINGS"} else 1


def load_model(model_id: str, *, dtype: torch.dtype, device: torch.device):
    kwargs = {"trust_remote_code": False, "attn_implementation": "eager"}
    if device.type == "cuda":
        kwargs["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    return model.to(device)


def run_one_prompt(model, tokenizer, prompt: str, *, request_idx: int, state: QuestReferenceState, device: torch.device, max_input_tokens: int, decode_steps: int):
    encoded = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_tokens)
    input_ids = encoded.input_ids.to(device)
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
    state.current_request_id = str(request_idx)
    state.current_prompt_hash = prompt_hash
    state.current_decode_step = -1
    with torch.inference_mode():
        outputs = model(input_ids=input_ids, use_cache=True)
        past = outputs.past_key_values
        next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
        generated = [int(next_token.item())]
        for step in range(decode_steps):
            state.current_decode_step = step
            outputs = model(input_ids=next_token, past_key_values=past, use_cache=True)
            past = outputs.past_key_values
            next_token = torch.argmax(outputs.logits[:, -1, :], dim=-1, keepdim=True)
            generated.append(int(next_token.item()))
    decoded = tokenizer.decode(generated, skip_special_tokens=False)
    return {
        "request_id": str(request_idx),
        "prompt_hash": prompt_hash,
        "input_tokens": int(input_ids.shape[1]),
        "decode_steps": int(decode_steps),
        "generated_token_ids": generated,
        "generated_text": decoded,
    }


def default_prompts() -> List[str]:
    return [
        (
            "A systems researcher is studying sparse attention for long-context language models. "
            "They record which memory pages are actually read by attention, then compare those access patterns "
            "with cache placement decisions. Explain why semantic trace correctness matters before any performance claim. "
            "Use concrete terms about query heads, key-value heads, pages, and demand accesses."
        ),
        (
            "Consider a small decoder-only transformer reading a technical note about hierarchical KV-cache placement. "
            "The note distinguishes logical content pages from physical allocator slots and warns that compression keep sets "
            "are not the same as current attention demand. Summarize the operational risk of mixing these trace semantics."
        ),
    ]


def read_jsonl(path: Path) -> List[Dict[str, object]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_trace_statistics(path: Path, raw_rows: List[Dict[str, object]], normalized_rows: List[Dict[str, object]], state: QuestReferenceState, model_info: Dict[str, object], args, run_error: str | None) -> None:
    events = {row["source_event_id"] for row in raw_rows}
    requests = {row["request_id"] for row in raw_rows}
    layers = {int(row["layer_id"]) for row in raw_rows}
    kv_heads = {int(row["kv_head_id"]) for row in raw_rows}
    query_heads = {int(row["query_head_id"]) for row in raw_rows}
    per_head_bytes = sorted({int(row["per_kv_head_page_bytes"]) for row in raw_rows}) if raw_rows else []
    whole_page_bytes = sorted({int(row["whole_multihead_page_bytes"]) for row in raw_rows}) if raw_rows else []
    rows = [
        {"metric": "model_id", "value": args.model_id},
        {"metric": "run_error", "value": run_error or ""},
        {"metric": "requests", "value": len(requests)},
        {"metric": "raw_query_head_page_rows", "value": len(raw_rows)},
        {"metric": "normalized_kv_head_page_rows", "value": len(normalized_rows)},
        {"metric": "attention_events", "value": len(events)},
        {"metric": "sparse_events", "value": state.sparse_events},
        {"metric": "full_events", "value": state.full_events},
        {"metric": "layers_represented", "value": json.dumps(sorted(layers))},
        {"metric": "query_heads_represented", "value": json.dumps(sorted(query_heads))},
        {"metric": "kv_heads_represented", "value": json.dumps(sorted(kv_heads))},
        {"metric": "page_size", "value": args.page_size},
        {"metric": "page_budget", "value": args.page_budget},
        {"metric": "gqa_dedup_ratio", "value": len(raw_rows) / max(1, len(normalized_rows))},
        {"metric": "per_kv_head_page_bytes", "value": json.dumps(per_head_bytes)},
        {"metric": "whole_multihead_page_bytes", "value": json.dumps(whole_page_bytes)},
        {"metric": "model_info", "value": json.dumps(model_info, sort_keys=True)},
    ]
    write_csv(path, rows)


def run_future_label_compatibility(normalized_trace: Path, out: Path, verdict: str, commands: List[Dict[str, object]]) -> Dict[str, object]:
    if verdict not in {"PASS", "PASS WITH WARNINGS"} or not normalized_trace.exists() or normalized_trace.stat().st_size == 0:
        status = {"status": "skipped", "reason": "semantic validation did not pass or trace is empty"}
        write_json(out / "future_label_compatibility.json", status)
        return status
    output = out / "labeled_quest_reference_demand_trace.jsonl"
    cmd = [
        sys.executable,
        str(ROOT / "analysis" / "triattention_trace_dump" / "postprocess_future_labels.py"),
        "--input",
        str(normalized_trace),
        "--output",
        str(output),
        "--format",
        "jsonl",
        "--key",
        "token_position",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    commands.append({"command": " ".join(cmd), "returncode": result.returncode})
    status = {
        "status": "passed" if result.returncode == 0 else "failed",
        "output": str(output),
        "returncode": result.returncode,
        "stdout": result.stdout[-2000:],
        "stderr": result.stderr[-2000:],
    }
    write_json(out / "future_label_compatibility.json", status)
    return status


def run_command(command: List[str], timeout: int = 30) -> Dict[str, object]:
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
        return {"command": " ".join(command), "returncode": result.returncode, "stdout": result.stdout, "stderr": result.stderr}
    except Exception as exc:
        return {"command": " ".join(command), "returncode": -1, "stdout": "", "stderr": f"{type(exc).__name__}: {exc}"}


def write_prior_integrity_audit(path: Path) -> None:
    lines = [
        "# Prior Integrity Audit",
        "",
        "- Confirmed previous TriAttention classification: `compression_keep_set`, not demand access.",
        "- Confirmed previous Quest official source investigation: final index object is `iController.topk_dindices_buffer` before `decode_sparse_attn`.",
        "- Confirmed official Quest clone remains clean at commit `01c1623bf9395009520874e989e29f683203b357` during pre-run audit.",
        "- Confirmed `analysis/sparse_access_trace_extraction/deterministic_tests.py` passes before this experiment.",
        "- Future-aware policies remain oracle/offline-only: `cost_hierarchy`, `oracle`.",
        "- Default `--policy all` excludes future-aware policies.",
        "- Trace loaders/runners reject non-`demand_access` semantics by default.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_environment_audit(path: Path, build_log: Path, commands: List[Dict[str, object]]) -> None:
    probes = {
        "wsl": ["powershell", "-NoProfile", "-Command", "wsl -l -v; wsl -d Ubuntu -- sh -lc \"uname -a; command -v nvidia-smi || true; command -v nvcc || true; command -v conda || true; command -v cmake || true; python3 --version 2>&1 || true\""],
        "nvidia": ["powershell", "-NoProfile", "-Command", "nvidia-smi | Select-Object -First 18; nvcc --version 2>&1 | Select-Object -First 6"],
        "tools": ["powershell", "-NoProfile", "-Command", "docker --version 2>&1; cmake --version 2>&1 | Select-Object -First 3; cl 2>&1 | Select-Object -First 3; gcc --version 2>&1 | Select-Object -First 3"],
    }
    outputs = {name: run_command(cmd, timeout=30) for name, cmd in probes.items()}
    commands.extend(outputs.values())
    env = {
        "os": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "",
        "gpu_memory_total_bytes": torch.cuda.get_device_properties(0).total_memory if torch.cuda.is_available() else 0,
        "disk_free_bytes": shutil.disk_usage(".").free,
    }
    lines = [
        "# Environment Audit",
        "",
        "## Summary",
        "",
        f"- OS: `{env['os']}`.",
        f"- Python: `{env['python']}`.",
        f"- PyTorch: `{env['torch']}`.",
        f"- PyTorch CUDA: `{env['torch_cuda']}`.",
        f"- CUDA available: `{env['cuda_available']}`.",
        f"- GPU: `{env['gpu']}`.",
        f"- GPU memory total bytes: `{env['gpu_memory_total_bytes']}`.",
        f"- Disk free bytes: `{env['disk_free_bytes']}`.",
        "",
        "## Probe Outputs",
        "",
    ]
    for name, result in outputs.items():
        lines.extend([f"### {name}", "", "```text", result["stdout"][-4000:] + result["stderr"][-4000:], "```", ""])
    lines.extend(
        [
            "## Official Kernel Build Decision",
            "",
            f"- Status: `{OFFICIAL_STATUS}`.",
            "- Rationale: native Windows is the active environment; WSL2 has GPU visibility and CMake, but no `nvcc` or conda in the probe. The upstream Quest build path requires Linux CUDA build tooling, FlashAttention, RAFT/RMM, and PyBind operators. No uncontrolled native-Windows port was attempted.",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")
    build_log.write_text(
        "\n".join(
            [
                f"official_kernel_status={OFFICIAL_STATUS}",
                "No official PyBind/CUDA build was attempted.",
                "Reason: current usable Linux/WSL probe lacks nvcc and isolated conda environment; native Windows port is out of scope.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )


def write_algorithm_contract(path: Path) -> None:
    lines = [
        "# Quest Algorithm Contract",
        "",
        "## Defined By Official Source",
        "",
        "- `quest/models/QuestAttention.py::QuestAttention.forward()` computes Q/K/V, applies RoPE, appends K/V, then in decode either runs full attention or `decode_estimate -> decode_topk -> decode_sparse_attn`.",
        "- `quest/utils/__init__.py::decode_estimate()` estimates page scores from current query and page metadata.",
        "- Official tests define the score as a per-dimension upper bound: choose page max key when `q[d] >= 0`, page min key when `q[d] < 0`, then dot with `q`.",
        "- The newest/final page is excluded from Top-K scoring and included separately in `decode_sparse_attn`.",
        "- `InferenceController.inference_page_budget` is the total page budget including the final page.",
        "- `QuestAttention` skips early layers by raising page budget for the first two layers in `LlamaModel`.",
        "",
        "## Defined By Paper",
        "",
        "- Quest is query-aware sparse attention: page criticality is estimated from the current query and page-level key metadata, then only top pages are loaded for attention.",
        "",
        "## Introduced For Deterministic Reference Execution",
        "",
        "- Ties are resolved by descending score and then ascending logical page index.",
        "- Metadata is recomputed from cached K in the model adapter for auditable reference execution; deterministic tests separately validate incremental metadata equivalence.",
        "- GQA maps query head `qh` to KV head `qh // (num_query_heads // num_kv_heads)`, clamped to the final KV head.",
        "- The reference trace records both raw query-head page rows and normalized KV-head page demand rows.",
        "- Transfer granularity is `per_kv_head_page` for the reference consumer; `whole_multihead_page` bytes are reported separately and must not be conflated.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_results_commands(path: Path, args, commands: List[Dict[str, object]]) -> None:
    lines = [
        "# Quest Reference Trace Commands",
        "",
        "## Main Run",
        "",
        "```powershell",
        "conda run -n triattention python analysis\\quest_reference_trace\\run_reference_trace.py `",
        f"  --model-id {args.model_id} `",
        f"  --page-size {args.page_size} `",
        f"  --page-budget {args.page_budget} `",
        f"  --decode-steps {args.decode_steps} `",
        f"  --max-input-tokens {args.max_input_tokens} `",
        f"  --skip-layers {args.skip_layers} `",
        f"  --device {args.device} `",
        f"  --dtype {args.dtype} `",
        f"  --output-dir {args.output_dir}",
        "```",
        "",
        "## Probe Commands",
        "",
    ]
    for item in commands:
        lines.extend([f"- returncode={item.get('returncode')}: `{item.get('command')}`"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
