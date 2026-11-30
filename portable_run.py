"""Verify and use a separately mounted CAL Evidence Archive.

Evidence is copied into a new, isolated work directory; this source tree and
the mounted archive are never written by data-bound workflows.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
LEVELS = ("LEVEL_1_REPLAY_READY", "LEVEL_2_TRACE_COMPLETE", "LEVEL_3_FULL_CURRENT_EVIDENCE")
REQUIRED_COLUMNS = {"path", "size_bytes", "level_added", "planned_package_member"}


class EvidenceError(ValueError):
    pass


def evidence_root(explicit: str | Path | None, environ: dict[str, str] | None = None) -> Path:
    environment = os.environ if environ is None else environ
    value = explicit or environment.get("KV_CACHE_EVIDENCE_ROOT")
    if not value:
        raise EvidenceError("Evidence required: pass --evidence-root PATH or set KV_CACHE_EVIDENCE_ROOT")
    root = Path(value).expanduser().resolve()
    if not root.is_dir():
        raise EvidenceError(f"evidence root is not a directory: {root}")
    return root


def _relative(value: str) -> Path:
    text = value.replace("\\", "/")
    path = Path(text)
    if not text or text.startswith("/") or ":" in text or any(part in ("", ".", "..") for part in text.split("/")):
        raise EvidenceError(f"unsafe evidence path: {value}")
    return path


def layout(path: Path = HERE / "configs" / "evidence_layout.json") -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise EvidenceError(f"cannot read evidence layout: {error}") from error
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise EvidenceError("unsupported evidence layout schema")
    if value.get("levels") != {
        "LEVEL_1_REPLAY_READY": "level_1_replay_ready",
        "LEVEL_2_TRACE_COMPLETE": "level_2_trace_complete",
        "LEVEL_3_FULL_CURRENT_EVIDENCE": "level_3_full_current_evidence",
    }:
        raise EvidenceError("malformed evidence layout levels")
    if value.get("manifest") != "EVIDENCE_MANIFEST.csv" or value.get("checksums") != "SHA256SUMS.txt":
        raise EvidenceError("malformed evidence layout metadata filenames")
    locations = value.get("logical_locations")
    if not isinstance(locations, dict) or not locations:
        raise EvidenceError("malformed evidence layout logical locations")
    for location in locations.values():
        if not isinstance(location, str):
            raise EvidenceError("malformed evidence layout logical location")
        _relative(location)
    return value


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checksums(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise EvidenceError(f"missing evidence checksum list: {path}")
    output: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if len(line) < 67 or line[64:66] != "  ":
            raise EvidenceError("malformed SHA256SUMS.txt line")
        digest, member = line[:64].lower(), line[66:]
        if len(digest) != 64 or any(ch not in "0123456789abcdef" for ch in digest):
            raise EvidenceError("malformed SHA-256 in SHA256SUMS.txt")
        member = _relative(member).as_posix()
        if member in output:
            raise EvidenceError(f"duplicate checksum entry: {member}")
        output[member] = digest
    return output


def verify_archive(root: Path, required_level: str = LEVELS[0], *, config: dict | None = None) -> list[dict[str, str]]:
    if required_level not in LEVELS:
        raise EvidenceError(f"unknown evidence level: {required_level}")
    spec = layout() if config is None else config
    manifest = root / spec["manifest"]
    if not manifest.is_file():
        raise EvidenceError(f"missing evidence manifest: {manifest}")
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not REQUIRED_COLUMNS.issubset(reader.fieldnames or []):
            raise EvidenceError(f"evidence manifest missing columns: {sorted(REQUIRED_COLUMNS - set(reader.fieldnames or []))}")
        all_rows = list(reader)
    if not all_rows:
        raise EvidenceError("evidence manifest is empty")
    sums = _checksums(root / spec["checksums"])
    selected: list[dict[str, str]] = []
    seen: set[str] = set()
    for row in all_rows:
        level = row["level_added"]
        if level not in LEVELS:
            raise EvidenceError(f"unknown level in evidence manifest: {level}")
        source = _relative(row["path"]).as_posix()
        member = _relative(row["planned_package_member"]).as_posix()
        if member != f"{spec['levels'][level]}/{source}":
            raise EvidenceError(f"archive member does not match planned CAL layout: {member}")
        if member in seen:
            raise EvidenceError(f"duplicate archive member: {member}")
        seen.add(member)
        if LEVELS.index(level) > LEVELS.index(required_level):
            continue
        file = root / member
        if not file.is_file() or file.is_symlink():
            raise EvidenceError(f"missing or linked {level} evidence: {member}")
        try:
            expected_size = int(row["size_bytes"])
        except (TypeError, ValueError) as error:
            raise EvidenceError(f"invalid size for {member}") from error
        if file.stat().st_size != expected_size:
            raise EvidenceError(f"evidence size mismatch: {member}")
        expected_hash = sums.get(member)
        if not expected_hash:
            raise EvidenceError(f"missing full SHA-256 for evidence: {member}")
        if _hash(file) != expected_hash:
            raise EvidenceError(f"evidence SHA-256 mismatch: {member}")
        selected.append(row)
    if not selected:
        raise EvidenceError(f"no {required_level} evidence in manifest")
    return selected


def materialize(root: Path, rows: list[dict[str, str]], work_root: Path) -> Path:
    destination = work_root.expanduser().resolve()
    source = HERE.resolve()
    if destination == source or source in destination.parents or destination in source.parents:
        raise EvidenceError("--work-root must be outside the GitHub source tree")
    if destination.exists():
        raise EvidenceError(f"work root already exists; refusing to overwrite: {destination}")
    destination.mkdir(parents=True)
    embedded_evidence = (
        Path("analysis/layer_profile_scaleup/event_caches"),
        Path("analysis/layer_profile_scaleup/traces"),
        Path("analysis/bounded_cross_family_validation/runpod_return"),
    )
    archive_paths = {_relative(row["path"]) for row in rows}
    for file in source.rglob("*"):
        relative = file.relative_to(source)
        if any(relative == path or path in relative.parents for path in embedded_evidence):
            continue
        if relative in archive_paths and any(part in {"results", "checkpoints"} for part in relative.parts):
            continue
        if file.is_file() and not any(part in {"__pycache__", ".pytest_cache", ".git"} for part in relative.parts):
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(file, target)
    for row in rows:
        target = destination / _relative(row["path"])
        if target.exists():
            if _hash(target) != _hash(root / _relative(row["planned_package_member"])):
                raise EvidenceError(f"evidence differs from public sealed config: {row['path']}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / _relative(row["planned_package_member"]), target)
    return destination


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "replay", "capacity", "raw-headroom"))
    parser.add_argument("--evidence-root")
    parser.add_argument("--level", choices=LEVELS)
    parser.add_argument("--work-root", type=Path)
    args = parser.parse_args(argv)
    minimum = LEVELS[0]
    requested = args.level or minimum
    if LEVELS.index(requested) < LEVELS.index(minimum):
        parser.error(f"{args.command} requires at least {minimum}")
    try:
        root = evidence_root(args.evidence_root)
        rows = verify_archive(root, requested)
        print(f"evidence_verified={len(rows)} level={requested} root={root}", flush=True)
        if args.command == "verify":
            return 0
        if not args.work_root:
            raise EvidenceError("data-bound command requires --work-root (new path outside source tree)")
        work = materialize(root, rows, args.work_root)
        if args.command == "replay":
            command = [sys.executable, "analysis/final_contract_capacity_audit/run_experiment.py", "--stage", "contract", "--stage", "capacity"]
        elif args.command == "capacity":
            command = [sys.executable, "analysis/final_contract_capacity_audit/run_experiment.py", "--stage", "contract", "--stage", "capacity"]
        elif args.command == "raw-headroom":
            command = [sys.executable, "portable_raw_headroom.py"]
        print(f"canonical_command={' '.join(command)} work_root={work}", flush=True)
        return subprocess.run(command, cwd=work, check=False).returncode
    except EvidenceError as error:
        parser.exit(2, f"evidence error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
