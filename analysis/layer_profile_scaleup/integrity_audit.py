"""Snapshot or verify protected non-cache files during Experiment 4B."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from profile_families import atomic_write_json


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUTPUT = HERE / "results" / "protected_path_snapshot.json"
FULL_HASH_LIMIT_BYTES = 64 * 1024 * 1024
PROTECTED = (
    REPO / "source" / "original",
    REPO / "analysis" / "quest_reference_trace",
    REPO / "analysis" / "layer_profile_transferability",
    REPO / "analysis" / "promotion_regret_characterization",
    REPO / "analysis" / "hbm_capacity_allocation_characterization",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_fingerprint(path: Path) -> dict[str, object]:
    stat = path.stat()
    relative_parts = {part.lower() for part in path.relative_to(REPO).parts}
    metadata_only = "checkpoints" in relative_parts
    if stat.st_size <= FULL_HASH_LIMIT_BYTES and not metadata_only:
        return {"method": "sha256", "size": stat.st_size, "value": sha256_file(path)}
    return {
        "method": "size_and_mtime_ns",
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "value": f"{stat.st_size}:{stat.st_mtime_ns}",
    }


def snapshot() -> dict[str, dict[str, object]]:
    rows: dict[str, dict[str, object]] = {}
    for root in PROTECTED:
        if not root.exists():
            continue
        for path in sorted(item for item in root.rglob("*") if item.is_file()):
            if "__pycache__" in path.parts or path.suffix in {".pyc", ".pyo"}:
                continue
            rows[str(path.relative_to(REPO)).replace("\\", "/")] = file_fingerprint(path)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    current = snapshot()
    if args.verify:
        expected = json.loads(OUTPUT.read_text(encoding="utf-8"))["files"]
        added = sorted(set(current) - set(expected))
        missing = sorted(set(expected) - set(current))
        changed = sorted(path for path in set(current) & set(expected) if current[path] != expected[path])
        status = "PASS" if not (added or missing or changed) else "FAIL"
        print(f"protected_path_verify={status} files={len(current)} added={len(added)} missing={len(missing)} changed={len(changed)}")
        return 0 if status == "PASS" else 1
    payload = {
        "scope": [str(path.relative_to(REPO)).replace("\\", "/") for path in PROTECTED],
        "excludes": ["__pycache__", "*.pyc", "*.pyo"],
        "full_hash_limit_bytes": FULL_HASH_LIMIT_BYTES,
        "metadata_fingerprint_scope": "files over the size limit and files under prior checkpoints directories",
        "metadata_fingerprint": "exact size and mtime_ns; all other files use content SHA-256",
        "files": current,
    }
    atomic_write_json(OUTPUT, payload)
    print(f"protected_path_snapshot=COMPLETE files={len(current)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
