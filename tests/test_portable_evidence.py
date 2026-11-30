"""Tiny fixture tests for the external evidence contract and path mapping."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from portable_paths import resolve_manifest_request_dir  # noqa: E402
from portable_run import EvidenceError, evidence_root, layout, materialize, verify_archive  # noqa: E402
sys.path.insert(0, str(ROOT / "analysis" / "final_contract_capacity_audit"))
from common import Event  # noqa: E402
from page_lifecycle import replay_lru_layer  # noqa: E402


class PortableEvidenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.archive = self.base / "archive"
        self.archive.mkdir()
        self.member = "level_1_replay_ready/analysis/raw_traffic_vs_headroom/results/per_request_metrics.csv"
        payload = b"variant_id,value\nsynthetic,1\n"
        file = self.archive / self.member
        file.parent.mkdir(parents=True)
        file.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        (self.archive / "SHA256SUMS.txt").write_text(f"{digest}  {self.member}\n", encoding="utf-8")
        with (self.archive / "EVIDENCE_MANIFEST.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=("path", "size_bytes", "level_added", "planned_package_member"))
            writer.writeheader()
            writer.writerow({"path": self.member.split("/", 1)[1], "size_bytes": len(payload),
                             "level_added": "LEVEL_1_REPLAY_READY", "planned_package_member": self.member})

    def test_explicit_evidence_root(self) -> None:
        self.assertEqual(evidence_root(self.archive, {}), self.archive.resolve())

    def test_environment_fallback(self) -> None:
        self.assertEqual(evidence_root(None, {"KV_CACHE_EVIDENCE_ROOT": str(self.archive)}), self.archive.resolve())

    def test_explicit_overrides_environment(self) -> None:
        with patch.dict(os.environ, {"KV_CACHE_EVIDENCE_ROOT": str(self.base / "missing")}):
            self.assertEqual(evidence_root(self.archive), self.archive.resolve())

    def test_missing_root_clear_error(self) -> None:
        with self.assertRaisesRegex(EvidenceError, "--evidence-root"):
            evidence_root(None, {})

    def test_malformed_layout_rejected(self) -> None:
        bad = self.base / "bad.json"
        bad.write_text(json.dumps({"schema_version": 1, "levels": {}}), encoding="utf-8")
        with self.assertRaisesRegex(EvidenceError, "malformed"):
            layout(bad)

    def test_level_one_does_not_need_higher_levels(self) -> None:
        rows = verify_archive(self.archive)
        self.assertEqual(len(rows), 1)
        self.assertFalse((self.archive / "level_2_trace_complete").exists())

    def test_cli_explicit_root_verifies_fixture(self) -> None:
        environment = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        environment.pop("KV_CACHE_EVIDENCE_ROOT", None)
        result = subprocess.run([sys.executable, str(ROOT / "portable_run.py"), "verify",
                                 "--evidence-root", str(self.archive)],
                                text=True, capture_output=True, env=environment)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("evidence_verified=1", result.stdout)

    def test_private_windows_prefix_not_required(self) -> None:
        old = r"D:\synthetic\analysis\layer_profile_scaleup\traces\A1\discovery_traces\request_000"
        traces = self.base / "analysis" / "layer_profile_scaleup" / "traces"
        actual = resolve_manifest_request_dir(old, traces, "A1", "0")
        self.assertEqual(actual, traces / "A1" / "discovery_traces" / "request_000")
        with self.assertRaisesRegex(ValueError, "does not match"):
            resolve_manifest_request_dir(old, traces, "A2", "0")

    def test_synthetic_fixture_materializes_without_real_evidence(self) -> None:
        rows = verify_archive(self.archive)
        work = materialize(self.archive, rows, self.base / "work")
        self.assertEqual((work / rows[0]["path"]).read_bytes(), b"variant_id,value\nsynthetic,1\n")
        self.assertTrue((work / "analysis/final_contract_capacity_audit/page_lifecycle.py").is_file())

    def test_path_mapping_keeps_replay_input_bytes(self) -> None:
        root = self.base / "analysis" / "layer_profile_scaleup" / "traces"
        target = root / "A1" / "discovery_traces" / "request_000"
        target.mkdir(parents=True)
        (target / "normalized_trace.jsonl").write_text(
            '{"global_index":0,"decode_step":0,"layer_id":0,"demand_block_int_ids":[0],"write_block_int_ids":[],"new_page_birth_block_int_ids":[]}\n',
            encoding="utf-8",
        )
        recorded = str(target)
        mapped = resolve_manifest_request_dir(recorded, root, "A1", "0")
        self.assertEqual(mapped.resolve(), target.resolve())
        self.assertEqual(hashlib.sha256((mapped / "normalized_trace.jsonl").read_bytes()).hexdigest(),
                         hashlib.sha256((Path(recorded) / "normalized_trace.jsonl").read_bytes()).hexdigest())
        def replay(path: Path) -> int:
            row = json.loads((path / "normalized_trace.jsonl").read_text(encoding="utf-8"))
            event = Event(row["global_index"], row["decode_step"], row["layer_id"],
                          frozenset(row["demand_block_int_ids"]), frozenset(row["write_block_int_ids"]),
                          frozenset(row["new_page_birth_block_int_ids"]))
            return replay_lru_layer([event], 1, ["block_0"]).h2d_blocks
        self.assertEqual(replay(mapped), replay(Path(recorded)))
        self.assertEqual(replay(mapped), 1)


if __name__ == "__main__":
    unittest.main()
