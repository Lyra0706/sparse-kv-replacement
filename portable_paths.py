"""Resolve archived trace-manifest paths without trusting a machine-local prefix."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath


def resolve_manifest_request_dir(recorded: str, traces_root: Path, suite_id: str, request_id: str) -> Path:
    """Map a sealed request_dir to the same suite/request under ``traces_root``.

    Only the recorded prefix is replaceable. A mismatched suite/request is an
    error rather than a silent substitution of a different scientific trace.
    """
    if not recorded or suite_id not in {"A1", "A2", "A3", "B1", "B2"}:
        raise ValueError("invalid trace manifest request path or suite")
    expected = ("analysis", "layer_profile_scaleup", "traces", suite_id,
                "discovery_traces", f"request_{int(request_id):03d}")
    parsed = PureWindowsPath(recorded) if "\\" in recorded or ":" in recorded else PurePosixPath(recorded)
    if tuple(parsed.parts[-len(expected):]) != expected:
        raise ValueError(f"trace manifest request_dir does not match {suite_id}/{request_id}")
    return traces_root / suite_id / "discovery_traces" / expected[-1]
