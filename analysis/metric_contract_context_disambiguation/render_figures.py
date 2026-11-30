"""Dependency-free SVG renderers for the two corrected Experiment 5A figures."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from audit_lib import atomic_write_text


COLORS = {
    "Uniform2K LRU": "#277DA1",
    "Uniform2K Belady": "#F8961E",
    "OfflineCapacityOracleLRU": "#F3722C",
    "FullLayerProfile": "#43AA8B",
    "DemandOnlyInfiniteRetention": "#7B61A8",
    "FourBand": "#90BE6D",
}


def _escape(value: Any) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def render_fixed_hbm(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    width, height = 1420, 1040
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        '<text x="42" y="46" font-family="Arial" font-size="25" font-weight="700" fill="#17242b">Figure A — Fixed Uniform2K budget: exact H2D ladder</text>',
        '<text x="42" y="75" font-family="Arial" font-size="13" fill="#4a5960">LRU, Belady, and capacity Oracle share the Uniform2K HBM contract. FullLayer uses no more than that budget. † Infinite retention has unmatched/unbounded HBM.</text>',
    ]
    points = ("Uniform2K LRU", "Uniform2K Belady", "OfflineCapacityOracleLRU", "FullLayerProfile", "DemandOnlyInfiniteRetention")
    for suite_index, suite_id in enumerate(("A1", "A2", "A3", "B1", "B2")):
        suite_rows = {row["point"]: row for row in rows if row["suite_id"] == suite_id}
        y0 = 115 + suite_index * 180
        lru = int(suite_rows["Uniform2K LRU"]["h2d_blocks"])
        context = int(suite_rows["Uniform2K LRU"]["context_tokens"])
        parts.append(f'<text x="42" y="{y0+20}" font-family="Arial" font-size="18" font-weight="700" fill="#17242b">{suite_id} · {context//1024}K context · 128 decode</text>')
        for index, point in enumerate(points):
            row = suite_rows[point]
            y = y0 + 37 + index * 25
            value = int(row["h2d_blocks"])
            bar_width = max(1, 720 * value / max(1, lru))
            label = point + (" †" if point == "DemandOnlyInfiniteRetention" else "")
            parts.append(f'<text x="42" y="{y+15}" font-family="Arial" font-size="12" fill="#25343b">{_escape(label)}</text>')
            parts.append(f'<rect x="270" y="{y}" width="{bar_width:.2f}" height="19" rx="3" fill="{COLORS[point]}"/>')
            reduction = 100 * (lru - value) / max(1, lru)
            slots = row["hbm_slots"] if str(row["hbm_slots"]) else "unbounded"
            parts.append(f'<text x="{280+bar_width:.2f}" y="{y+14}" font-family="Arial" font-size="11" fill="#25343b">{value:,} blocks · {reduction:.2f}% reduction · HBM {slots}</text>')
        parts.append(f'<line x1="36" y1="{y0+168}" x2="1380" y2="{y0+168}" stroke="#d9dedf"/>')
    parts += [
        '<rect x="42" y="1010" width="12" height="12" fill="#F8961E"/><text x="60" y="1021" font-family="Arial" font-size="12">future-aware replacement</text>',
        '<rect x="270" y="1010" width="12" height="12" fill="#F3722C"/><text x="288" y="1021" font-family="Arial" font-size="12">future-aware allocation</text>',
        '<rect x="480" y="1010" width="12" height="12" fill="#43AA8B"/><text x="498" y="1021" font-family="Arial" font-size="12">frozen causal/static</text>',
        '<rect x="670" y="1010" width="12" height="12" fill="#7B61A8"/><text x="688" y="1021" font-family="Arial" font-size="12">architectural diagnostic</text>',
        '</svg>',
    ]
    atomic_write_text(path, "".join(parts))


def render_traffic_allowances(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    width, height = 1640, 830
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf7"/>',
        '<text x="42" y="46" font-family="Arial" font-size="25" font-weight="700" fill="#17242b">Figure B — HBM required under identical held-out traffic targets</text>',
        '<text x="42" y="75" font-family="Arial" font-size="13" fill="#4a5960">Each panel has one exact integer target. Static bars are the lowest-HBM frozen assignments actually feasible for that target; labels show slots, actual H2D, and delta versus Uniform2K.</text>',
    ]
    allowances = (0.0, 0.01, 0.02, 0.05)
    for suite_index, suite_id in enumerate(("A3", "B1")):
        base_y = 125 + suite_index * 340
        parts.append(f'<text x="42" y="{base_y+15}" font-family="Arial" font-size="20" font-weight="700" fill="#17242b">{suite_id}</text>')
        for allowance_index, allowance in enumerate(allowances):
            x0 = 90 + allowance_index * 385
            panel_rows = [row for row in rows if row["suite_id"] == suite_id and abs(float(row["traffic_allowance"]) - allowance) < 1e-12]
            target = int(panel_rows[0]["traffic_target_blocks"])
            reference = int(panel_rows[0]["reference_h2d_blocks"])
            parts.append(f'<rect x="{x0}" y="{base_y+30}" width="350" height="270" rx="8" fill="#ffffff" stroke="#d9dedf"/>')
            parts.append(f'<text x="{x0+14}" y="{base_y+56}" font-family="Arial" font-size="16" font-weight="700" fill="#17242b">+{100*allowance:g}% target · ≤{target:,} H2D</text>')
            max_slots = max(int(row["hbm_slots"]) for row in panel_rows)
            for row_index, row in enumerate(panel_rows):
                y = base_y + 78 + row_index * 62
                mechanism = str(row["mechanism"])
                slots = int(row["hbm_slots"])
                h2d = int(row["h2d_blocks"])
                width_bar = max(1, 285 * slots / max_slots)
                delta = 100 * (h2d - reference) / max(1, reference)
                source_allowance = row.get("source_training_allowance", "")
                source_note = "" if source_allowance in ("", "oracle") else f" · trained +{100*float(source_allowance):g}%"
                parts.append(f'<text x="{x0+14}" y="{y+12}" font-family="Arial" font-size="12" fill="#25343b">{_escape(mechanism)}{_escape(source_note)}</text>')
                parts.append(f'<rect x="{x0+14}" y="{y+18}" width="{width_bar:.2f}" height="18" rx="3" fill="{COLORS[mechanism]}"/>')
                parts.append(f'<text x="{x0+14}" y="{y+52}" font-family="Arial" font-size="11" fill="#25343b">{slots:,} slots · {h2d:,} H2D · {delta:+.3f}%</text>')
    parts += [
        '<text x="42" y="805" font-family="Arial" font-size="12" fill="#4a5960">No infeasible static bar is shown. In particular, B1 FullLayer trained at +2% has +3.593% held-out traffic and is excluded from the +2% panel.</text>',
        '</svg>',
    ]
    atomic_write_text(path, "".join(parts))
