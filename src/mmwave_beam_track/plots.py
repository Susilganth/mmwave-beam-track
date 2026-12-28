"""Dependency-free SVG chart generators for mmWave beam tracking plots."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

_BG = "#0d1117"
_PANEL = "#161b22"
_GRID = "#30363d"
_TEXT = "#e6edf3"
_MUTED = "#8b949e"
_COLORS = {
    "Exhaustive (64 probes)": "#f778ba",
    "Hierarchical (16 probes)": "#58a6ff",
    "Kinematic (5 probes)": "#f0883e",
    "Blockage-Aware (Adaptive)": "#3fb950",
}


def _wrap(w: int, h: int, body: list[str]) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">\n'
        + f'<rect width="{w}" height="{h}" fill="{_BG}" rx="12"/>\n'
        + "\n".join(body)
        + "\n</svg>\n"
    )


def save_timeline_plot(
    path: Path,
    beam_angles: np.ndarray,
    los_angles: np.ndarray,
    refl_angles: np.ndarray,
    blocked: np.ndarray,
    kinematic_beams: np.ndarray,
    adaptive_beams: np.ndarray,
) -> None:
    w, h = 820, 420
    pad_l, pad_r, pad_t, pad_b = 68, 28, 56, 56
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    n_t = len(los_angles)
    ymin, ymax = -62.0, 62.0

    def sx(t: float) -> float:
        return pad_l + (t / max(n_t - 1, 1)) * pw

    def sy(a: float) -> float:
        return pad_t + (ymax - a) / (ymax - ymin) * ph

    out = [
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="{_PANEL}" rx="6"/>',
        f'<text x="{w/2:.1f}" y="32" fill="{_TEXT}" font-size="16" font-weight="600" text-anchor="middle">28 GHz FR2 Beam Tracking Under Dynamic LoS Blockage</text>',
    ]
    blk = np.flatnonzero(blocked)
    if len(blk):
        bx0, bx1 = sx(float(blk[0])), sx(float(blk[-1]))
        out.append(f'<rect x="{bx0:.1f}" y="{pad_t}" width="{bx1 - bx0:.1f}" height="{ph}" fill="#ff7b72" fill-opacity="0.14"/>')
        out.append(f'<text x="{(bx0 + bx1)/2:.1f}" y="{pad_t + 16}" fill="#ff7b72" font-size="11" font-weight="600" text-anchor="middle">LoS Blockage (-22 dB)</text>')

    for a in (-60, -30, 0, 30, 60):
        yp = sy(a)
        out.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="{_GRID}" stroke-dasharray="3,4"/>')
        out.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" fill="{_MUTED}" font-size="11" text-anchor="end">{a}°</text>')
    for t in range(0, n_t + 1, 40):
        xp = sx(min(t, n_t - 1))
        out.append(f'<text x="{xp:.1f}" y="{h - pad_b + 18}" fill="{_MUTED}" font-size="11" text-anchor="middle">{t} ms</text>')

    def poly(arr: Sequence[float], color: str, width: float = 2.0, dash: str = "") -> None:
        pts = " ".join(f"{sx(t):.1f},{sy(float(v)):.1f}" for t, v in enumerate(arr))
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{d} points="{pts}"/>')

    poly(los_angles, "#8b949e", 1.8, "4,3")
    poly(refl_angles, "#58a6ff", 1.5, "2,4")
    poly(beam_angles[kinematic_beams], "#f0883e", 2.2)
    poly(beam_angles[adaptive_beams], "#3fb950", 2.4)

    legend = [
        ("True LoS angle", "#8b949e", "4,3"),
        ("Specular reflection", "#58a6ff", "2,4"),
        ("Kinematic (5 probes)", "#f0883e", ""),
        ("Blockage-Aware (Adaptive)", "#3fb950", ""),
    ]
    lx, ly = pad_l + 12, h - 18
    for i, (lbl, col, dash) in enumerate(legend):
        ox = lx + i * 185
        d = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{ox}" y1="{ly - 4}" x2="{ox + 18}" y2="{ly - 4}" stroke="{col}" stroke-width="2.4"{d}/>')
        out.append(f'<text x="{ox + 24}" y="{ly}" fill="{_TEXT}" font-size="11">{lbl}</text>')

    out.append(f'<text x="18" y="{pad_t + ph/2:.1f}" fill="{_TEXT}" font-size="12" text-anchor="middle" transform="rotate(-90 18 {pad_t + ph/2:.1f})">Azimuth Angle (deg)</text>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_wrap(w, h, out), encoding="utf-8")


def save_se_vs_snr(path: Path, snr_grid: Sequence[float], curves: dict[str, Sequence[float]]) -> None:
    w, h = 760, 410
    pad_l, pad_r, pad_t, pad_b = 70, 28, 56, 58
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    all_y = [v for ys in curves.values() for v in ys]
    xmin, xmax = min(snr_grid), max(snr_grid)
    ymin, ymax = min(all_y), max(all_y)
    yr = max(ymax - ymin, 0.5)
    ymin = max(0.0, ymin - 0.1 * yr)
    ymax += 0.15 * yr

    def sx(x: float) -> float:
        return pad_l + (x - xmin) / max(xmax - xmin, 1e-6) * pw

    def sy(y: float) -> float:
        return pad_t + (ymax - y) / max(ymax - ymin, 1e-6) * ph

    out = [
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="{_PANEL}" rx="6"/>',
        f'<text x="{w/2:.1f}" y="32" fill="{_TEXT}" font-size="16" font-weight="600" text-anchor="middle">Net Effective Spectral Efficiency vs. SNR (With Probe Overhead)</text>',
    ]
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        yp = sy(yv)
        out.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="{_GRID}" stroke-dasharray="3,4"/>')
        out.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" fill="{_MUTED}" font-size="11" text-anchor="end">{yv:.2f}</text>')
    for x in snr_grid:
        xp = sx(x)
        out.append(f'<text x="{xp:.1f}" y="{h - pad_b + 18}" fill="{_MUTED}" font-size="11" text-anchor="middle">{x:g} dB</text>')

    for idx, (lbl, ys) in enumerate(curves.items()):
        col = _COLORS.get(lbl, "#d2a8ff")
        pts = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(snr_grid, ys))
        out.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.6" points="{pts}"/>')
        for x, y in zip(snr_grid, ys):
            out.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.8" fill="{col}"/>')
        oy = pad_t + 18 + idx * 19
        out.append(f'<rect x="{pad_l + 12}" y="{oy - 7}" width="14" height="3" fill="{col}" rx="1"/>')
        out.append(f'<text x="{pad_l + 32}" y="{oy - 2}" fill="{_TEXT}" font-size="11">{lbl}</text>')

    out.append(f'<text x="{pad_l + pw/2:.1f}" y="{h - 16}" fill="{_TEXT}" font-size="12" text-anchor="middle">Data SNR (dB)</text>')
    out.append(f'<text x="20" y="{pad_t + ph/2:.1f}" fill="{_TEXT}" font-size="12" text-anchor="middle" transform="rotate(-90 20 {pad_t + ph/2:.1f})">Effective SE (bps/Hz)</text>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_wrap(w, h, out), encoding="utf-8")


def save_tradeoff_bars(path: Path, labels: Sequence[str], outage_pct: Sequence[float], overhead_pct: Sequence[float]) -> None:
    w, h = 760, 400
    pad_l, pad_r, pad_t, pad_b = 70, 28, 56, 72
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b
    ymax = max(max(outage_pct), max(overhead_pct), 10.0) * 1.2

    def sy(v: float) -> float:
        return pad_t + ph - (v / ymax) * ph

    out = [
        f'<rect x="{pad_l}" y="{pad_t}" width="{pw}" height="{ph}" fill="{_PANEL}" rx="6"/>',
        f'<text x="{w/2:.1f}" y="32" fill="{_TEXT}" font-size="16" font-weight="600" text-anchor="middle">Outage Rate vs. Beam-Probing Overhead (Lower is Better)</text>',
    ]
    for i in range(5):
        v = ymax * i / 4
        yp = sy(v)
        out.append(f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{w - pad_r}" y2="{yp:.1f}" stroke="{_GRID}" stroke-dasharray="3,4"/>')
        out.append(f'<text x="{pad_l - 10}" y="{yp + 4:.1f}" fill="{_MUTED}" font-size="11" text-anchor="end">{v:.0f}%</text>')

    gw = pw / max(1, len(labels))
    bw = min(44.0, gw * 0.28)
    for i, (lbl, out_v, ov_v) in enumerate(zip(labels, outage_pct, overhead_pct)):
        cx = pad_l + gw * (i + 0.5)
        y1, y2 = sy(out_v), sy(ov_v)
        out.append(f'<rect x="{cx - bw - 3:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{pad_t + ph - y1:.1f}" fill="#ff7b72" rx="3"/>')
        out.append(f'<text x="{cx - bw/2 - 3:.1f}" y="{y1 - 6:.1f}" fill="#ff7b72" font-size="10.5" text-anchor="middle">{out_v:.1f}%</text>')
        out.append(f'<rect x="{cx + 3:.1f}" y="{y2:.1f}" width="{bw:.1f}" height="{pad_t + ph - y2:.1f}" fill="#58a6ff" rx="3"/>')
        out.append(f'<text x="{cx + bw/2 + 3:.1f}" y="{y2 - 6:.1f}" fill="#58a6ff" font-size="10.5" text-anchor="middle">{ov_v:.1f}%</text>')
        out.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 20}" fill="{_TEXT}" font-size="11" text-anchor="middle">{lbl}</text>')

    out.append(f'<rect x="{w - 230}" y="{pad_t + 10}" width="12" height="10" fill="#ff7b72" rx="2"/>')
    out.append(f'<text x="{w - 212}" y="{pad_t + 19}" fill="{_TEXT}" font-size="11">Beam Outage (&gt;3 dB loss)</text>')
    out.append(f'<rect x="{w - 230}" y="{pad_t + 28}" width="12" height="10" fill="#58a6ff" rx="2"/>')
    out.append(f'<text x="{w - 212}" y="{pad_t + 37}" fill="{_TEXT}" font-size="11">Slot Probe Overhead</text>')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_wrap(w, h, out), encoding="utf-8")
