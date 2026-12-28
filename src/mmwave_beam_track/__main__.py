"""CLI benchmark runner for 28 GHz FR2 beam management."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from .channel import SimConfig, dft_codebook, generate_episode
from .metrics import evaluate_tracker
from .plots import save_se_vs_snr, save_timeline_plot, save_tradeoff_bars
from .trackers import (
    BlockageAwareTracker,
    ExhaustiveSweepTracker,
    HierarchicalTracker,
    KinematicTracker,
)


def run_benchmark(out_dir: Path, n_episodes: int = 20, seed: int = 42) -> dict:
    cfg = SimConfig()
    W, beam_angles = dft_codebook(cfg.n_tx, cfg.n_beams, cfg.angle_min_deg, cfg.angle_max_deg)
    trackers = [
        ExhaustiveSweepTracker(),
        HierarchicalTracker(n_coarse=8),
        KinematicTracker(half_window=2),
        BlockageAwareTracker(half_window=2, drop_db=5.0, n_coarse=8),
    ]
    snr_grid = [0, 5, 10, 15, 20]

    agg: dict[str, list] = {t.name: [] for t in trackers}
    se_agg: dict[str, dict[int, list[float]]] = {t.name: {s: [] for s in snr_grid} for t in trackers}
    sample_ep = None
    sample_kin = None
    sample_ada = None

    for ep_i in range(n_episodes):
        ep = generate_episode(cfg, seed=seed + ep_i)
        for tr in trackers:
            res = tr.run(ep["H"], W, cfg.probe_snr_db, seed=seed + 100 + ep_i)
            ev = evaluate_tracker(res, ep["H"], W, ep["blocked"], data_snr_db=10.0)
            agg[tr.name].append(ev)
            for s in snr_grid:
                se_agg[tr.name][s].append(
                    evaluate_tracker(res, ep["H"], W, ep["blocked"], data_snr_db=float(s)).eff_se_bps_hz
                )
            if ep_i == 0:
                if tr.name.startswith("Kinematic"):
                    sample_kin = res.chosen_beams
                elif tr.name.startswith("Blockage-Aware"):
                    sample_ada = res.chosen_beams
        if ep_i == 0:
            sample_ep = ep

    rows = []
    for tr in trackers:
        evs = agg[tr.name]
        n = len(evs)
        rows.append(
            {
                "name": tr.name,
                "avg_probes": round(sum(e.avg_probes for e in evs) / n, 2),
                "overhead_pct": round(sum(e.overhead_pct for e in evs) / n, 2),
                "overhead_saved_pct": round(sum(e.overhead_saved_pct for e in evs) / n, 1),
                "gain_ratio": round(sum(e.gain_ratio for e in evs) / n, 4),
                "outage_pct": round(sum(e.outage_pct for e in evs) / n, 2),
                "eff_se_bps_hz": round(sum(e.eff_se_bps_hz for e in evs) / n, 3),
                "recovery_slots": round(sum(e.recovery_slots for e in evs) / n, 2),
                "recoveries": round(sum(e.recoveries for e in evs) / n, 2),
            }
        )

    se_curves = {
        tr.name: [round(sum(se_agg[tr.name][s]) / n_episodes, 3) for s in snr_grid]
        for tr in trackers
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    if sample_ep is not None and sample_kin is not None and sample_ada is not None:
        save_timeline_plot(
            out_dir / "beam_tracking_timeline.svg",
            beam_angles,
            sample_ep["los_angles"],
            sample_ep["refl_angles"],
            sample_ep["blocked"],
            sample_kin,
            sample_ada,
        )
    save_se_vs_snr(out_dir / "effective_se_vs_overhead.svg", snr_grid, se_curves)
    save_tradeoff_bars(
        out_dir / "blockage_recovery.svg",
        [r["name"].split(" (")[0] for r in rows],
        [r["outage_pct"] for r in rows],
        [r["overhead_pct"] for r in rows],
    )

    payload = {"rows": rows, "snr_grid": snr_grid, "se_curves": se_curves, "n_episodes": n_episodes, "config": asdict(cfg)}
    (out_dir / "results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="5G NR mmWave (28 GHz) beam management benchmark")
    parser.add_argument("--out-dir", type=Path, default=Path("docs"))
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rep = run_benchmark(args.out_dir, n_episodes=args.episodes, seed=args.seed)
    print("| Strategy | Avg Probes | Overhead Saved | Gain Ratio | Outage (>3 dB) | Net SE @10dB (bps/Hz) | Blockage Recovery (slots) |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in rep["rows"]:
        print(
            f"| {r['name']} | {r['avg_probes']:.2f} | {r['overhead_saved_pct']:.1f}% | "
            f"{r['gain_ratio']:.4f} | {r['outage_pct']:.2f}% | {r['eff_se_bps_hz']:.3f} | {r['recovery_slots']:.2f} |"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
