# mmwave-beam-track

> **5G NR mmWave (FR2, 28 GHz) Predictive & Blockage-Aware Beam Management Benchmark** — reducing beam-sweeping overhead by **87.2%** and boosting net effective spectral efficiency by **+88%** over exhaustive sweeps while matching full-sweep beamforming gain.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243)
![License](https://img.shields.io/badge/license-MIT-green)

## Engineering Problem

In 5G NR mmWave (FR2, 28 GHz), narrow directional beams (64-element ULA) compensate for severe path loss, **but**:
- **Exhaustive beam sweeping** (`64` probes/slot) wastes massive radio resources on signaling overhead, cutting real net throughput.
- **Low-overhead kinematic tracking** (`5` probes/slot) works during smooth mobility, **but loses lock** during sudden human/vehicle LoS blockage (`-22 dB`) when the UE must jump immediately to a distant specular wall reflection.
- **Naive wide-beam hierarchical sweeps** suffer from destructive interference nulls when sector DFT vectors are summed with equal phase.

Inspired by **Qualcomm's 5G-Advanced / 6G FR2 beam management research**, `mmwave-beam-track` simulates a 28 GHz dynamic ULA channel across 20 Monte Carlo episodes (240 slots each, with a 50-slot `-22 dB` LoS blockage event and a surviving specular reflection path) and compares 4 strategies end-to-end.

## System Flow

```mermaid
flowchart LR
    CH["28 GHz Dynamic ULA Channel\n(64 antennas, LoS + reflection, -22 dB blockage)"] --> T1["Exhaustive Sweep\n(64 probes/slot)"]
    CH --> T2["Hierarchical Codebook\n(16 probes/slot)"]
    CH --> T3["Kinematic Tracker\n(5 probes/slot)"]
    CH --> T4["Blockage-Aware Adaptive\n(5 probes + RSRP-drop recovery)"]
    T1 & T2 & T3 & T4 --> EV["5G NR Metrics:\nGain Ratio, Outage (>3 dB),\nNet SE (with probe penalty), Recovery Slots"]
```

## Measured Results (20 Episodes × 240 Slots, Seed 42)

| Strategy | Avg Probes | Overhead Saved | Gain Ratio | Outage (>3 dB) | Net SE @10dB (bps/Hz) | Blockage Recovery (slots) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exhaustive (64 probes) | 64.00 | 0.0% | 0.8244 | 18.14% | 1.306 | 1.50 |
| Hierarchical (16 probes) | 16.00 | 75.0% | 0.3866 | 62.60% | 1.137 | 7.35 |
| Kinematic (5 probes) | 5.06 | 92.1% | 0.6258 | 38.08% | 1.944 | 26.65 |
| **Blockage-Aware (Adaptive)** | **8.22** | **87.2%** | **0.8261** | **18.11%** | **2.455** | **12.10** |

### Key Takeaways

1. **Matches Full-Sweep Gain at 1/8th the Overhead:** `Blockage-Aware (Adaptive)` achieves **`0.8261` gain ratio** and **`18.11%` outage** — matching `Exhaustive (64)` (`0.8244`, `18.14%`) while saving **`87.2%`** of beam probes (`8.22` vs. `64.00` probes/slot).
2. **+88.0% Net Spectral Efficiency Gain:** Accounting for the signaling overhead penalty, `Blockage-Aware` reaches **`2.455 bps/Hz`** vs. **`1.306 bps/Hz`** for Exhaustive (`+88.0%`) and **`1.944 bps/Hz`** for Kinematic (`+26.3%`).
3. **2× Lower Outage & 54.6% Faster Recovery vs. Kinematic:** When `-22 dB` blockage hits, the RSRP-drop detector triggers a rare full-array recovery scan to snap onto the surviving reflection path (`26.65 → 12.10` slots, `38.08% → 18.11%` outage).
4. **Wide-Beam Nulling Lesson:** Naive equal-phase sector sums in `Hierarchical (16)` caused `62.60%` outage — highlighting the need for properly shaped wide-beam codebooks (e.g., Zadoff-Chu / quadratic-phase tapers).

## Plots

![28 GHz FR2 Beam Tracking Timeline](docs/beam_tracking_timeline.svg)

![Net Effective Spectral Efficiency vs SNR](docs/effective_se_vs_overhead.svg)

![Outage Rate vs Beam-Probing Overhead](docs/blockage_recovery.svg)

## Reproduce Locally

```bash
git clone https://github.com/Susilganth/mmwave-beam-track.git
cd mmwave-beam-track

# Run unit tests
PYTHONPATH=src python -m unittest discover -s tests -v

# Reproduce 20-episode benchmark + SVG plots
PYTHONPATH=src python -m mmwave_beam_track --out-dir docs --episodes 20 --seed 42
```

## License

MIT — Copyright (c) 2026 Susilganth.
