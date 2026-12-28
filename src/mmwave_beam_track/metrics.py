"""5G NR beam management evaluation metrics (including signaling overhead penalty)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .trackers import TrackResult


@dataclass(frozen=True)
class EvalSummary:
    name: str
    avg_probes: float
    overhead_pct: float
    overhead_saved_pct: float
    gain_ratio: float
    outage_pct: float
    eff_se_bps_hz: float
    recovery_slots: int
    recoveries: int


def evaluate_tracker(
    result: TrackResult,
    H: np.ndarray,
    W: np.ndarray,
    blocked: np.ndarray,
    data_snr_db: float = 10.0,
    slot_probe_cap: int = 128,
) -> EvalSummary:
    """Evaluate a tracker against optimal oracle beam selection."""
    n_t = H.shape[0]
    all_gains = np.abs(np.conj(H) @ W) ** 2  # (T, N_beams)
    opt_gain = np.maximum(np.max(all_gains, axis=1), 1e-9)
    got_gain = all_gains[np.arange(n_t), result.chosen_beams]
    ratio = got_gain / opt_gain

    # Outage = beam gain more than 3 dB below optimal beam.
    outage_mask = ratio < 0.5
    outage_pct = float(100.0 * np.mean(outage_mask))

    avg_probes = float(np.mean(result.probes_per_slot))
    overhead_frac = float(np.clip(avg_probes / slot_probe_cap, 0.0, 0.95))
    snr_lin = 10.0 ** (data_snr_db / 10.0)
    raw_se = np.log2(1.0 + snr_lin * got_gain)
    eff_se = float(np.mean((1.0 - result.probes_per_slot / slot_probe_cap).clip(0.05, 1.0) * raw_se))

    # Measure slots needed to exit outage after blockage starts.
    rec_slots = 0
    blk_idx = np.flatnonzero(blocked)
    if len(blk_idx) > 0:
        b0 = int(blk_idx[0])
        for offset in range(len(blk_idx)):
            if not outage_mask[b0 + offset]:
                rec_slots = offset
                break
        else:
            rec_slots = len(blk_idx)

    return EvalSummary(
        name=result.name,
        avg_probes=round(avg_probes, 2),
        overhead_pct=round(100.0 * overhead_frac, 2),
        overhead_saved_pct=round(100.0 * (1.0 - avg_probes / W.shape[1]), 1),
        gain_ratio=round(float(np.mean(ratio)), 4),
        outage_pct=round(outage_pct, 2),
        eff_se_bps_hz=round(eff_se, 3),
        recovery_slots=rec_slots,
        recoveries=result.recovery_events,
    )
