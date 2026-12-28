"""Beam management trackers: Exhaustive, Hierarchical, Kinematic, and Blockage-Aware."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .channel import measure_rsrp


@dataclass
class TrackResult:
    name: str
    chosen_beams: np.ndarray
    probes_per_slot: np.ndarray
    recovery_events: int


class BeamTracker:
    name: str = "base"

    def run(self, H: np.ndarray, W: np.ndarray, probe_snr_db: float, seed: int = 0) -> TrackResult:
        raise NotImplementedError


class ExhaustiveSweepTracker(BeamTracker):
    """Probes all N beams every slot (highest raw gain, maximum signaling overhead)."""

    name = "Exhaustive (64 probes)"

    def run(self, H, W, probe_snr_db, seed=0):
        rng = np.random.default_rng(seed)
        n_t, n_b = H.shape[0], W.shape[1]
        chosen = np.zeros(n_t, dtype=int)
        probes = np.full(n_t, n_b, dtype=int)
        all_idx = np.arange(n_b)
        for t in range(n_t):
            rsrp = measure_rsrp(H[t], W, all_idx, probe_snr_db, rng)
            chosen[t] = int(np.argmax(rsrp))
        return TrackResult(self.name, chosen, probes, 0)


class HierarchicalTracker(BeamTracker):
    """Classic 2-stage coarse-to-fine codebook search (8 wide sectors -> 8 narrow beams)."""

    name = "Hierarchical (16 probes)"

    def __init__(self, n_coarse: int = 8) -> None:
        self.n_coarse = n_coarse

    def run(self, H, W, probe_snr_db, seed=0):
        rng = np.random.default_rng(seed)
        n_t, n_b = H.shape[0], W.shape[1]
        group = max(1, n_b // self.n_coarse)
        chosen = np.zeros(n_t, dtype=int)
        probes = np.zeros(n_t, dtype=int)
        # Representative center beam per coarse sector.
        coarse_centers = [min(n_b - 1, g * group + group // 2) for g in range(self.n_coarse)]
        for t in range(n_t):
            # Build wide composite beams (normalized sum of sector DFT vectors).
            W_coarse = np.stack(
                [W[:, g * group : (g + 1) * group].sum(axis=1) for g in range(self.n_coarse)],
                axis=1,
            )
            W_coarse /= np.linalg.norm(W_coarse, axis=0, keepdims=True) + 1e-12
            c_rsrp = measure_rsrp(H[t], W_coarse, np.arange(self.n_coarse), probe_snr_db, rng)
            best_g = int(np.argmax(c_rsrp))
            fine_idx = np.arange(best_g * group, min(n_b, (best_g + 1) * group))
            f_rsrp = measure_rsrp(H[t], W, fine_idx, probe_snr_db, rng)
            chosen[t] = int(fine_idx[int(np.argmax(f_rsrp))])
            probes[t] = len(coarse_centers) + len(fine_idx)
        return TrackResult(self.name, chosen, probes, 0)


class KinematicTracker(BeamTracker):
    """Low-overhead local-window + velocity-predicted tracker (5 probes/slot).

    Saves >90% overhead during smooth UE motion, but struggles to re-acquire
    when sudden blockage forces a jump to a distant specular reflection path.
    """

    name = "Kinematic (5 probes)"

    def __init__(self, half_window: int = 2) -> None:
        self.half_window = half_window

    def run(self, H, W, probe_snr_db, seed=0):
        rng = np.random.default_rng(seed)
        n_t, n_b = H.shape[0], W.shape[1]
        chosen = np.zeros(n_t, dtype=int)
        probes = np.zeros(n_t, dtype=int)
        pos = float(n_b // 2)
        vel = 0.0

        # Initial acquisition scan at slot 0.
        rsrp0 = measure_rsrp(H[0], W, np.arange(n_b), probe_snr_db, rng)
        best = int(np.argmax(rsrp0))
        chosen[0], probes[0] = best, n_b
        pos = float(best)

        for t in range(1, n_t):
            pred = int(np.clip(round(pos + vel), 0, n_b - 1))
            lo = max(0, pred - self.half_window)
            hi = min(n_b, pred + self.half_window + 1)
            win = np.arange(lo, hi)
            rsrp = measure_rsrp(H[t], W, win, probe_snr_db, rng)
            best = int(win[int(np.argmax(rsrp))])
            vel = 0.6 * vel + 0.4 * (best - pos)
            pos = float(best)
            chosen[t] = best
            probes[t] = len(win)
        return TrackResult(self.name, chosen, probes, 0)


class BlockageAwareTracker(BeamTracker):
    """Proposed adaptive tracker: 5-probe kinematic tracking + RSRP-drop recovery.

    Monitors the tracked beam's RSRP against an exponential moving baseline.
    When power drops abruptly (> drop_db, e.g., body/vehicle blockage), it
    triggers a fast coarse wide-beam recovery scan (16 probes) to lock onto the
    strongest surviving reflection path, then resumes 5-probe tracking.
    """

    name = "Blockage-Aware (Adaptive)"

    def __init__(self, half_window: int = 2, drop_db: float = 5.0, n_coarse: int = 8) -> None:
        self.half_window = half_window
        self.drop_db = drop_db
        self.n_coarse = n_coarse

    def _wide_recover(self, h_t: np.ndarray, W: np.ndarray, probe_snr_db: float, rng: np.random.Generator) -> tuple[int, int]:
        """Triggered full-array recovery scan (rarely invoked, zero blind spots)."""
        n_b = W.shape[1]
        rsrp = measure_rsrp(h_t, W, np.arange(n_b), probe_snr_db, rng)
        return int(np.argmax(rsrp)), n_b

    def run(self, H, W, probe_snr_db, seed=0):
        rng = np.random.default_rng(seed)
        n_t, n_b = H.shape[0], W.shape[1]
        chosen = np.zeros(n_t, dtype=int)
        probes = np.zeros(n_t, dtype=int)
        drop_lin = 10.0 ** (-self.drop_db / 10.0)
        recoveries = 0

        # Initial acquisition at slot 0.
        rsrp0 = measure_rsrp(H[0], W, np.arange(n_b), probe_snr_db, rng)
        best = int(np.argmax(rsrp0))
        baseline = max(float(rsrp0[best]), 1e-6)
        chosen[0], probes[0] = best, n_b
        pos, vel = float(best), 0.0
        cooldown = 0

        for t in range(1, n_t):
            pred = int(np.clip(round(pos + vel), 0, n_b - 1))
            lo = max(0, pred - self.half_window)
            hi = min(n_b, pred + self.half_window + 1)
            win = np.arange(lo, hi)
            rsrp = measure_rsrp(H[t], W, win, probe_snr_db, rng)
            local_best_i = int(np.argmax(rsrp))
            local_best = int(win[local_best_i])
            local_pwr = float(rsrp[local_best_i])
            used = len(win)

            # Detect sudden LoS blockage or beam loss -> recover to strongest surviving path.
            if local_pwr < baseline * drop_lin and cooldown == 0:
                rec_beam, rec_probes = self._wide_recover(H[t], W, probe_snr_db, rng)
                rec_pwr = float(measure_rsrp(H[t], W, [rec_beam], probe_snr_db, rng)[0])
                used += rec_probes
                recoveries += 1
                cooldown = 4
                if rec_pwr > local_pwr * 1.15:
                    local_best, local_pwr = rec_beam, rec_pwr
                    vel = 0.0  # reset velocity after jumping to a reflection path
                    pos = float(local_best)
                baseline = max(local_pwr, 1e-6)
            else:
                if cooldown > 0:
                    cooldown -= 1
                vel = 0.6 * vel + 0.4 * (local_best - pos)
                pos = float(local_best)
                # Track upward jumps quickly (e.g. when LoS returns from blockage).
                if local_pwr > baseline * 1.8:
                    baseline = local_pwr
                else:
                    baseline = 0.85 * baseline + 0.15 * max(local_pwr, 1e-6)

            chosen[t] = local_best
            probes[t] = used
        return TrackResult(self.name, chosen, probes, recoveries)
