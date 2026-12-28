"""28 GHz (FR2) dynamic mmWave ULA channel & blockage simulator."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SimConfig:
    """Physical parameters for a 28 GHz FR2 dynamic beam-tracking episode."""

    n_tx: int = 64  # BS ULA antenna elements
    n_beams: int = 64  # narrow DFT beams covering [-60, +60] deg
    n_slots: int = 240  # time slots per episode (1 ms / slot -> 240 ms)
    angle_min_deg: float = -60.0
    angle_max_deg: float = 60.0
    blockage_start: int = 90
    blockage_end: int = 140
    blockage_loss_db: float = 22.0  # human/vehicle body blockage loss on LoS
    reflection_gain_db: float = -6.0  # surviving specular wall reflection relative to LoS
    probe_snr_db: float = 12.0  # SNR during beam probing measurements
    angular_speed_deg_per_slot: float = 0.55


def steering_vector(n_tx: int, theta_deg: float) -> np.ndarray:
    """Half-wavelength ULA array steering vector normalized to unit norm."""
    theta = np.deg2rad(theta_deg)
    idx = np.arange(n_tx, dtype=np.float64)
    return np.exp(-1j * np.pi * idx * np.sin(theta)) / np.sqrt(n_tx)


def dft_codebook(n_tx: int = 64, n_beams: int = 64, angle_min_deg: float = -60.0, angle_max_deg: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (codebook matrix [n_tx, n_beams], beam angles in degrees)."""
    angles = np.linspace(angle_min_deg, angle_max_deg, n_beams)
    W = np.stack([steering_vector(n_tx, float(a)) for a in angles], axis=1)
    return W.astype(np.complex128), angles


def generate_episode(cfg: SimConfig | None = None, seed: int = 42) -> dict[str, np.ndarray]:
    """Generate a time-varying 28 GHz channel episode with a dynamic blockage event."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(seed)
    n_t = cfg.n_slots
    H = np.zeros((n_t, cfg.n_tx), dtype=np.complex128)
    los_angles = np.zeros(n_t, dtype=np.float64)
    refl_angles = np.zeros(n_t, dtype=np.float64)
    blocked = np.zeros(n_t, dtype=bool)

    angle = float(rng.uniform(-35.0, -10.0))
    vel = cfg.angular_speed_deg_per_slot
    # Specular reflection sits separated from LoS (typical urban building bounce).
    refl_offset = float(rng.choice([-1.0, 1.0]) * rng.uniform(35.0, 50.0))
    refl_amp_base = 10.0 ** (cfg.reflection_gain_db / 20.0)
    block_lin = 10.0 ** (-cfg.blockage_loss_db / 20.0)

    for t in range(n_t):
        # Smooth angular drift with gentle random acceleration.
        vel = float(np.clip(vel + rng.normal(0.0, 0.04), -1.1, 1.1))
        angle = float(np.clip(angle + vel, cfg.angle_min_deg + 4.0, cfg.angle_max_deg - 4.0))
        refl_ang = float(np.clip(angle + refl_offset, cfg.angle_min_deg + 2.0, cfg.angle_max_deg - 2.0))
        is_blk = cfg.blockage_start <= t < cfg.blockage_end

        los_gain = (block_lin if is_blk else 1.0) * np.exp(1j * rng.uniform(0, 2 * np.pi))
        # Reflection fluctuates mildly via Rayleigh-like small-scale variation.
        refl_gain = refl_amp_base * (0.9 + 0.2 * rng.random()) * np.exp(1j * rng.uniform(0, 2 * np.pi))

        H[t] = los_gain * steering_vector(cfg.n_tx, angle) + refl_gain * steering_vector(cfg.n_tx, refl_ang)
        los_angles[t] = angle
        refl_angles[t] = refl_ang
        blocked[t] = is_blk

    return {
        "H": H,
        "los_angles": los_angles,
        "refl_angles": refl_angles,
        "blocked": blocked,
    }


def measure_rsrp(
    h_t: np.ndarray,
    W: np.ndarray,
    beam_indices: list[int] | np.ndarray,
    probe_snr_db: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Measure noisy RSRP (linear power) across a subset of candidate beam indices."""
    noise_var = 10.0 ** (-probe_snr_db / 10.0)
    idx = np.asarray(beam_indices, dtype=int)
    y = np.conj(h_t) @ W[:, idx]
    n = (rng.normal(size=len(idx)) + 1j * rng.normal(size=len(idx))) * np.sqrt(noise_var / 2.0)
    return np.abs(y + n) ** 2
