"""Unit tests for 28 GHz mmWave channel simulator, trackers, and metrics."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mmwave_beam_track import (  # noqa: E402
    BlockageAwareTracker,
    ExhaustiveSweepTracker,
    HierarchicalTracker,
    KinematicTracker,
    SimConfig,
    dft_codebook,
    evaluate_tracker,
    generate_episode,
    steering_vector,
)


class TestMMWaveBeamTrack(unittest.TestCase):
    def setUp(self):
        self.cfg = SimConfig(n_slots=160, blockage_start=60, blockage_end=100)
        self.W, self.angles = dft_codebook(self.cfg.n_tx, self.cfg.n_beams)
        self.ep = generate_episode(self.cfg, seed=7)

    def test_steering_vector_unit_norm(self):
        a = steering_vector(64, 15.0)
        self.assertAlmostEqual(float(np.linalg.norm(a)), 1.0, places=6)

    def test_blockage_aware_recovers_better_than_kinematic(self):
        kin = KinematicTracker().run(self.ep["H"], self.W, self.cfg.probe_snr_db, seed=1)
        ada = BlockageAwareTracker().run(self.ep["H"], self.W, self.cfg.probe_snr_db, seed=1)
        ek = evaluate_tracker(kin, self.ep["H"], self.W, self.ep["blocked"])
        ea = evaluate_tracker(ada, self.ep["H"], self.W, self.ep["blocked"])
        self.assertGreater(ea.recoveries, 0)
        self.assertLess(ea.outage_pct, ek.outage_pct)
        self.assertGreater(ea.eff_se_bps_hz, ek.eff_se_bps_hz)

    def test_adaptive_saves_huge_overhead_vs_exhaustive(self):
        ex = ExhaustiveSweepTracker().run(self.ep["H"], self.W, self.cfg.probe_snr_db, seed=2)
        hi = HierarchicalTracker().run(self.ep["H"], self.W, self.cfg.probe_snr_db, seed=2)
        ada = BlockageAwareTracker().run(self.ep["H"], self.W, self.cfg.probe_snr_db, seed=2)
        e_ex = evaluate_tracker(ex, self.ep["H"], self.W, self.ep["blocked"])
        e_hi = evaluate_tracker(hi, self.ep["H"], self.W, self.ep["blocked"])
        e_ad = evaluate_tracker(ada, self.ep["H"], self.W, self.ep["blocked"])
        self.assertGreater(e_ad.overhead_saved_pct, 80.0)
        self.assertGreater(e_ad.eff_se_bps_hz, e_ex.eff_se_bps_hz)
        self.assertGreater(e_hi.overhead_saved_pct, 70.0)


if __name__ == "__main__":
    unittest.main()
