import os
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_repro import dist_signals as ds  # noqa: E402


def write_run(root, name, pred_t, pred_z, y, batch=None):
    d = os.path.join(root, name)
    os.makedirs(d)
    np.savez(os.path.join(d, "dom00_gaussian_noise.npz"), y=y, pred_t=pred_t, pred_z=pred_z)
    if batch is not None:
        np.savez(os.path.join(d, "batch00_gaussian_noise.npz"), **batch)
    return d


class EventAndAlarmTests(unittest.TestCase):
    def test_harm_events_need_three_consecutive_segments(self):
        delta = np.array([0, -6, -6, 0, -5, -7, -9, -1, -6, -6, -6])
        self.assertEqual(ds.harm_events(delta), [(4, 6), (8, 10)])

    def test_first_alarm_requires_k_in_a_row_after_begin(self):
        outside = np.array([1, 0, 1, 1, 0, 1, 1, 1], bool)
        self.assertEqual(ds.first_alarm(outside, 0, 1), 0)
        self.assertEqual(ds.first_alarm(outside, 1, 2), 3)
        self.assertEqual(ds.first_alarm(outside, 4, 3), 7)
        self.assertIsNone(ds.first_alarm(outside, 0, 4))

    def test_self_alarm_ignores_baseline_and_is_two_sided(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 0.01, 60)
        x[3] = 5            # inside the baseline window: never an alarm
        x[40:] -= 1.0       # drop after the baseline: alarm on the k-th segment
        self.assertEqual(ds.self_alarm(x, 0, 10, z_thr=6, k=2), 41)
        self.assertIsNone(ds.self_alarm(x[:40], 0, 10, z_thr=6, k=2))

    def test_ref_thresholds_pool_reference_runs(self):
        lo, hi = ds.ref_thresholds([np.array([0., 1.]), np.array([2., np.nan])], 0.0)
        self.assertEqual((lo, hi), (0.0, 2.0))
        self.assertEqual(ds.ref_alarm(np.array([1., 3., 3.]), lo, hi, 2), 2)


class SignalTests(unittest.TestCase):
    def test_collapse_and_spread_move_signals_in_opposite_directions(self):
        rng = np.random.default_rng(1)
        n = 512 * 3
        y = np.repeat(np.arange(30), 52)[:n]
        pred_z = (y + rng.integers(0, 3, n)) % 1000
        pred_t = pred_z.copy()
        pred_t[512:1024] = 7                          # segment 1: collapse
        pred_t[1024:] = rng.integers(0, 1000, 512)    # segment 2: spread
        s, delta = ds.segment_signals(dict(y=y, pred_t=pred_t, pred_z=pred_z))
        self.assertAlmostEqual(s["log_mode_ratio"][0], 0.0)
        self.assertGreater(s["log_mode_ratio"][1], 1)
        self.assertLess(s["log_ncls_ratio"][1], -1)
        self.assertGreater(s["log_ncls_ratio"][2], 1)
        self.assertGreater(s["hist_ent_diff"][2], 1)
        self.assertEqual(s["hist_tv"][0], 0)
        self.assertEqual(len(delta), 3)

    def test_mean_signals_use_batch_records_weighted_by_batch_size(self):
        n = 1024
        y = pred = np.zeros(n, int)
        flat = np.full((1, 1000), 1e-3)
        peaked = np.full((1, 1000), 1e-4)
        peaked[0, 0] = 1 - 999e-4
        batch = dict(bmean_t=np.concatenate([flat] * 8 + [peaked] * 8),
                     bmean_z=np.concatenate([flat] * 16),
                     bn=np.full(16, 64), ema=np.full(16, np.nan, np.float32),
                     n_reset=np.zeros(16, np.int16), ema_at_reset=np.full(16, np.nan, np.float32))
        with tempfile.TemporaryDirectory() as tmp:
            d = write_run(tmp, "sar_ViT-L-14_confirmation_s201", pred, pred, y, batch)
            s, _ = ds.segment_signals(ds.load_run(d))
        self.assertAlmostEqual(s["mean_kl"][0], 0, places=6)
        self.assertGreater(s["mean_kl"][1], 1)
        self.assertLess(s["mean_ent_diff"][1], -1)
        self.assertGreater(s["log_mean_max_ratio"][1], 5)

    def test_partial_batch_records_are_ignored(self):
        y = np.zeros(512, int)
        with tempfile.TemporaryDirectory() as tmp:
            d = write_run(tmp, "eta_ViT-B-16_paper_s1", y, y, y)
            np.savez(os.path.join(d, "dom01_shot_noise.npz"), y=y, pred_t=y, pred_z=y)
            np.savez(os.path.join(d, "batch00_gaussian_noise.npz"), bn=np.array([512]),
                     bmean_t=np.full((1, 1000), 1e-3), bmean_z=np.full((1, 1000), 1e-3))
            self.assertNotIn("batch", ds.load_run(d))


class EvaluateTests(unittest.TestCase):
    def test_reference_uses_only_harmless_calibration_runs_of_same_backbone(self):
        rng = np.random.default_rng(2)
        n = 512 * 20
        y = rng.integers(0, 1000, n)
        good = y.copy()
        bad = y.copy()
        bad[512 * 10:] = 3  # collapse + harm from segment 10
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "eta_ViT-B-16_calibration_s101", good, good, y)
            write_run(tmp, "tent_ViT-B-16_calibration_s101", bad, good, y)
            write_run(tmp, "tent_ViT-B-16_confirmation_s201", bad, good, y)
            write_run(tmp, "eta_ViT-B-16_confirmation_s201", good, good, y)
            res = ds.evaluate([tmp], q_list=(0.0,), k_list=(1,), self_windows=((2, 4),), z_list=(4.0,))
        self.assertEqual(res["reference"], {"ViT-B-16": ["eta_ViT-B-16_calibration_s101"]})
        row = next(r for r in res["results"] if r["signal"] == "log_mode_ratio" and r["method"] == "ref")
        self.assertEqual(row["runs"]["tent_ViT-B-16_confirmation_s201"], dict(alarm=10, onset=10, n_seg=20))
        self.assertIsNone(row["runs"]["eta_ViT-B-16_confirmation_s201"]["alarm"])
        summary = ds.summarize(res)
        self.assertTrue(all(s["clean_runs"] == 1 and s["harm_runs"] == 1 for s in summary))


class RunnerBatchRecordTests(unittest.TestCase):
    def test_reset_logging_keeps_the_ema_that_triggered_reset(self):
        import torch
        from paper_repro import run_paper

        class ToySAR:
            ema = None

            def reset(self):
                self.ema = None

            def step(self, value):
                self.ema = value
                if value < 0.2:
                    self.reset()

        tta = ToySAR()
        events = run_paper.log_resets(tta)
        p = torch.full((4, 1000), 1e-3)
        tta.step(0.5)
        rec = run_paper.batch_record(p, p, tta, events)
        self.assertEqual((rec["ema"][0], rec["n_reset"][0]), (np.float32(0.5), 0))
        self.assertTrue(np.isnan(rec["ema_at_reset"][0]))
        events.clear()
        tta.step(0.15)
        rec = run_paper.batch_record(p, p, tta, events)
        self.assertTrue(np.isnan(rec["ema"][0]))
        self.assertEqual(rec["n_reset"][0], 1)
        self.assertAlmostEqual(float(rec["ema_at_reset"][0]), 0.15, places=6)
        self.assertEqual(rec["bmean_t"].shape, (1, 1000))
        self.assertEqual(rec["bn"].tolist(), [4])
        self.assertEqual(sorted(rec), sorted(run_paper.BATCH_KEYS))


if __name__ == "__main__":
    unittest.main()
