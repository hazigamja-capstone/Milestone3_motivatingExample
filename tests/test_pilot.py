import copy
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_repro import pilot_summary, run_pilot  # noqa: E402

SEG = 512


def write_pilot_run(root, lr, delta_segments, reset_batches, seed=301):
    """구간별 Δ가 정해진 가짜 SAR 실행. Δ<0 구간은 TTA가 클래스 0으로 몰려 틀린다."""
    d = os.path.join(root, f"lr{lr:g}", f"sar_ViT-B-16_calibration_s{seed}")
    os.makedirs(d)
    n = len(delta_segments) * SEG
    y = np.arange(n) % 1000 + 0
    y[y == 0] = 1
    pred_z = y.copy()
    pred_t = y.copy()
    for i, dl in enumerate(delta_segments):
        k = int(round(-dl / 100 * SEG))
        if k > 0:
            pred_t[i * SEG:i * SEG + k] = 0
    nb = n // 64
    n_reset = np.zeros(nb, np.int16)
    n_reset[reset_batches] = 1
    ema = np.linspace(0.6, 0.1, nb).astype(np.float32)
    ema_at = np.full(nb, np.nan, np.float32)
    ema_at[reset_batches] = 0.19
    np.savez(os.path.join(d, "dom00_gaussian_noise.npz"), y=y, pred_t=pred_t, pred_z=pred_z)
    np.savez(os.path.join(d, "batch00_gaussian_noise.npz"), bn=np.full(nb, 64, np.int32), n_reset=n_reset,
             ema=ema, ema_at_reset=ema_at, bmean_t=np.full((nb, 1000), 1e-3, np.float32),
             bmean_z=np.full((nb, 1000), 1e-3, np.float32))
    meta = dict(seed=seed, lr=lr, arch="ViT-B-16", role="calibration", domains=["gaussian_noise"],
                identity=dict(sar_lr=lr, limit_batches=100))
    with open(os.path.join(d, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f)
    return d


class SetLrTests(unittest.TestCase):
    def test_learning_rate_survives_reset(self):
        import torch
        from paper_repro import run_paper

        p = torch.nn.Parameter(torch.zeros(2))
        opt = torch.optim.SGD([p], lr=0.001, momentum=0.9)
        tta = types.SimpleNamespace(optimizer=opt, optimizer_state=copy.deepcopy(opt.state_dict()))
        run_paper.set_lr(tta, 0.03)
        self.assertEqual(opt.param_groups[0]["lr"], 0.03)
        opt.load_state_dict(tta.optimizer_state)  # 논문 TTAMethod.reset()이 하는 일
        self.assertEqual(opt.param_groups[0]["lr"], 0.03)


class PilotSummaryTests(unittest.TestCase):
    def test_silent_window_runs_from_harm_onset_to_first_sar_reset(self):
        delta = [0] * 10 + [-10] * 10 + [0] * 4  # 손해 구간 10~19
        with tempfile.TemporaryDirectory() as tmp:
            d = write_pilot_run(tmp, 0.01, delta, reset_batches=[8 * 16])  # 16구간 시작에서 SAR 초기화
            row, seg_delta, _ = pilot_summary.summarize_run(d)
        self.assertEqual(row["harm_events"], [[10, 19]])
        self.assertEqual(row["event_shape"], ["몰림"])
        self.assertEqual(row["n_resets"], 1)
        self.assertEqual(row["reset_samples"], [16 * SEG])
        (w,) = row["silent_windows"]
        self.assertEqual((w["onset_sample"], w["first_reset_sample"], w["window_samples"]), (10 * SEG, 16 * SEG, 6 * SEG))
        self.assertTrue(w["silent"])
        self.assertAlmostEqual(w["window_mean_delta"], float(np.mean(seg_delta[10:16])))
        self.assertAlmostEqual(row["delta"], float(np.mean(seg_delta)), places=6)

    def test_reset_right_at_onset_is_not_silent_and_no_reset_runs_to_end(self):
        delta = [0] * 4 + [-10] * 5 + [0] * 3
        with tempfile.TemporaryDirectory() as tmp:
            early = write_pilot_run(tmp, 0.03, delta, reset_batches=[8 * 4 + 3])
            never = write_pilot_run(tmp, 0.001, delta, reset_batches=[])
            (w1,) = pilot_summary.summarize_run(early)[0]["silent_windows"]
            (w2,) = pilot_summary.summarize_run(never)[0]["silent_windows"]
            rows = pilot_summary.main(["--root", tmp])
            self.assertTrue(os.path.exists(os.path.join(tmp, "pilot_summary.md")))
        self.assertFalse(w1["silent"])
        self.assertEqual((w2["first_reset_sample"], w2["window_samples"]), (None, 8 * SEG))
        self.assertEqual([r["lr"] for r in rows], [0.001, 0.03])


class RunPilotTests(unittest.TestCase):
    def args(self, out, **kw):
        a = dict(arch="ViT-B-16", role="calibration", n_domains=3, limit_batches=100, lrs=[0.001, 0.01],
                 seeds=[301], grad_ckpt=False, out=out)
        a.update(kw)
        return types.SimpleNamespace(**a)

    def test_command_targets_separate_folder_per_learning_rate(self):
        cmd = run_pilot.command("py", self.args("/o"), 301, 0.01, "a" * 40)
        self.assertEqual(cmd[cmd.index("--sar_lr") + 1], "0.01")
        self.assertEqual(cmd[cmd.index("--method") + 1], "sar")
        self.assertEqual(os.path.basename(cmd[cmd.index("--out") + 1]), "lr0.01")
        self.assertNotIn("--grad_ckpt", cmd)

    def test_finished_needs_every_domain_and_rejects_other_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = write_pilot_run(tmp, 0.01, [0] * 4, reset_batches=[])
            self.assertTrue(run_pilot.finished(d, 0.01, 100))
            os.remove(os.path.join(d, "batch00_gaussian_noise.npz"))
            self.assertFalse(run_pilot.finished(d, 0.01, 100))
            with self.assertRaises(ValueError):
                run_pilot.finished(d, 0.03, 100)
            self.assertFalse(run_pilot.finished(os.path.join(tmp, "missing"), 0.01, 100))

    def test_plan_is_frozen_but_seeds_can_be_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_pilot.freeze_plan(tmp, self.args(tmp))
            plan = run_pilot.freeze_plan(tmp, self.args(tmp, seeds=[302]))
            self.assertEqual(plan["seeds"], [301, 302])
            with self.assertRaises(ValueError):
                run_pilot.freeze_plan(tmp, self.args(tmp, lrs=[0.001, 0.1]))


class PilotNotebookTests(unittest.TestCase):
    def test_notebook_runs_the_pilot_with_embedded_source(self):
        from paper_repro import make_pilot_colab
        cells = make_pilot_colab.cells(payload=b"payload")
        code = "\n".join(text for kind, text in cells if kind == "code")
        self.assertIn("run_pilot.py", code)
        self.assertIn("LRS = [0.001, 0.003, 0.01, 0.03]", code)
        self.assertIn("install_bundle(PAYLOAD", code)
        self.assertNotIn("colab_session.py'", code)


if __name__ == "__main__":
    unittest.main()
