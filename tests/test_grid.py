import copy
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from paper_repro import grid_summary, pilot_summary, run_grid  # noqa: E402

SEG = 512


def write_run(root, method, mult, delta_segments, reset_batches=(), seed=301, low_conf_segs=()):
    """구간별 Δ가 정해진 가짜 실행. Δ<0 구간은 TTA가 클래스 0으로 몰려 틀린다."""
    lr = run_grid.lr_of(method, mult)
    d = os.path.join(root, f"{method}_x{mult:g}", f"{method}_ViT-B-16_calibration_s{seed}")
    os.makedirs(d)
    n = len(delta_segments) * SEG
    y = np.arange(n) % 1000
    y[y == 0] = 1
    pred_z, pred_t = y.copy(), y.copy()
    for i, dl in enumerate(delta_segments):
        k = int(round(-dl / 100 * SEG))
        if k > 0:
            pred_t[i * SEG:i * SEG + k] = 0
    ent_t = np.full(n, 1.0, np.float32)
    for s in low_conf_segs:
        ent_t[s * SEG:(s + 1) * SEG] = 5.0
    nb = n // 64
    n_reset = np.zeros(nb, np.int16)
    n_reset[list(reset_batches)] = 1
    ema_at = np.full(nb, np.nan, np.float32)
    ema_at[list(reset_batches)] = 0.19
    np.savez(os.path.join(d, "dom00_gaussian_noise.npz"), y=y, pred_t=pred_t, pred_z=pred_z, ent_t=ent_t)
    np.savez(os.path.join(d, "batch00_gaussian_noise.npz"), bn=np.full(nb, 64, np.int32), n_reset=n_reset,
             ema=np.linspace(0.6, 0.1, nb).astype(np.float32), ema_at_reset=ema_at,
             bmean_t=np.full((nb, 1000), 1e-3, np.float32), bmean_z=np.full((nb, 1000), 1e-3, np.float32))
    meta = dict(method=method, seed=seed, lr=lr, arch="ViT-B-16", role="calibration", domains=["gaussian_noise"],
                identity=dict(lr_override=lr, limit_batches=0))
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


class RunSummaryTests(unittest.TestCase):
    def test_silent_window_runs_from_harm_onset_to_first_sar_reset(self):
        delta = [0] * 10 + [-10] * 10 + [0] * 4  # 손해 구간 10~19
        with tempfile.TemporaryDirectory() as tmp:
            d = write_run(tmp, "sar", 10.0, delta, reset_batches=[8 * 16])  # 16구간 시작에서 SAR 초기화
            row, seg_delta, _ = pilot_summary.summarize_run(d)
        self.assertEqual(row["harm_events"], [[10, 19]])
        self.assertEqual(row["event_shape"], ["몰림"])
        self.assertEqual(row["reset_samples"], [16 * SEG])
        (w,) = row["silent_windows"]
        self.assertEqual((w["onset_sample"], w["first_reset_sample"], w["window_samples"]), (10 * SEG, 16 * SEG, 6 * SEG))
        self.assertTrue(w["silent"])
        self.assertAlmostEqual(w["window_mean_delta"], float(np.mean(seg_delta[10:16])))

    def test_reset_right_at_onset_is_not_silent_and_no_reset_runs_to_end(self):
        delta = [0] * 4 + [-10] * 5 + [0] * 3
        with tempfile.TemporaryDirectory() as tmp:
            early = write_run(tmp, "sar", 30.0, delta, reset_batches=[8 * 4 + 3])
            never = write_run(tmp, "sar", 1.0, delta)
            (w1,) = pilot_summary.summarize_run(early)[0]["silent_windows"]
            (w2,) = pilot_summary.summarize_run(never)[0]["silent_windows"]
        self.assertFalse(w1["silent"])
        self.assertEqual((w2["first_reset_sample"], w2["window_samples"]), (None, 8 * SEG))


class FloorBridgeTests(unittest.TestCase):
    def test_floor_segment_does_not_split_a_collapse(self):
        from paper_repro import dist_signals as ds
        delta = [-15, -15, -15, -4.1, -15, -15, -15]
        zs = [15, 15, 15, 4.1, 15, 15, 15]
        self.assertEqual(ds.harm_events(delta), [(0, 2), (4, 6)])  # PREREG v3 그대로
        self.assertEqual(ds.harm_events(delta, zs_acc=zs), [(0, 6)])

    def test_floor_segments_never_start_end_or_lengthen_an_event(self):
        from paper_repro import dist_signals as ds
        zs = [3, 3, 15, 15, 3, 3, 15]
        self.assertEqual(ds.harm_events([-3, -3, -15, -15, -3, -3, 0], zs_acc=zs), [])  # 실제 손해 2구간뿐
        self.assertEqual(ds.harm_events([-3, -15, -15, -15, -3, 0, 0], zs_acc=zs), [(1, 3)])
        # zero-shot이 낮아도 TTA가 같거나 나으면 판정 불가로 이어 주지 않는다
        self.assertEqual(ds.harm_events([-15, -15, -15, 0, -15, -15, -15], zs_acc=[15, 15, 15, 3, 15, 15, 15]),
                         [(0, 2), (4, 6)])

    def test_run_summary_uses_zero_shot_floor(self):
        delta = [0, -10, -10, -10, -10, -10]
        with tempfile.TemporaryDirectory() as tmp:
            d = write_run(tmp, "tent", 1.0, delta)
            f = os.path.join(d, "dom00_gaussian_noise.npz")
            a = dict(np.load(f))
            s = slice(3 * SEG, 4 * SEG)  # 구간 3: zero-shot 2%, TTA 0%
            wrong = (a["y"][s] + 1) % 1000
            a["pred_z"][s] = wrong
            a["pred_z"][3 * SEG:3 * SEG + 10] = a["y"][3 * SEG:3 * SEG + 10]
            a["pred_t"][s] = wrong
            np.savez(f, **a)
            row = pilot_summary.summarize_run(d)[0]
        self.assertEqual(row["harm_events"], [[1, 5]])


class GridSummaryTests(unittest.TestCase):
    def test_cells_aggregate_seeds_and_count_stuck_segments(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "tent", 1.0, [0] * 4 + [-10] * 4, seed=301)
            write_run(tmp, "tent", 1.0, [0] * 8, seed=302)
            write_run(tmp, "sar", 30.0, [0] + [-20] * 7, seed=301, low_conf_segs=range(1, 8))
            table = grid_summary.main(["--root", tmp])
            self.assertTrue(os.path.exists(os.path.join(tmp, "grid_summary.md")))
            with open(os.path.join(tmp, "grid_summary.json"), encoding="utf-8") as f:
                saved = json.load(f)
        tent = next(c for c in table if c["method"] == "tent")
        sar = next(c for c in table if c["method"] == "sar")
        self.assertEqual((tent["mult"], tent["n_runs"], tent["harmed_runs"], tent["seeds"]), (1.0, 2, 1, [301, 302]))
        self.assertAlmostEqual(tent["mean_delta"], -2.5, places=1)
        self.assertEqual(tent["median_first_onset_seg"], 4)
        self.assertEqual(tent["sar_resets"], None)
        self.assertEqual((sar["mult"], sar["reliable_zero_segments"], sar["sar_resets"]), (30.0, [7], [0]))
        self.assertEqual(len(saved["runs"]), 3)

    def test_running_run_is_listed_but_kept_out_of_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_run(tmp, "eta", 1.0, [0] * 4, seed=301)
            d = write_run(tmp, "eta", 1.0, [-20] * 4, seed=302)
            meta_path = os.path.join(d, "meta.json")
            with open(meta_path, encoding="utf-8") as f:
                meta = json.load(f)
            meta["domains"].append("shot_noise")  # 두 번째 손상은 아직 안 끝남
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f)
            table = grid_summary.main(["--root", tmp])
            with open(os.path.join(tmp, "grid_summary.json"), encoding="utf-8") as f:
                saved = json.load(f)
        (cell,) = table
        self.assertEqual((cell["n_runs"], cell["seeds"], cell["harmed_runs"]), (1, [301], 0))
        self.assertEqual(len(saved["runs"]), 2)


class RunGridTests(unittest.TestCase):
    def args(self, out, **kw):
        a = dict(arch="ViT-B-16", role="calibration", n_domains=3, limit_batches=0, methods=["tent", "sar"],
                 mults=[1.0, 10.0], seeds=[301], grad_ckpt=False, out=out)
        a.update(kw)
        return types.SimpleNamespace(**a)

    def test_learning_rate_is_paper_value_times_multiplier(self):
        self.assertEqual(run_grid.lr_of("tent", 1.0), 0.00025)
        self.assertAlmostEqual(run_grid.lr_of("sar", 30.0), 0.03)
        cmd = run_grid.command("py", self.args("/o"), "eta", 301, 3.0, "a" * 40)
        self.assertEqual(float(cmd[cmd.index("--lr") + 1]), run_grid.lr_of("eta", 3.0))
        self.assertEqual(cmd[cmd.index("--method") + 1], "eta")
        self.assertEqual(os.path.basename(cmd[cmd.index("--out") + 1]), "eta_x3")
        self.assertNotIn("--limit_batches", cmd)

    def test_jobs_finish_one_seed_grid_before_the_next(self):
        a = self.args("/o", seeds=[301, 302])
        self.assertEqual(run_grid.jobs(a)[:4], [(301, 1.0, "tent"), (301, 1.0, "sar"), (301, 10.0, "tent"),
                                                (301, 10.0, "sar")])
        self.assertEqual(run_grid.jobs(a)[4][0], 302)

    def test_cells_pick_part_of_the_frozen_grid(self):
        a = self.args("/o", seeds=[301, 302], methods=["tent", "eta", "sar"], mults=[0.3, 1.0, 3.0, 10.0, 30.0],
                      cells=["eta:3", "eta:10", "sar:1", "sar:3", "sar:10"])
        todo = run_grid.jobs(a)
        self.assertEqual(len(todo), 10)  # seed 301 칸은 끝나 있으면 실행 때 건너뛴다
        self.assertEqual([j for j in todo if j[0] == 302],
                         [(302, 1.0, "sar"), (302, 3.0, "eta"), (302, 3.0, "sar"), (302, 10.0, "eta"), (302, 10.0, "sar")])
        for bad in (["eta:5"], ["foo:1"], ["eta"]):
            with self.assertRaises(ValueError):
                run_grid.jobs(self.args("/o", cells=bad))

    def test_finished_needs_every_domain_and_rejects_other_settings(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = write_run(tmp, "sar", 10.0, [0] * 4)
            lr = run_grid.lr_of("sar", 10.0)
            self.assertTrue(run_grid.finished(d, lr, 0))
            os.remove(os.path.join(d, "batch00_gaussian_noise.npz"))
            self.assertFalse(run_grid.finished(d, lr, 0))
            with self.assertRaises(ValueError):
                run_grid.finished(d, run_grid.lr_of("sar", 30.0), 0)
            self.assertFalse(run_grid.finished(os.path.join(tmp, "missing"), lr, 0))

    def test_plan_is_frozen_but_seeds_can_be_added(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_grid.freeze_plan(tmp, self.args(tmp))
            plan = run_grid.freeze_plan(tmp, self.args(tmp, seeds=[302]))
            self.assertEqual(plan["seeds"], [301, 302])
            with self.assertRaises(ValueError):
                run_grid.freeze_plan(tmp, self.args(tmp, mults=[1.0, 3.0]))


class GridNotebookTests(unittest.TestCase):
    def test_notebook_runs_the_grid_with_embedded_source(self):
        from paper_repro import make_grid_colab
        cells = make_grid_colab.cells(payload=b"payload")
        code = "\n".join(text for kind, text in cells if kind == "code")
        self.assertIn("run_grid.py", code)
        self.assertIn("MULTS = [0.3, 1.0, 3.0, 10.0, 30.0]", code)
        self.assertIn("install_bundle(PAYLOAD", code)
        self.assertIn("CELLS = ['eta:3', 'eta:10', 'sar:1', 'sar:3', 'sar:10']", code)
        self.assertIn("'--cells', *CELLS", code)


if __name__ == "__main__":
    unittest.main()
