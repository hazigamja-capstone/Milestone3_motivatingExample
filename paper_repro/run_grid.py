"""실험 #5 CLIP TTA 손해 조건 지도: 방법 × 학습률 배수 격자 실행기 (탐색, 확인 실험 아님).

같은 스트림에 Tent·ETA·SAR를 논문 학습률의 여러 배수로 돌려 zero-shot보다 나빠지는 조건을 찾는다.

- 논문 학습률: Tent·ETA 0.00025(SGD), SAR 0.001(ViT에서 논문 코드가 고정). 배수 1이 논문 설정이다.
- 스트림: 보정용 클래스 400개(확인용 600개는 건드리지 않음), 노이즈 손상 3개 전체(실행당 60,000장).
- 출력: <out>/<방법>_x<배수>/<방법>_<모델>_calibration_s<seed>
- 순서: seed → 배수 → 방법. 첫 seed가 끝나면 격자 한 벌이 완성된다.
- 끝난 실행은 건너뛰고, 끊긴 실행은 run_paper가 이어서 돌린다.
- 계획(grid_plan.json)은 첫 실행 때 고정한다. seed 추가만 허용하고, 다른 설정은 새 출력 폴더를 쓴다.
- --cells로 격자 안의 일부 칸만 돌 수 있다(예: seed 302는 경계 칸만). 계획은 바뀌지 않는다.

예: python paper_repro/run_grid.py --python <venv python> --out <폴더> [--data_revision <SHA>]
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_LR = {"tent": 0.00025, "eta": 0.00025, "sar": 0.001}  # 논문 코드가 실제로 쓰는 값 (실험 #3 meta)
DEFAULT_METHODS = ("tent", "eta", "sar")
DEFAULT_MULTS = (0.3, 1.0, 3.0, 10.0, 30.0)
DEFAULT_SEEDS = (301, 302)


def lr_of(method, mult):
    return BASE_LR[method] * mult


def cell_dir(out, method, mult):
    return Path(out) / f"{method}_x{mult:g}"


def run_dir(out, method, arch, role, seed, mult):
    return cell_dir(out, method, mult) / f"{method}_{arch}_{role}_s{seed}"


def finished(path, lr, limit_batches):
    """meta에 적힌 손상이 모두 끝났는지. limit_batches 실행은 complete.json을 쓰지 않으므로 파일로 판단한다."""
    meta_path = Path(path) / "meta.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ident = meta["identity"]
    if ident.get("lr_override") != lr or ident.get("limit_batches") != limit_batches:
        raise ValueError(f"{path}: 다른 설정의 실행이 이미 있습니다. 새 출력 폴더를 쓰세요.")
    return all((Path(path) / f"dom{i:02d}_{d}.npz").exists() and (Path(path) / f"batch{i:02d}_{d}.npz").exists()
               for i, d in enumerate(meta["domains"]))


def command(python, args, method, seed, mult, data_revision):
    cmd = [str(python), str(ROOT / "paper_repro/run_paper.py"), "--method", method, "--arch", args.arch,
           "--role", args.role, "--seed", str(seed), "--n_domains", str(args.n_domains),
           "--lr", repr(lr_of(method, mult)), "--data_revision", data_revision,
           "--out", str(cell_dir(args.out, method, mult))]
    if args.limit_batches:
        cmd += ["--limit_batches", str(args.limit_batches)]
    if args.grad_ckpt:
        cmd.append("--grad_ckpt")
    return cmd


def parse_cells(specs, methods, mults):
    """'eta:3' 꼴 칸 목록을 {(방법, 배수)}로. 고정된 격자 안의 칸만 허용한다."""
    cells = set()
    for spec in specs:
        method, _, mult = spec.partition(":")
        try:
            cell = (method, float(mult))
        except ValueError:
            raise ValueError(f"칸 형식은 방법:배수 입니다 (예: eta:3): {spec}") from None
        if method not in methods or cell[1] not in mults:
            raise ValueError(f"격자에 없는 칸입니다: {spec}")
        cells.add(cell)
    return cells


def jobs(args):
    cells = parse_cells(args.cells, args.methods, args.mults) if getattr(args, "cells", None) else None
    return [(seed, mult, method) for seed in args.seeds for mult in args.mults for method in args.methods
            if cells is None or (method, mult) in cells]


def freeze_plan(out, args):
    plan = dict(experiment="exp5_harm_map", arch=args.arch, role=args.role, n_domains=args.n_domains,
                limit_batches=args.limit_batches, methods=list(args.methods), mults=list(args.mults),
                base_lr={m: BASE_LR[m] for m in args.methods}, grad_ckpt=args.grad_ckpt)
    path = Path(out) / "grid_plan.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old_seeds = old.pop("seeds", [])
        if old != plan:
            raise ValueError("grid_plan.json과 설정이 다릅니다. 새 출력 폴더를 쓰세요.")
        plan["seeds"] = sorted(set(old_seeds) | set(args.seeds))
    else:
        plan["seeds"] = sorted(args.seeds)
    path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", default=sys.executable, help="논문 코드가 설치된 Python")
    ap.add_argument("--out", required=True)
    ap.add_argument("--data_revision", help="HF 데이터셋 40자리 SHA. 없으면 출력 폴더에 고정된 값을 쓰거나 새로 받는다")
    ap.add_argument("--arch", default="ViT-B-16")
    ap.add_argument("--role", default="calibration", choices=("calibration",))
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=sorted(BASE_LR))
    ap.add_argument("--mults", type=float, nargs="+", default=list(DEFAULT_MULTS), help="논문 학습률에 곱할 배수")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--cells", nargs="+", help="이 칸만 돈다 (예: eta:3 sar:10). 격자 계획은 그대로이고 실행만 고른다")
    ap.add_argument("--n_domains", type=int, default=3)
    ap.add_argument("--limit_batches", type=int, default=0, help="손상마다 앞 몇 배치만 (0 = 전체)")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--summary_only", action="store_true", help="GPU 없이 요약만 다시 만든다")
    args = ap.parse_args(argv)
    if (args.limit_batches < 0 or any(not m > 0 for m in args.mults) or len(set(args.mults)) != len(args.mults)
            or len(set(args.methods)) != len(args.methods)):
        ap.error("multipliers must be positive and distinct, methods distinct, limit_batches nonnegative")
    if args.cells:
        try:
            parse_cells(args.cells, args.methods, args.mults)
        except ValueError as e:
            ap.error(str(e))
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.out = out
    from paper_repro import grid_summary
    if args.summary_only:
        grid_summary.main(["--root", str(out)])
        return
    from paper_repro.colab_session import data_revision, gpu_info, run_logged
    freeze_plan(out, args)
    print("GPU:", json.dumps(gpu_info(args.python)), flush=True)
    sha = data_revision(args.python, out, args.data_revision)
    todo = jobs(args)
    for k, (seed, mult, method) in enumerate(todo, 1):
        path = run_dir(out, method, args.arch, args.role, seed, mult)
        if finished(path, lr_of(method, mult), args.limit_batches):
            print(f"[{k}/{len(todo)}] SKIP 끝난 실행: {path}", flush=True)
            continue
        print(f"[{k}/{len(todo)}] {method} 학습률 x{mult:g} ({lr_of(method, mult):g}), seed {seed}", flush=True)
        run_logged(command(args.python, args, method, seed, mult, sha),
                   out / "logs" / f"{method}_x{mult:g}_s{seed}.log")
        grid_summary.main(["--root", str(out)])  # 실행마다 갱신해 중간에 끊겨도 표가 남는다
    grid_summary.main(["--root", str(out)])


if __name__ == "__main__":
    main()
