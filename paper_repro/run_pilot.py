"""실험 #4 소규모 파일럿: SAR 학습률 사다리 (탐색, 사전등록 확인 실험이 아님).

SAR ViT-B/16을 학습률만 바꿔 같은 스트림에 돌린다. 목적은 SAR가 나빠지는 조건과,
나빠진 뒤 SAR 자체 초기화(EMA < 0.2)까지 걸리는 시간을 보는 것이다.

- 스트림: 보정용 클래스 400개(확인용 600개는 건드리지 않음), 손상마다 앞 LIMIT_BATCHES 배치만.
- 학습률마다 출력 폴더를 나눈다: <out>/lr0.003/sar_ViT-B-16_calibration_s301
- 끝난 실행(meta의 손상 전부에 dom·batch 파일이 있음)은 건너뛴다. 중간에 끊긴 실행은 run_paper가 이어서 돌린다.
- 계획(pilot_plan.json)을 처음 실행 때 고정한다. 설정을 바꾸려면 새 출력 폴더를 쓴다. seed 추가는 허용한다.

예: python paper_repro/run_pilot.py --python <venv python> --out <폴더> --data_revision <40자리 SHA>
"""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_LRS = (0.001, 0.003, 0.01, 0.03)  # 0.001 = 논문 SAR의 ViT 학습률
DEFAULT_SEEDS = (301,)


def lr_dir(out, lr):
    return Path(out) / f"lr{lr:g}"


def run_dir(out, arch, role, seed, lr):
    return lr_dir(out, lr) / f"sar_{arch}_{role}_s{seed}"


def finished(path, lr, limit_batches):
    """meta에 적힌 손상이 모두 끝났는지. limit_batches 실행은 complete.json을 쓰지 않는다."""
    meta_path = Path(path) / "meta.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ident = meta["identity"]
    if ident.get("sar_lr") != lr or ident.get("limit_batches") != limit_batches:
        raise ValueError(f"{path}: 다른 설정의 실행이 이미 있습니다. 새 출력 폴더를 쓰세요.")
    return all((Path(path) / f"dom{i:02d}_{d}.npz").exists() and (Path(path) / f"batch{i:02d}_{d}.npz").exists()
               for i, d in enumerate(meta["domains"]))


def command(python, args, seed, lr, data_revision):
    cmd = [str(python), str(ROOT / "paper_repro/run_paper.py"), "--method", "sar", "--arch", args.arch,
           "--role", args.role, "--seed", str(seed), "--n_domains", str(args.n_domains),
           "--limit_batches", str(args.limit_batches), "--sar_lr", repr(lr),
           "--data_revision", data_revision, "--out", str(lr_dir(args.out, lr))]
    if args.grad_ckpt:
        cmd.append("--grad_ckpt")
    return cmd


def freeze_plan(out, args):
    plan = dict(experiment="exp4_pilot_lr", arch=args.arch, role=args.role, n_domains=args.n_domains,
                limit_batches=args.limit_batches, lrs=list(args.lrs), grad_ckpt=args.grad_ckpt)
    path = Path(out) / "pilot_plan.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        old_seeds = old.pop("seeds", [])
        if old != plan:
            raise ValueError("pilot_plan.json과 설정이 다릅니다. 새 출력 폴더를 쓰세요.")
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
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--lrs", type=float, nargs="+", default=list(DEFAULT_LRS))
    ap.add_argument("--n_domains", type=int, default=3)
    ap.add_argument("--limit_batches", type=int, default=100, help="손상마다 앞에서 몇 배치(64장)만 쓸지")
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--summary_only", action="store_true", help="GPU 없이 요약만 다시 만든다")
    args = ap.parse_args(argv)
    if args.limit_batches < 1 or any(not lr > 0 for lr in args.lrs) or len(set(args.lrs)) != len(args.lrs):
        ap.error("limit_batches must be positive and learning rates positive and distinct")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.out = out
    from paper_repro import pilot_summary
    if args.summary_only:
        pilot_summary.main(["--root", str(out)])
        return
    from paper_repro.colab_session import data_revision, gpu_info, run_logged
    freeze_plan(out, args)
    print("GPU:", json.dumps(gpu_info(args.python)), flush=True)
    sha = data_revision(args.python, out, args.data_revision)
    total = len(args.seeds) * len(args.lrs)
    done = 0
    for seed in args.seeds:
        for lr in args.lrs:
            done += 1
            path = run_dir(out, args.arch, args.role, seed, lr)
            if finished(path, lr, args.limit_batches):
                print(f"[{done}/{total}] SKIP 끝난 실행: {path}", flush=True)
                continue
            print(f"[{done}/{total}] seed {seed}, 학습률 {lr:g}", flush=True)
            run_logged(command(args.python, args, seed, lr, sha), out / "logs" / f"pilot_s{seed}_lr{lr:g}.log")
    pilot_summary.main(["--root", str(out)])


if __name__ == "__main__":
    main()
