"""실험 #4 소규모 파일럿 요약: SAR가 언제 나빠지고, SAR 자체 초기화보다 얼마나 먼저 나빠지는가.

탐색 분석이다. 정답은 손해 판정과 요약에만 쓴다.

실행마다 보는 것
  - TTA·zero-shot 전체 정확도와 차이(Δ)
  - 손해 사건: Δ ≤ -5%p 인 512장 구간이 3개 이상 연속 (PREREG v3와 같음).
    다만 zero-shot 정확도가 5% 미만이라 -5%p에 닿을 수 없는 구간(Δ < 0)은 사건을 끊지 않는다.
  - SAR 자체 초기화(EMA < 0.2) 시점과 그 직전 EMA
  - 조용한 손해 구간: 손해 시작부터 그 뒤 첫 SAR 초기화(없으면 실행 끝)까지
    길이(장)와 평균 Δ. 초기화가 손해 시작보다 2구간 이상 늦으면 '조용함'으로 표시.
  - 손해 구간의 모양: 퍼짐 차이(hist_ent_diff) 평균이 음수면 몰림, 양수면 퍼짐

예: python -m paper_repro.pilot_summary --root <파일럿 출력 폴더>
"""
import argparse
import glob
import json
import math
import os

import numpy as np

from paper_repro import dist_signals as ds

SEG = ds.SEG
SILENT_MIN_SEGS = 2


def find_runs(root):
    """root 아래 meta.json이 있는 SAR 실행 폴더. 끝난 손상까지만 읽는다."""
    runs = []
    for meta_path in sorted(glob.glob(os.path.join(root, "**", "meta.json"), recursive=True)):
        run_dir = os.path.dirname(meta_path)
        if glob.glob(os.path.join(run_dir, "dom*.npz")):
            runs.append(run_dir)
    return runs


def reset_samples(batch):
    """SAR 자체 초기화가 일어난 배치의 시작 샘플 번호 (초기화는 그 배치 처리 중에 일어난다)."""
    start = np.concatenate([[0], np.cumsum(batch["bn"])[:-1]])
    hit = batch["n_reset"] > 0
    return start[hit].astype(int), batch["ema_at_reset"][hit]


def silent_windows(delta, events, resets, n_samples):
    out = []
    for s, e in events:
        onset = s * SEG
        later = [r for r in resets if r >= onset]
        end = later[0] if later else n_samples
        end_seg = max(s + 1, min(len(delta), math.ceil(end / SEG)))
        out.append(dict(onset_seg=int(s), event_end_seg=int(e), onset_sample=int(onset),
                        first_reset_sample=int(later[0]) if later else None,
                        window_samples=int(end - onset), window_mean_delta=float(np.mean(delta[s:end_seg])),
                        silent=bool(end - onset >= SILENT_MIN_SEGS * SEG)))
    return out


def summarize_run(run_dir):
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    data = ds.load_run(run_dir)
    sig, delta = ds.segment_signals(data)
    y = data["y"]
    acc_t = 100 * float((data["pred_t"] == y).mean())
    acc_z = 100 * float((data["pred_z"] == y).mean())
    events = ds.harm_events(delta, zs_acc=ds.zs_segment_acc(data))  # 바닥 구간이 붕괴를 둘로 쪼개지 않게
    row = dict(run=os.path.relpath(run_dir), seed=meta["seed"], lr=meta.get("lr"), arch=meta["arch"],
               role=meta["role"], domains=meta["domains"],
               domains_done=len(glob.glob(os.path.join(run_dir, "dom*.npz"))),
               n_samples=int(len(y)), n_segments=int(len(delta)),
               acc_tta=acc_t, acc_zs=acc_z, delta=acc_t - acc_z,
               worst_seg_delta=float(delta.min()) if len(delta) else None,
               harm_segments=int((delta <= -5).sum()), harm_events=[list(map(int, e)) for e in events])
    ent = sig["hist_ent_diff"]
    row["event_shape"] = ["몰림" if np.mean(ent[s:e + 1]) < 0 else "퍼짐" for s, e in events]
    row["hist_ent_diff_range"] = [float(ent.min()), float(ent.max())] if len(ent) else None
    if "batch" in data:
        b = data["batch"]
        resets, ema_at = reset_samples(b)
        ema = b["ema"]
        row.update(n_resets=int(b["n_reset"].sum()), reset_samples=resets.tolist(),
                   ema_at_reset=[float(v) for v in ema_at],
                   ema_min=float(np.nanmin(ema)) if np.isfinite(ema).any() else None,
                   silent_windows=silent_windows(delta, events, resets.tolist(), len(y)))
    else:
        row.update(n_resets=None, reset_samples=None, ema_at_reset=None, ema_min=None, silent_windows=None)
    return row, delta, data.get("batch")


def table(rows):
    head = ("| seed | 학습률 | 손상 | 장 | TTA | ZS | Δ | 최악 구간 Δ | 손해 사건 | 모양 | SAR 초기화 | EMA 최솟값 "
            "| 조용한 손해 (장, 평균 Δ) |")
    lines = [head, "|" + "---|" * 13]
    for r in rows:
        windows = r["silent_windows"]
        quiet = "기록 없음" if windows is None else (", ".join(
            f"{w['window_samples']:,} ({w['window_mean_delta']:+.1f})" + ("" if w["silent"] else " 짧음")
            for w in windows) or "-")
        lines.append(
            f"| {r['seed']} | {r['lr']:g} | {r['domains_done']}/{len(r['domains'])} | {r['n_samples']:,} "
            f"| {r['acc_tta']:.1f} | {r['acc_zs']:.1f} | {r['delta']:+.1f} | {r['worst_seg_delta']:+.1f} "
            f"| {len(r['harm_events'])} | {', '.join(r['event_shape']) or '-'} "
            f"| {'-' if r['n_resets'] is None else r['n_resets']} "
            f"| {'-' if r['ema_min'] is None else format(r['ema_min'], '.3f')} | {quiet} |")
    return "\n".join(lines)


def plot(results, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(len(results), 1, figsize=(10, 2.6 * len(results)), squeeze=False)
    for ax, (row, delta, batch) in zip(axes[:, 0], results):
        x = (np.arange(len(delta)) + 0.5) * SEG
        ax.plot(x, delta, color="#3b6ea8", lw=1.2, label="Δ (TTA − ZS, %p)")
        ax.axhline(0, color="#999", lw=0.6)
        ax.axhline(-5, color="#c44", lw=0.6, ls=":")
        for s, e in row["harm_events"]:
            ax.axvspan(s * SEG, (e + 1) * SEG, color="#c44", alpha=0.12)
        ax.set_ylabel("Δ (%p)")
        ax.set_title(f"seed {row['seed']}  lr {row['lr']:g}  Δ {row['delta']:+.1f}%p", fontsize=9, loc="left")
        if batch is not None:
            start = np.concatenate([[0], np.cumsum(batch["bn"])[:-1]])
            ax2 = ax.twinx()
            ax2.plot(start, batch["ema"], color="#d08a2c", lw=0.8, label="SAR EMA")
            ax2.axhline(0.2, color="#d08a2c", lw=0.6, ls="--")
            ax2.set_ylabel("EMA")
            for r in row["reset_samples"]:
                ax.axvline(r, color="#d08a2c", lw=0.8)
    axes[-1, 0].set_xlabel("images processed")  # Colab 기본 글꼴에 한글이 없다
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    args = ap.parse_args(argv)
    results = [summarize_run(d) for d in find_runs(args.root)]
    results.sort(key=lambda t: (t[0]["seed"], t[0]["lr"] or 0))
    rows = [r for r, _, _ in results]
    with open(os.path.join(args.root, "pilot_summary.json"), "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    text = table(rows)
    with open(os.path.join(args.root, "pilot_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    if results and plot(results, os.path.join(args.root, "pilot_summary.png")):
        print("그림:", os.path.join(args.root, "pilot_summary.png"))
    return rows


if __name__ == "__main__":
    main()
