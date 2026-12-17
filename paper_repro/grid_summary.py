"""실험 #5 손해 조건 지도 요약 (탐색). 정답은 손해 판정과 요약에만 쓴다.

실행마다 (pilot_summary.summarize_run과 같은 항목에 더해)
  - 방법, 학습률 배수
  - 신뢰 샘플 0 구간 수: TTA 출력 엔트로피가 0.4·ln1000 미만인 샘플이 하나도 없는 512장 구간.
    ETA·SAR는 이런 샘플만으로 학습하므로, 이 구간에서는 갱신이 멈춘다(SAR는 EMA도 멈춘다).
칸(방법 × 배수)마다 seed 평균 Δ, 손해 사건이 있는 실행 수, 손해 구간 비율, 첫 손해 시작 중앙값.

출력: grid_summary.json, grid_summary.md, grid_heatmap.png, grid_traces_<방법>.png
예: python -m paper_repro.grid_summary --root <격자 출력 폴더>
"""
import argparse
import glob
import json
import math
import os

import numpy as np

from paper_repro import pilot_summary as ps

BASE_LR = {"tent": 0.00025, "eta": 0.00025, "sar": 0.001}
MARGIN = 0.4 * math.log(1000)
SEG = ps.SEG


def reliable_zero_segments(run_dir):
    ent = np.concatenate([np.load(f)["ent_t"] for f in sorted(glob.glob(os.path.join(run_dir, "dom*.npz")))])
    n = len(ent) // SEG
    frac = np.array([(ent[i * SEG:(i + 1) * SEG] < MARGIN).mean() for i in range(n)])
    return int((frac == 0).sum()), frac


def summarize_run(run_dir):
    row, delta, batch = ps.summarize_run(run_dir)
    with open(os.path.join(run_dir, "meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    row["method"] = meta["method"]
    row["mult"] = round(row["lr"] / BASE_LR[meta["method"]], 6)
    row["reliable_zero_segments"], frac = reliable_zero_segments(run_dir)
    row["first_onset_seg"] = row["harm_events"][0][0] if row["harm_events"] else None
    return row, delta, batch, frac


def cells(rows):
    """끝난 실행(모든 손상 완료)만 칸에 넣는다. 돌고 있는 실행은 실행별 표에만 나온다."""
    out = {}
    for r in rows:
        if r["domains_done"] == len(r["domains"]):
            out.setdefault((r["method"], r["mult"]), []).append(r)
    table = []
    for (method, mult), rs in sorted(out.items()):
        onsets = [r["first_onset_seg"] for r in rs if r["first_onset_seg"] is not None]
        table.append(dict(method=method, mult=mult, lr=rs[0]["lr"], n_runs=len(rs), seeds=[r["seed"] for r in rs],
                          mean_delta=float(np.mean([r["delta"] for r in rs])),
                          min_delta=float(min(r["delta"] for r in rs)),
                          worst_seg_delta=float(min(r["worst_seg_delta"] for r in rs)),
                          harmed_runs=sum(bool(r["harm_events"]) for r in rs),
                          harm_seg_frac=float(np.mean([r["harm_segments"] / r["n_segments"] for r in rs])),
                          median_first_onset_seg=float(np.median(onsets)) if onsets else None,
                          shapes=sorted({s for r in rs for s in r["event_shape"]}),
                          sar_resets=[r["n_resets"] for r in rs] if method == "sar" else None,
                          reliable_zero_segments=[r["reliable_zero_segments"] for r in rs]))
    return table


def markdown(rows, table):
    lines = ["## 칸 요약 (방법 × 학습률 배수)", "",
             "| 방법 | 배수 | 학습률 | 실행 | 평균 Δ | 최저 Δ | 최악 구간 Δ | 손해 실행 | 손해 구간 비율 | 첫 손해 시작(구간, 중앙값) | 모양 | SAR 초기화 | 신뢰 샘플 0 구간 |",
             "|" + "---|" * 13]
    for c in table:
        lines.append(
            f"| {c['method']} | x{c['mult']:g} | {c['lr']:g} | {c['n_runs']} | {c['mean_delta']:+.1f} | {c['min_delta']:+.1f} "
            f"| {c['worst_seg_delta']:+.1f} | {c['harmed_runs']}/{c['n_runs']} | {100 * c['harm_seg_frac']:.0f}% "
            f"| {'-' if c['median_first_onset_seg'] is None else format(c['median_first_onset_seg'], 'g')} "
            f"| {', '.join(c['shapes']) or '-'} | {'-' if c['sar_resets'] is None else c['sar_resets']} "
            f"| {c['reliable_zero_segments']} |")
    lines += ["", "## 실행별", "", ps.table(rows)]
    return "\n".join(lines)


def plots(results, table, root):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    made = []
    methods = sorted({c["method"] for c in table})
    mults = sorted({c["mult"] for c in table})
    grid = np.full((len(methods), len(mults)), np.nan)
    for c in table:
        grid[methods.index(c["method"]), mults.index(c["mult"])] = c["mean_delta"]
    lim = max(5.0, float(np.nanmax(np.abs(grid))))
    fig, ax = plt.subplots(figsize=(1.4 * len(mults) + 2, 0.8 * len(methods) + 1.5))
    im = ax.imshow(grid, cmap="RdBu", vmin=-lim, vmax=lim)
    for c in table:
        i, j = methods.index(c["method"]), mults.index(c["mult"])
        ax.text(j, i, f"{c['mean_delta']:+.1f}\n{c['harmed_runs']}/{c['n_runs']} harmed", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(len(mults)), [f"x{m:g}" for m in mults])
    ax.set_yticks(range(len(methods)), methods)
    ax.set_xlabel("learning-rate multiplier (x1 = paper)")
    ax.set_title("mean accuracy gap TTA - zero-shot (%p)", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    path = os.path.join(root, "grid_heatmap.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    made.append(path)
    for method in methods:
        rs = [t for t in results if t[0]["method"] == method]
        ms = sorted({t[0]["mult"] for t in rs})
        fig, axes = plt.subplots(len(ms), 1, figsize=(10, 1.9 * len(ms)), squeeze=False, sharex=True)
        for ax, m in zip(axes[:, 0], ms):
            for row, delta, _, _ in (t for t in rs if t[0]["mult"] == m):
                ax.plot((np.arange(len(delta)) + 0.5) * SEG, delta, lw=1, label=f"seed {row['seed']}")
            ax.axhline(0, color="#999", lw=0.6)
            ax.axhline(-5, color="#c44", lw=0.6, ls=":")
            ax.set_ylabel(f"x{m:g}")
            ax.legend(fontsize=7, loc="lower left")
        axes[0, 0].set_title(f"{method}: accuracy gap TTA - zero-shot per 512 images (%p)", fontsize=9, loc="left")
        axes[-1, 0].set_xlabel("images processed")
        fig.tight_layout()
        path = os.path.join(root, f"grid_traces_{method}.png")
        fig.savefig(path, dpi=110)
        plt.close(fig)
        made.append(path)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True)
    args = ap.parse_args(argv)
    results = [summarize_run(d) for d in ps.find_runs(args.root)]
    results.sort(key=lambda t: (t[0]["method"], t[0]["mult"], t[0]["seed"]))
    rows = [t[0] for t in results]
    table = cells(rows)
    with open(os.path.join(args.root, "grid_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(cells=table, runs=rows), f, ensure_ascii=False, indent=1)
    text = markdown(rows, table)
    with open(os.path.join(args.root, "grid_summary.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print(text)
    for path in (plots(results, table, args.root) if results else []):
        print("그림:", path)
    return table


if __name__ == "__main__":
    main()
