"""구간 단위 예측 분포 비교 신호와 정답 없는 기준값 두 방식의 비교 (탐색 분석, 2026-12-17).

신호는 512장 구간마다 TTA 예측 분포를 같은 이미지의 zero-shot 예측 분포와 비교한다. 정답은 쓰지 않는다.
  히스토그램 신호 (dom*.npz의 argmax만 필요, 기존 결과에도 있음)
    log_mode_ratio  log(TTA 최빈 예측 비율 / zero-shot 최빈 예측 비율)   +: 몰림  -: 퍼짐
    log_ncls_ratio  log(TTA 예측 클래스 수 / zero-shot 예측 클래스 수)   +: 퍼짐  -: 몰림
    hist_ent_diff   예측 히스토그램 엔트로피 차 (TTA - zero-shot)       +: 퍼짐  -: 몰림
    hist_tv         두 히스토그램의 total variation 거리                클수록 다름
  평균 확률 신호 (batch*.npz 필요, 2026-12-17 이후 실행에만 있음)
    mean_ent_diff   구간 평균 softmax의 엔트로피 차 (TTA - zero-shot)
    mean_kl         KL(TTA 구간 평균 softmax || zero-shot 구간 평균 softmax)
    log_mean_max_ratio  log(TTA 평균 softmax 최댓값 / zero-shot 평균 softmax 최댓값)
  배치는 시작 샘플 번호로 구간에 배정한다. 손상 경계(50,000장)에서 배치와 구간이 어긋나 최대 63장 오차가 있다.

기준값 두 방식 (모두 양쪽 꼬리, k구간 연속으로 넘으면 경보 = 초기화 시점)
  ref   멀쩡한 별도 실행: 같은 백본의 보정 실행 중 손해 사건이 없는 것만 모아(정답으로 확인) 분위수 q/1-q.
        정답은 기준 실행을 고르는 데만 쓰고, 대상 실행의 경보에는 쓰지 않는다.
  self  같은 실행의 초반 구간 대비 달라진 정도: 구간 [b0, b0+bl)의 중앙값과 MAD로 z를 만들고 |z|>z_thr.
        기준 구간 이후부터만 경보를 낼 수 있다. 정답을 전혀 쓰지 않는다.

손해 사건은 PREREG v3와 같다: Δ(TTA-zero-shot 정확도) ≤ -5%p 구간이 3개 이상 연속. 평가에만 쓴다.

예: python -m paper_repro.dist_signals --roots <결과폴더> [<결과폴더> ...] --out dist_eval.json
"""
import argparse
import glob
import json
import os
import re

import numpy as np

SEG = 512
N_CLASSES = 1000
HIST_SIGNALS = ("log_mode_ratio", "log_ncls_ratio", "hist_ent_diff", "hist_tv")
MEAN_SIGNALS = ("mean_ent_diff", "mean_kl", "log_mean_max_ratio")
RUN_RE = re.compile(r"(?P<method>[a-z]+)_(?P<arch>ViT-[A-Z]-\d+)_(?P<role>paper|calibration|confirmation)_s(?P<seed>\d+)$")


# ---------------------------------------------------------------- 불러오기

def load_run(run_dir):
    """dom*.npz를 손상 순서대로 잇고, batch*.npz가 손상마다 모두 있으면 함께 잇는다."""
    files = sorted(glob.glob(os.path.join(run_dir, "dom*.npz")))
    if not files:
        raise ValueError(f"{run_dir}: dom*.npz 없음")
    parts, batches = [], []
    for i, f in enumerate(files):
        m = re.fullmatch(r"dom(\d+)_(.+)\.npz", os.path.basename(f))
        if m is None or int(m.group(1)) != i:
            raise ValueError(f"{f}: domain indices must be contiguous from zero")
        with np.load(f, allow_pickle=False) as a:
            parts.append({k: a[k] for k in ("y", "pred_t", "pred_z")})
        bf = os.path.join(run_dir, f"batch{i:02d}_{m.group(2)}.npz")
        if os.path.exists(bf):
            with np.load(bf, allow_pickle=False) as a:
                batches.append({k: a[k] for k in a.files})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if batches and len(batches) == len(files):
        data["batch"] = {k: np.concatenate([b[k] for b in batches]) for k in batches[0]}
        if int(data["batch"]["bn"].sum()) != len(data["y"]):
            raise ValueError(f"{run_dir}: batch records do not cover the samples")
    return data


# ---------------------------------------------------------------- 신호

def _entropy(p):
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def segment_signals(data, seg=SEG):
    """정답 없는 구간 신호와, 평가 전용 Δ를 함께 돌려준다."""
    n = len(data["y"]) // seg
    out = {k: np.empty(n) for k in HIST_SIGNALS}
    delta = np.empty(n)
    for i in range(n):
        s = slice(i * seg, (i + 1) * seg)
        ht = np.bincount(data["pred_t"][s], minlength=N_CLASSES) / seg
        hz = np.bincount(data["pred_z"][s], minlength=N_CLASSES) / seg
        out["log_mode_ratio"][i] = np.log(ht.max() / hz.max())
        out["log_ncls_ratio"][i] = np.log((ht > 0).sum() / (hz > 0).sum())
        out["hist_ent_diff"][i] = _entropy(ht) - _entropy(hz)
        out["hist_tv"][i] = 0.5 * np.abs(ht - hz).sum()
        y = data["y"][s]
        delta[i] = 100 * ((data["pred_t"][s] == y).mean() - (data["pred_z"][s] == y).mean())
    if "batch" in data:
        out.update(_mean_signals(data["batch"], n, seg))
    return out, delta


def _mean_signals(b, n, seg):
    start = np.concatenate([[0], np.cumsum(b["bn"])[:-1]])
    idx = start // seg
    w = b["bn"][:, None].astype(np.float64)
    out = {k: np.full(n, np.nan) for k in MEAN_SIGNALS}
    for i in range(n):
        sel = idx == i
        if not sel.any():
            continue
        mt = (b["bmean_t"][sel] * w[sel]).sum(0) / w[sel].sum()
        mz = (b["bmean_z"][sel] * w[sel]).sum(0) / w[sel].sum()
        out["mean_ent_diff"][i] = _entropy(mt) - _entropy(mz)
        out["mean_kl"][i] = float((mt * (np.log(np.clip(mt, 1e-12, None)) - np.log(np.clip(mz, 1e-12, None)))).sum())
        out["log_mean_max_ratio"][i] = np.log(mt.max() / mz.max())
    return out


def zs_segment_acc(data, seg=SEG):
    """구간별 zero-shot 정확도(%). segment_signals와 같은 구간."""
    n = len(data["y"]) // seg
    hit = (data["pred_z"][:n * seg] == data["y"][:n * seg]).reshape(n, seg)
    return 100 * hit.mean(1)


def harm_events(delta, thr=-5.0, min_len=3, zs_acc=None):
    """PREREG v3 손해 사건: thr 이하 구간이 min_len개 이상 연속. [(시작, 끝)].

    zs_acc(구간별 zero-shot 정확도)를 주면 바닥 구간을 보정한다. zero-shot 정확도가 -thr 미만인 구간은
    TTA가 0%여도 Δ가 thr에 닿을 수 없으므로, Δ < 0이면 '판정 불가'로 보고 사건을 끊지 않는다.
    판정 불가 구간은 사건 길이(min_len)에 세지 않고, 사건을 시작하거나 끝내지도 않는다.
    zs_acc가 없으면 PREREG v3 정의 그대로다(실험 #3 분석과 같음).
    """
    delta = np.asarray(delta, float)
    hit = delta <= thr
    bridge = np.zeros(len(delta), bool) if zs_acc is None else (np.asarray(zs_acc) < -thr) & (delta < 0) & ~hit
    events, start, count, last = [], None, 0, None
    for i in range(len(delta) + 1):
        if i < len(delta) and hit[i]:
            if start is None:
                start, count = i, 0
            count, last = count + 1, i
        elif i < len(delta) and bridge[i] and start is not None:
            continue
        elif start is not None:
            if count >= min_len:
                events.append((start, last))
            start = None
    return events


# ---------------------------------------------------------------- 경보

def first_alarm(outside, begin, k):
    """begin 이후 처음으로 k구간 연속 경계 밖이 된 구간 번호 (그 구간이 끝난 뒤 초기화). 없으면 None."""
    run = 0
    for i in range(begin, len(outside)):
        run = run + 1 if outside[i] else 0
        if run >= k:
            return i
    return None


def ref_thresholds(reference_values, q):
    v = np.concatenate([np.asarray(x)[np.isfinite(x)] for x in reference_values])
    return float(np.quantile(v, q)), float(np.quantile(v, 1 - q))


def ref_alarm(x, lo, hi, k):
    x = np.asarray(x)
    return first_alarm((x < lo) | (x > hi), 0, k)


def self_alarm(x, b0, bl, z_thr, k, floor=1e-3):
    x = np.asarray(x)
    base = x[b0:b0 + bl]
    base = base[np.isfinite(base)]
    if len(base) < max(3, bl // 2):
        return None
    med = np.median(base)
    scale = max(1.4826 * np.median(np.abs(base - med)), floor)
    return first_alarm(np.abs(x - med) / scale > z_thr, b0 + bl, k)


# ---------------------------------------------------------------- 평가

def discover(roots):
    runs = {}
    for root in roots:
        for d in sorted(glob.glob(os.path.join(root, "*_s*"))):
            m = RUN_RE.match(os.path.basename(d))
            if m and os.path.isdir(d):
                runs[os.path.basename(d)] = dict(m.groupdict(), dir=d)
    return runs


def evaluate(roots, q_list=(0.005, 0.0), k_list=(1, 2), self_windows=((2, 4), (10, 10)), z_list=(4.0, 6.0)):
    runs = discover(roots)
    sig, events = {}, {}
    for name, r in runs.items():
        s, delta = segment_signals(load_run(r["dir"]))
        sig[name] = s
        events[name] = harm_events(delta)
    signals = [k for k in HIST_SIGNALS + MEAN_SIGNALS if all(k in sig[n] for n in sig)]

    # 기준 실행: 같은 백본의 보정 실행 중 손해 사건이 없는 것 (정답으로 확인)
    reference = {}
    for name, r in runs.items():
        if r["role"] == "calibration" and not events[name]:
            reference.setdefault(r["arch"], []).append(name)

    configs = [("ref", dict(q=q, k=k)) for q in q_list for k in k_list]
    configs += [("self", dict(b0=b0, bl=bl, z=z, k=k)) for (b0, bl) in self_windows for z in z_list for k in k_list]
    results = []
    for signal in signals:
        for method, p in configs:
            row = dict(signal=signal, method=method, params=p, runs={})
            for name, r in runs.items():
                if r["role"] == "calibration":
                    continue
                x = sig[name][signal]
                if method == "ref":
                    refs = [n for n in reference.get(r["arch"], []) if n != name]
                    if not refs:
                        continue
                    lo, hi = ref_thresholds([sig[n][signal] for n in refs], p["q"])
                    alarm = ref_alarm(x, lo, hi, p["k"])
                else:
                    alarm = self_alarm(x, p["b0"], p["bl"], p["z"], p["k"])
                onset = events[name][0][0] if events[name] else None
                row["runs"][name] = dict(alarm=alarm, onset=onset, n_seg=len(x))
            results.append(row)
    return dict(reference=reference, events={n: e for n, e in events.items()}, signals=signals, results=results)


def summarize(res):
    """대상 실행을 '손해 있음'과 '손해 없음'으로 나눠 경보 성적을 요약한다."""
    rows = []
    for row in res["results"]:
        harm = [(n, v) for n, v in row["runs"].items() if v["onset"] is not None]
        clean = [(n, v) for n, v in row["runs"].items() if v["onset"] is None]
        lead = [v["alarm"] - v["onset"] for _, v in harm if v["alarm"] is not None]
        rows.append(dict(
            signal=row["signal"], method=row["method"], params=row["params"],
            clean_runs=len(clean), clean_alarmed=sum(v["alarm"] is not None for _, v in clean),
            harm_runs=len(harm), harm_alarmed=len(lead),
            harm_alarm_minus_onset=sorted(lead),
            harm_before_confirm=sum(1 for x in lead if x <= 2),  # 사건이 확정되는 세 번째 손해 구간 이전
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    res = evaluate(args.roots)
    res["summary"] = summarize(res)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1, default=int)
    for s in res["summary"]:
        print(f"{s['signal']:<18} {s['method']:<4} {json.dumps(s['params']):<40} "
              f"무해 경보 {s['clean_alarmed']}/{s['clean_runs']}  손해 경보 {s['harm_alarmed']}/{s['harm_runs']}  "
              f"확정 전 {s['harm_before_confirm']}  경보-시작 {s['harm_alarm_minus_onset']}")


if __name__ == "__main__":
    main()
