#!/usr/bin/env python3
"""评测“同一堂课里，同一个人能否被稳定认成同一个人”（不涉及学号匹配）。

前提：已用 label_tracks.py prepare 生成标注目录，并在 groups.csv / tracks.csv 的 truth 列给每个人
填了标签。标签只需在本段录像内一致，不必是学号（学号、姓名、P01 都可以）。

  model   只评测行人重识别模型（身体特征）：
            · 同人 / 异人相似度分布、AUC、等错误率、误认率 1% / 5% 时的通过率和阈值；
            · 检索：每条轨迹在其余轨迹里找最像的，第一名是否本人（rank-1、mAP），
              分“全部”“跨机位”“间隔 10 秒以上”三种难度；
            · 单帧：只看一帧时的 rank-1，按人框高度分档；
            · 最易混的人对；
            · 只靠重识别把整段轨迹自动分人（不同阈值）能分得多准。
    python scripts/reid_eval.py model --run d_first [--run d_c3 ...]

  system  评测整套系统（检测 + 跟踪 + 注册库匹配）给出的身份是否稳定：
          把系统给的学号当成任意编号，与人工标注做一对一最优对应，算 IDF1；
          同时给出“只靠跟踪器”的 IDF1 做对照。
    python scripts/reid_eval.py system --run d_first data/outputs/diag/d_first/tracks.jsonl

结果写在 data/outputs/label/<run>/reid_model.md、reid_system.md（多个 --run 时另有汇总），
同时保存 json 方便进一步分析。
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA  # noqa: E402

SKIP = {"", "?", "bad", "mixed", "none"}
GAP_S = 10.0
H_BINS = [(0, 200), (200, 300), (300, 450), (450, 10000)]


def _lt():
    spec = importlib.util.spec_from_file_location("label_tracks", ROOT / "scripts" / "label_tracks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _out(run: str) -> Path:
    return DATA / "outputs" / "label" / run


# ---------------------------------------------------------------- data


def tracklet_labels(out: Path) -> dict[str, str]:
    """Track key → person label (track override > group); unlabeled / mixed / none dropped."""
    g_lab: dict[str, str] = {}
    with (out / "groups.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            g_lab[r["group"]] = (r.get("truth") or "").strip()
    labels = {}
    with (out / "tracks.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            lab = (r.get("truth") or "").strip() or g_lab.get(r.get("group") or "", "")
            if lab.lower() not in SKIP:
                labels[r["track"]] = lab
    return labels


def load_run(out: Path) -> dict[str, Any]:
    z = np.load(out / "features.npz")
    doc = json.loads((out / "tracklets.json").read_text(encoding="utf-8"))
    labels = tracklet_labels(out)
    keys = [str(k) for k in z["keys"]]
    feats = {k: np.asarray(v, np.float32) for k, v in zip(keys, z["feats"])}
    span = {k: (obs[0][0], obs[-1][0], len(obs)) for k, obs in doc["tracklets"].items()}
    samples = []
    if "s_keys" in z.files:
        for k, t, h, e in zip(z["s_keys"], z["s_t"], z["s_h"], z["s_feats"]):
            samples.append((str(k), float(t), float(h), np.asarray(e, np.float32)))
    keep = [k for k in keys if k in labels]
    return {"keys": keep, "feats": feats, "labels": labels, "span": span, "samples": samples,
            "cam": {k: k.split("#")[0] for k in keys}}


def _norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


# ---------------------------------------------------------------- model metrics


def auc(pos: np.ndarray, neg: np.ndarray) -> float | None:
    """Probability that a same-person pair scores above a different-person pair (ties count half)."""
    from scipy.stats import rankdata

    if not len(pos) or not len(neg):
        return None
    ranks = rankdata(np.concatenate([pos, neg]))
    r_pos = ranks[:len(pos)].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def verification(pos: np.ndarray, neg: np.ndarray) -> dict[str, Any]:
    if not len(pos) or not len(neg):
        return {"n_pos": int(len(pos)), "n_neg": int(len(neg))}
    out: dict[str, Any] = {"n_pos": int(len(pos)), "n_neg": int(len(neg)), "auc": auc(pos, neg),
                           "pos_p10": float(np.percentile(pos, 10)), "pos_p50": float(np.median(pos)),
                           "neg_p50": float(np.median(neg)), "neg_p99": float(np.percentile(neg, 99)),
                           "neg_max": float(neg.max())}
    for far in (0.01, 0.05):
        thr = float(np.quantile(neg, 1.0 - far))
        out[f"thr_far{int(far * 100)}"] = thr
        out[f"tar_far{int(far * 100)}"] = float((pos > thr).mean())
    grid = np.linspace(min(pos.min(), neg.min()), max(pos.max(), neg.max()), 400)
    frr = np.array([(pos < g).mean() for g in grid])
    far_ = np.array([(neg >= g).mean() for g in grid])
    i = int(np.argmin(np.abs(frr - far_)))
    out["eer"] = float((frr[i] + far_[i]) / 2.0)
    out["eer_thr"] = float(grid[i])
    return out


def _gap(a: tuple, b: tuple) -> float:
    return max(0.0, max(a[0], b[0]) - min(a[1], b[1]))


def retrieval(R: dict[str, Any], mode: str) -> dict[str, Any]:
    keys = R["keys"]
    if len(keys) < 2:
        return {"n_query": 0}
    X = np.stack([R["feats"][k] for k in keys])
    S = X @ X.T
    lab = [R["labels"][k] for k in keys]
    r1, aps, nq = 0, [], 0
    for i, k in enumerate(keys):
        gal = []
        for j, k2 in enumerate(keys):
            if j == i:
                continue
            if mode == "cross_cam" and R["cam"][k2] == R["cam"][k]:
                continue
            if mode == "gap" and _gap(R["span"][k], R["span"][k2]) < GAP_S:
                continue
            gal.append(j)
        if not gal:
            continue
        rel = np.array([lab[j] == lab[i] for j in gal])
        if not rel.any():
            continue
        nq += 1
        order = np.argsort(-S[i, gal], kind="mergesort")
        rel_sorted = rel[order]
        r1 += bool(rel_sorted[0])
        hits = np.cumsum(rel_sorted)
        prec = hits / (np.arange(len(rel_sorted)) + 1)
        aps.append(float((prec * rel_sorted).sum() / rel_sorted.sum()))
    return {"n_query": nq, "rank1": r1 / nq if nq else None, "map": float(np.mean(aps)) if aps else None}


def single_frame(R: dict[str, Any]) -> dict[str, Any]:
    """One sampled frame as query against the other tracklets' means (own tracklet excluded)."""
    keys = R["keys"]
    if not R["samples"] or len(keys) < 2:
        return {}
    X = np.stack([R["feats"][k] for k in keys])
    lab = np.array([R["labels"][k] for k in keys])
    by_bin: dict[str, list[int]] = defaultdict(list)
    for k, _t, h, e in R["samples"]:
        if k not in R["labels"]:
            continue
        mask = np.array([k2 != k for k2 in keys])
        if not (lab[mask] == R["labels"][k]).any():
            continue
        s = X[mask] @ _norm(e)
        ok = lab[mask][int(np.argmax(s))] == R["labels"][k]
        for lo, hi in H_BINS:
            if lo <= h < hi:
                by_bin[f"{lo}-{hi if hi < 10000 else '∞'}"].append(int(ok))
        by_bin["全部"].append(int(ok))
    return {b: {"n": len(v), "rank1": float(np.mean(v))} for b, v in by_bin.items()}


def confusions(R: dict[str, Any], top: int = 8) -> list[tuple[str, str, float, int]]:
    keys = R["keys"]
    if len(keys) < 2:
        return []
    X = np.stack([R["feats"][k] for k in keys])
    S = X @ X.T
    lab = [R["labels"][k] for k in keys]
    pair_sims: dict[tuple, list[float]] = defaultdict(list)
    nn_wrong: Counter = Counter()
    for i in range(len(keys)):
        order = np.argsort(-S[i])
        for j in order:
            if j == i:
                continue
            if lab[j] != lab[i]:
                nn_wrong[tuple(sorted((lab[i], lab[j])))] += 1
            break
        for j in range(i + 1, len(keys)):
            if lab[i] != lab[j]:
                pair_sims[tuple(sorted((lab[i], lab[j])))].append(float(S[i, j]))
    rows = [(a, b, float(np.max(v)), nn_wrong.get((a, b), 0)) for (a, b), v in pair_sims.items()]
    rows.sort(key=lambda r: (-r[3], -r[2]))
    return rows[:top]


def bcubed(pred: dict[str, int], lab: dict[str, str], w: dict[str, float]) -> tuple[float, float]:
    keys = [k for k in pred if k in lab]
    by_c: dict[int, list[str]] = defaultdict(list)
    by_l: dict[str, list[str]] = defaultdict(list)
    for k in keys:
        by_c[pred[k]].append(k)
        by_l[lab[k]].append(k)
    tot = sum(w[k] for k in keys) or 1.0
    p = r = 0.0
    for k in keys:
        same_c = by_c[pred[k]]
        same_l = by_l[lab[k]]
        inter = sum(w[x] for x in same_c if lab[x] == lab[k])
        p += w[k] * inter / sum(w[x] for x in same_c)
        r += w[k] * inter / sum(w[x] for x in same_l)
    return p / tot, r / tot


def clustering(R: dict[str, Any], lt: Any) -> list[dict[str, float]]:
    keys = R["keys"]
    tl = {k: {"cam": R["cam"][k], "t0": R["span"][k][0], "t1": R["span"][k][1],
              "obs": [None] * int(R["span"][k][2])} for k in keys}
    w = {k: float(R["span"][k][2]) for k in keys}
    n_people = len({R["labels"][k] for k in keys})
    rows = []
    thrs = [float(t) for t in np.round(np.arange(0.50, 0.90, 0.05), 2)]
    by_thr = lt.group_tracklets_multi(keys, R["feats"], tl, thrs)
    for thr in thrs:
        g = by_thr[thr]
        p, r = bcubed(g, R["labels"], w)
        rows.append({"thr": float(thr), "clusters": len(set(g.values())), "people": n_people,
                     "precision": p, "recall": r, "f": 2 * p * r / (p + r) if p + r else 0.0})
    return rows


def model_metrics(out: Path) -> dict[str, Any]:
    lt = _lt()
    R = load_run(out)
    keys = R["keys"]
    pos = {"same_cam": [], "cross_cam": []}
    neg = {"same_cam": [], "cross_cam": []}
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            s = float(R["feats"][a] @ R["feats"][b])
            kind = "same_cam" if R["cam"][a] == R["cam"][b] else "cross_cam"
            (pos if R["labels"][a] == R["labels"][b] else neg)[kind].append(s)
    ver = {}
    for kind in ("same_cam", "cross_cam", "all"):
        p = np.array(pos["same_cam"] + pos["cross_cam"] if kind == "all" else pos[kind])
        n = np.array(neg["same_cam"] + neg["cross_cam"] if kind == "all" else neg[kind])
        ver[kind] = verification(p, n)
    return {
        "run": out.name,
        "tracklets": len(keys),
        "people": len({R["labels"][k] for k in keys}),
        "labeled_frames": int(sum(R["span"][k][2] for k in keys)),
        "verification": ver,
        "retrieval": {m: retrieval(R, m) for m in ("all", "cross_cam", "gap")},
        "single_frame": single_frame(R),
        "confusions": confusions(R),
        "clustering": clustering(R, lt) if len(keys) >= 2 else [],
    }


def _f(v: Any, fmt: str = "{:.2f}") -> str:
    return "-" if v is None else fmt.format(v)


def model_report(ms: list[dict[str, Any]]) -> str:
    names = [m["run"] for m in ms]
    head = "| 指标 | " + " | ".join(names) + " |\n|---|" + "---|" * len(names)
    lines = ["# 行人重识别模型评测（同一堂课内）", "",
             "相似度是轨迹平均身体特征的余弦。“同人”= 标注为同一人的两条轨迹，“异人”= 不同人。", "",
             "## 概况", "", head]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(m) for m in ms) + " |")

    row("已标注人数 / 轨迹数", lambda m: f"{m['people']} / {m['tracklets']}")
    row("已标注帧数", lambda m: str(m["labeled_frames"]))
    lines += ["", "## 区分同人 / 异人（越接近 1 越好）", "", head]
    for kind, title in (("all", "全部"), ("same_cam", "同机位"), ("cross_cam", "跨机位")):
        row(f"{title} AUC", lambda m, k=kind: _f(m["verification"][k].get("auc"), "{:.3f}"))
    row("等错误率（越低越好）", lambda m: _f(m["verification"]["all"].get("eer"), "{:.1%}"))
    row("同人相似度 p10 / 中位", lambda m: f"{_f(m['verification']['all'].get('pos_p10'))} / "
        f"{_f(m['verification']['all'].get('pos_p50'))}")
    row("异人相似度 中位 / p99 / 最高", lambda m: f"{_f(m['verification']['all'].get('neg_p50'))} / "
        f"{_f(m['verification']['all'].get('neg_p99'))} / {_f(m['verification']['all'].get('neg_max'))}")
    row("误认率 1% 时：阈值 / 同人通过率", lambda m: f"{_f(m['verification']['all'].get('thr_far1'))} / "
        f"{_f(m['verification']['all'].get('tar_far1'), '{:.0%}')}")
    row("误认率 5% 时：阈值 / 同人通过率", lambda m: f"{_f(m['verification']['all'].get('thr_far5'))} / "
        f"{_f(m['verification']['all'].get('tar_far5'), '{:.0%}')}")
    lines += ["", "## 检索：在其余轨迹里找最像的，第一名是否本人", "", head]
    for mode, title in (("all", "全部"), ("cross_cam", "跨机位"), ("gap", f"间隔 ≥{GAP_S:.0f} 秒")):
        row(f"{title} rank-1 / mAP（查询数）", lambda m, md=mode: (
            f"{_f(m['retrieval'][md].get('rank1'), '{:.0%}')} / {_f(m['retrieval'][md].get('map'), '{:.0%}')}"
            f"（{m['retrieval'][md].get('n_query', 0)}）"))
    bins = sorted({b for m in ms for b in m["single_frame"]}, key=lambda b: (b != "全部", b))
    if bins:
        lines += ["", "## 只看一帧时的 rank-1（按人框高度，像素）", "", head]
        for b in bins:
            row(b, lambda m, bb=b: (f"{m['single_frame'][bb]['rank1']:.0%}（{m['single_frame'][bb]['n']}）"
                                    if bb in m["single_frame"] else "-"))
    lines += ["", "## 只靠重识别自动分人（B-cubed，越接近 1 越好）", ""]
    for m in ms:
        if not m["clustering"]:
            continue
        best = max(m["clustering"], key=lambda r: r["f"])
        lines += [f"**{m['run']}**：真实 {best['people']} 人；最佳阈值 {best['thr']:.2f} 时分出 {best['clusters']} 组，"
                  f"纯度 {best['precision']:.0%}、完整度 {best['recall']:.0%}", "",
                  "| 阈值 | 分组数 | 纯度（组里是不是同一人） | 完整度（一个人是否都在一组） | F |", "|---|---|---|---|---|"]
        lines += [f"| {r['thr']:.2f} | {r['clusters']} | {r['precision']:.0%} | {r['recall']:.0%} | {r['f']:.2f} |"
                  for r in m["clustering"]]
        lines.append("")
    lines += ["## 最易混的人对", ""]
    for m in ms:
        if m["confusions"]:
            lines += [f"**{m['run']}**", "", "| 人 A | 人 B | 最高相似度 | 最近邻认错次数 |", "|---|---|---|---|"]
            lines += [f"| {a} | {b} | {s:.2f} | {n} |" for a, b, s, n in m["confusions"]]
            lines.append("")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- system metrics


def idf1(pairs: list[tuple[str, str | None]]) -> dict[str, Any]:
    """pairs: (truth person, predicted id or None) per matched person-frame."""
    from scipy.optimize import linear_sum_assignment

    gts = sorted({g for g, _ in pairs})
    preds = sorted({p for _, p in pairs if p})
    if not gts:
        return {}
    C = np.zeros((len(gts), max(1, len(preds))))
    gi = {g: i for i, g in enumerate(gts)}
    pi = {p: i for i, p in enumerate(preds)}
    for g, p in pairs:
        if p:
            C[gi[g], pi[p]] += 1
    rows, cols = linear_sum_assignment(-C)
    idtp = float(C[rows, cols].sum())
    n_gt = len(pairs)
    n_pred = sum(1 for _, p in pairs if p)
    per_person = {}
    for g in gts:
        cnt = Counter(p for gg, p in pairs if gg == g)
        tot = sum(cnt.values())
        ids = [p for p, n in cnt.items() if p and n / tot >= 0.05]
        dom = max((n for p, n in cnt.items() if p), default=0)
        per_person[g] = {"frames": tot, "dominant": dom / tot if tot else 0.0, "ids": len(ids),
                         "unassigned": cnt.get(None, 0) / tot if tot else 0.0}
    per_id = {}
    for p in preds:
        cnt = Counter(g for g, pp in pairs if pp == p)
        tot = sum(cnt.values())
        per_id[p] = {"frames": tot, "people": sum(1 for n in cnt.values() if n / tot >= 0.05),
                     "purity": max(cnt.values()) / tot}
    return {"idf1": 2 * idtp / (n_gt + n_pred) if n_gt + n_pred else None,
            "idp": idtp / n_pred if n_pred else None, "idr": idtp / n_gt if n_gt else None,
            "frames": n_gt, "per_person": per_person, "per_id": per_id}


def match_pairs(truth: dict, records: list[dict], lt: Any, iou_thr: float = 0.5
                ) -> tuple[list[tuple[str, str | None]], list[tuple[str, str]]]:
    """(person, student id) and (person, cam#track) for every labeled box matched to a record."""
    by_frame: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        by_frame[(r["cam"], round(float(r["t"]), 2))].append(r)
    sid_pairs, trk_pairs = [], []
    for key, gts in truth.items():
        recs = by_frame.get(key, [])
        used: set[int] = set()
        for bbox, lab in gts:
            if lab.lower() in SKIP:
                continue
            best, bi = 0.0, -1
            for i, r in enumerate(recs):
                if i not in used:
                    v = lt._iou(bbox, r["bbox"])
                    if v > best:
                        best, bi = v, i
            if bi < 0 or best < iou_thr:
                continue
            used.add(bi)
            r = recs[bi]
            sid_pairs.append((lab, r.get("student_id")))
            trk_pairs.append((lab, f"{r['cam']}#{r['track_id']}"))
    return sid_pairs, trk_pairs


def tracker_idf1(trk_pairs: list[tuple[str, str]]) -> dict[str, Any]:
    """Track ids are per camera, so score each camera on its own and weight by frames."""
    by_cam: dict[str, list] = defaultdict(list)
    for g, p in trk_pairs:
        by_cam[p.split("#")[0]].append((g, p))
    parts = {cam: idf1(pp) for cam, pp in by_cam.items()}
    tot = sum(len(pp) for pp in by_cam.values())
    if not tot:
        return {}
    return {"idf1": sum(parts[c]["idf1"] * len(by_cam[c]) for c in parts) / tot,
            "by_cam": {c: parts[c]["idf1"] for c in parts}}


def system_report(out: Path, runs: list[Path]) -> tuple[str, list[dict]]:
    lt = _lt()
    truth = lt.load_truth(out)
    res = []
    for p in runs:
        sid_pairs, trk_pairs = match_pairs(truth, lt.load_records(p), lt)
        res.append({"name": p.parent.name, "sys": idf1(sid_pairs), "trk": tracker_idf1(trk_pairs)})
    names = [r["name"] for r in res]
    head = "| 指标 | " + " | ".join(names) + " |\n|---|" + "---|" * len(names)
    lines = [f"# 系统身份稳定性（标注：{out.name}）", "",
             "把系统给的学号当作任意编号，与人工标注的人做一对一最优对应（不要求学号本身对）。",
             "IDF1 越接近 1，说明每个人在整段里越稳定地对应同一个编号、且编号不被别人共用。", "", head]

    def row(label, fn):
        lines.append(f"| {label} | " + " | ".join(fn(r) for r in res) + " |")

    row("标注的人×帧", lambda r: str(r["sys"].get("frames", 0)))
    row("**系统 IDF1**（学号）", lambda r: _f(r["sys"].get("idf1"), "{:.0%}"))
    row("  IDP / IDR", lambda r: f"{_f(r['sys'].get('idp'), '{:.0%}')} / {_f(r['sys'].get('idr'), '{:.0%}')}")
    row("只靠跟踪器 IDF1（各机位分别算，按帧加权）", lambda r: _f(r["trk"].get("idf1"), "{:.0%}"))
    row("每人平均用了几个学号（≥5%）", lambda r: _f(np.mean([v["ids"] for v in r["sys"]["per_person"].values()])
                                           if r["sys"].get("per_person") else None, "{:.1f}"))
    row("每个学号平均被几个人用（≥5%）", lambda r: _f(np.mean([v["people"] for v in r["sys"]["per_id"].values()])
                                            if r["sys"].get("per_id") else None, "{:.1f}"))
    lines += ["", "## 每个人", ""]
    for r in res:
        pp = r["sys"].get("per_person") or {}
        lines += [f"**{r['name']}**", "", "| 人 | 帧数 | 最常用学号占比 | 用过几个学号 | 未识别 |", "|---|---|---|---|---|"]
        lines += [f"| {g} | {v['frames']} | {v['dominant']:.0%} | {v['ids']} | {v['unassigned']:.0%} |"
                  for g, v in sorted(pp.items(), key=lambda kv: kv[1]["dominant"])]
        lines.append("")
    return "\n".join(lines) + "\n", res


def cmd_model(args: argparse.Namespace) -> None:
    ms = []
    for run in args.run:
        out = _out(run)
        if not (out / "features.npz").is_file():
            sys.exit(f"{out} 没有 features.npz，先运行 label_tracks.py prepare")
        m = model_metrics(out)
        ms.append(m)
        (out / "reid_model.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        (out / "reid_model.md").write_text(model_report([m]), encoding="utf-8")
    text = model_report(ms)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


def cmd_system(args: argparse.Namespace) -> None:
    out = _out(args.run)
    runs = [Path(p) for p in args.tracks]
    for p in runs:
        if not p.is_file():
            sys.exit(f"找不到 {p}")
    text, res = system_report(out, runs)
    (out / "reid_system.md").write_text(text, encoding="utf-8")
    (out / "reid_system.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("model", help="评测重识别模型（身体特征）")
    m.add_argument("--run", action="append", required=True, help="标注所在的 run 名，可重复")
    m.add_argument("--out", default=None, help="汇总表另存为")
    s = sub.add_parser("system", help="评测系统给出的身份是否稳定（IDF1）")
    s.add_argument("--run", required=True)
    s.add_argument("tracks", nargs="+")
    args = ap.parse_args()
    {"model": cmd_model, "system": cmd_system}[args.cmd](args)


if __name__ == "__main__":
    main()
