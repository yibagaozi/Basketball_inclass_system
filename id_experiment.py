"""身份对照实验工具：比较几次本地录像推理的身份指标，抽样动作做人工核对，检查注册库。

在算法仓库根目录、basketball_classroom 环境下运行（只用 numpy 和标准库）：

  # 1) 并排比较几次运行（data/outputs/live/<session>/）
  python id_experiment.py summary exp_a exp_b [exp_c]

  # 2) 从一次运行中随机抽 20 条动作，生成核对表（Excel 可直接打开）
  python id_experiment.py checklist exp_b --offset 40:00 --duration 600 --gallery c95a3958-0ef3-4616-b8cf-b31d3a31ae24

  # 3) 核对表填好“是否正确”后算准确率
  python id_experiment.py score data/outputs/live/exp_b/checklist.csv

  # 4) 检查注册库：每人样本数，以及库里哪些人本来就“长得像”
  python id_experiment.py gallery c95a3958-0ef3-4616-b8cf-b31d3a31ae24
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

LIVE = Path("data") / "outputs" / "live"
ENROLL = Path("data") / "enrollment"


def _run_dir(name: str) -> Path:
    p = Path(name)
    return p if p.is_dir() else LIVE / name


def _jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def _actions(run: Path) -> list[dict]:
    return [e for e in _jsonl(run / "events.jsonl") if e.get("event") == "action_finalized"]


def _t0(run: Path) -> float | None:
    for r in _jsonl(run / "metrics.jsonl"):
        if r.get("kind") == "event" and r.get("event") == "capture_start" and r.get("camera") == "cam_03":
            return float(r["common_ms"])
    return None


def _act_ms(ev: dict) -> float | None:
    for k in ("release_ms", "start_ms", "end_ms"):
        if ev.get(k) is not None:
            return float(ev[k])
    return None


def _mmss(sec: float) -> str:
    sec = max(0, int(round(sec)))
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}" if sec >= 3600 else f"{sec // 60:02d}:{sec % 60:02d}"


def _parse_mmss(text: str) -> float:
    parts = [float(x) for x in text.split(":")]
    v = 0.0
    for p in parts:
        v = v * 60 + p
    return v


# ---------------------------------------------------------------- summary

def summarize(run: Path) -> dict:
    rows = _jsonl(run / "metrics.jsonl")
    batches = [r for r in rows if r.get("kind") == "metrics"]
    series: dict[tuple, list[float]] = defaultdict(list)
    minutes = 0.0
    for b in batches:
        minutes += float(b.get("interval_s") or 0) / 60.0
        for m in b.get("metrics") or []:
            dims = m.get("dims") or {}
            series[(m["name"], dims.get("camera"), dims.get("conf") or dims.get("source"))].append(float(m["value"]))
    start = next((r for r in rows if r.get("event") == "live_start"), {})

    def mean(name, cam=None, sub=None):
        v = series.get((name, cam, sub))
        return statistics.mean(v) if v else None

    def total(name, cam=None):
        v = series.get((name, cam, None))
        return sum(v) if v else 0.0

    cams = ("cam_01", "cam_02", "cam_03")
    out = {
        "run": run.name,
        "gallery": start.get("gallery_session"),
        "gallery_students": start.get("gallery_students"),
        "minutes": round(minutes, 1),
        "visible_avg": mean("cv.live.students.visible"),
        "visible_max": max(series.get(("cv.live.students.visible", None, None)) or [0]),
    }
    for c in cams:
        out[f"{c}.persons"] = mean("cv.live.persons.avg", c)
        out[f"{c}.identified"] = mean("cv.live.identified.ratio", c)
        out[f"{c}.high"] = mean("cv.live.identity.ratio", c, "high")
        out[f"{c}.sticky"] = mean("cv.live.identity.ratio", c, "sticky")
        out[f"{c}.switch/min"] = total("cv.live.identity.switches", c) / minutes if minutes else None
        out[f"{c}.fps"] = mean("cv.live.process.fps", c)
    acts = _actions(run)
    by_sid = Counter(e.get("student_id") or "(未识别)" for e in acts)
    named = [n for s, n in by_sid.items() if s != "(未识别)"]
    out["actions"] = len(acts)
    out["actions.unattributed"] = by_sid.get("(未识别)", 0)
    out["actions.students"] = len(named)
    top3 = sum(sorted(named, reverse=True)[:3])
    out["actions.top3_share"] = top3 / max(1, sum(named))
    out["actions.top"] = ", ".join(f"{s}:{n}" for s, n in by_sid.most_common(5))
    return out


def cmd_summary(args) -> None:
    rows = [summarize(_run_dir(r)) for r in args.runs]
    keys = list(rows[0].keys())
    width = max(len(k) for k in keys)
    for k in keys:
        vals = []
        for r in rows:
            v = r.get(k)
            if isinstance(v, float):
                v = f"{v:.2f}"
            vals.append(str(v if v is not None else "-"))
        print(f"{k:<{width}}  " + "  |  ".join(f"{v:>16}" for v in vals))
    print("\n怎么看：visible_* 远小于在场人数、actions.top3_share 很高（少数几个学号包揽大部分动作）"
          "，都说明多人被并成了同一个学号；identified 低说明大部分人认不出来；switch/min 高说明身份不稳定。")


# ---------------------------------------------------------------- checklist / score

def _display_name(gallery: str | None, sid: str | None) -> str:
    if not gallery or not sid:
        return ""
    meta = ENROLL / gallery / sid / "meta.json"
    try:
        return str(json.loads(meta.read_text(encoding="utf-8")).get("display_name") or "")
    except (OSError, ValueError):
        return ""


def _thumb(gallery: str | None, sid: str | None) -> str:
    if not gallery or not sid:
        return ""
    p = LIVE / gallery / "enroll_preview" / f"{sid}.jpg"
    return str(p.resolve()) if p.exists() else ""


def cmd_checklist(args) -> None:
    run = _run_dir(args.run)
    t0 = _t0(run)
    if t0 is None:
        sys.exit(f"{run}/metrics.jsonl 里没有 cam_03 的 capture_start，无法换算视频时间")
    offset = _parse_mmss(args.offset) if args.offset else 0.0
    gallery = args.gallery or next((r.get("gallery_session") for r in _jsonl(run / "metrics.jsonl")
                                    if r.get("event") == "live_start"), None)
    acts = []
    for ev in _actions(run):
        t = _act_ms(ev)
        if t is None:
            continue
        rel = (t - t0) / 1000.0
        if args.duration and rel > args.duration:
            continue  # 文件循环播放后的重复部分
        acts.append((rel, ev))
    if not acts:
        sys.exit("没有可核对的动作")
    random.Random(args.seed).shuffle(acts)
    picked = sorted(acts[: args.n], key=lambda x: x[0])
    out = Path(args.out) if args.out else run / "checklist.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["序号", "原录像时间(cam_03)", "截取片段内时间", "动作", "学号", "姓名", "注册缩略图",
                    "action_id", "是否正确(y/n/?)", "实际是谁/备注"])
        for i, (rel, ev) in enumerate(picked, 1):
            sid = ev.get("student_id")
            w.writerow([i, _mmss(offset + rel), _mmss(rel), ev.get("action_type"), sid or "(未识别)",
                        _display_name(gallery, sid), _thumb(gallery, sid), ev.get("action_id") or "", "", ""])
    print(f"已抽取 {len(picked)}/{len(acts)} 条动作 → {out}")
    print("在原录像（cam_03）里跳到“原录像时间”，看做动作的人是不是“学号/姓名/缩略图”那个人，"
          "填 y / n；看不清填 ?。填完运行：python id_experiment.py score " + str(out))


def cmd_score(args) -> None:
    for path in args.csv:
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        col = next((k for k in rows[0] if k.startswith("是否正确")), None) if rows else None
        marks = Counter((r.get(col) or "").strip().lower() for r in rows) if col else Counter()
        y, n, q = marks.get("y", 0), marks.get("n", 0), marks.get("?", 0)
        blank = len(rows) - y - n - q
        unattributed = sum(1 for r in rows if r.get("学号") == "(未识别)")
        acc = f"{y / (y + n):.0%}" if y + n else "-"
        print(f"{path}: 正确 {y}  错误 {n}  看不清 {q}  未填 {blank}  未识别 {unattributed}  → 归属准确率 {acc}")


# ---------------------------------------------------------------- gallery

def cmd_gallery(args) -> None:
    import numpy as np

    root = ENROLL / args.session
    if not root.is_dir():
        sys.exit(f"注册库不存在：{root}")
    sids = sorted(p.name for p in root.iterdir() if p.is_dir())
    body: dict[str, np.ndarray] = {}
    print(f"注册库 {root}：{len(sids)} 人")
    print(f"{'学号':<12}{'姓名':<10}{'人脸':>5}{'身体':>5}{'颜色':>5}")
    no_face = []
    for s in sids:
        d = root / s
        nf, nb, nc = (len(list(d.glob(f"{k}_*.npy"))) for k in ("face", "body", "color"))
        if nf == 0:
            no_face.append(s)
        if nb:
            m = np.stack([np.load(p).astype(np.float64).ravel() for p in sorted(d.glob("body_*.npy"))])
            m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
            body[s] = m
        print(f"{s:<12}{_display_name(args.session, s):<10}{nf:>5}{nb:>5}{nc:>5}")
    if no_face:
        print(f"\n没有人脸样本的学生（只能靠身体/衣着认）：{', '.join(no_face)}")
    names = sorted(body)
    pairs = []
    intra = []
    for i, a in enumerate(names):
        if len(body[a]) > 1:
            sim = body[a] @ body[a].T
            intra.append(float(sim[np.triu_indices(len(body[a]), 1)].mean()))
        for b in names[i + 1:]:
            pairs.append((float((body[a] @ body[b].T).max()), a, b))
    pairs.sort(reverse=True)
    if intra:
        print(f"\n同一人样本之间的身体相似度：平均 {statistics.mean(intra):.2f}（最低 {min(intra):.2f}）")
    print("不同人之间最像的 10 对（身体相似度，越接近同一人的水平越容易认混）：")
    for s, a, b in pairs[:10]:
        print(f"  {a} {_display_name(args.session, a)}  ↔  {b} {_display_name(args.session, b)}   {s:.2f}")
    if pairs and intra:
        close = sum(1 for s, _, _ in pairs if s >= statistics.mean(intra))
        print(f"\n有 {close} 对不同学生的相似度达到同一人样本的平均水平——这些人在实时识别中很难区分。")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("summary", help="并排比较几次运行的身份指标")
    p.add_argument("runs", nargs="+")
    p.set_defaults(func=cmd_summary)
    p = sub.add_parser("checklist", help="抽样动作生成人工核对表")
    p.add_argument("run")
    p.add_argument("--offset", default=None, help="截取片段在原录像中的起点，如 40:00")
    p.add_argument("--duration", type=float, default=None, help="片段秒数；超出部分（循环播放）不抽")
    p.add_argument("--gallery", default=None, help="注册库 session（默认取运行时用的）")
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=None)
    p.set_defaults(func=cmd_checklist)
    p = sub.add_parser("score", help="统计核对表的归属准确率")
    p.add_argument("csv", nargs="+")
    p.set_defaults(func=cmd_score)
    p = sub.add_parser("gallery", help="检查注册库样本与学生之间的相似度")
    p.add_argument("session")
    p.set_defaults(func=cmd_gallery)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
