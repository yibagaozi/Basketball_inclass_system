#!/usr/bin/env python3
"""一键评测多堂课：单堂课人物追踪 + 不用人脸的跨课次识别，并生成数据分析报告（不需要人工标注）。

  python scripts/eval_suite.py run --name eval1 --gallery <第一次课注册库id> \
      --sessions 3db9c5f9 52c66983 6cb8f2bb 1d8bd393 47dca70e 909104f8 c95a3958

  python scripts/eval_suite.py report --name eval1     # 只重新生成报告（例如填了人工判断表之后）

每堂课依次做（已完成的步骤自动跳过，中断后重跑会接着做）：
  1. 找录像：sessions/<课程id>/ 下的 <时间>_cam_01..03.mkv（有 _fixed 版本时优先用）
  2. 选时段：扫描整段录像的人数，自动选人最多的 --duration 秒（也可用 --start 指定）
  3. 身份诊断：diag_identity.py（用 --gallery 注册库，与直播相同的检测/跟踪/匹配）
  4. 外观分组：label_tracks.py prepare（逐条轨迹提身体特征，按外观自动分组，生成截图墙）
  5. （--review）课后复核页面：review.py build（离线复现动作识别 + 提示语 + 片段 + 人物卡片）

--jobs N：同时跑 N 堂课的身份诊断（共用一块显卡，每个约 2–3 GB 显存）；外观分组和复核页面只用
CPU，在另外的线程里接着做，与下一堂课的诊断重叠。日志每行前面是课程前 8 位，
每堂课的完整日志另存在 eval_suite/<name>/sessions/<课程>/run.log。
然后汇总分析，输出 data/outputs/eval_suite/<name>/：
  report.html / report.md   数据分析报告（图表、各项指标、自动结论、核对清单）
  summary.json              全部指标（发给开发分析用）
  timeline/*.jpg            跨课次对照图：最新一堂课的每个人，在其他各堂课里最像的人 + 注册库里最像的学生
  cross_class_judge.csv     人工判断表（可选）：在“判断”列填 对/错，再运行 report 即可统计准确率

评测不依赖人工标注，用的是不需要标注就能确定的关系：
  · 同一机位同一时刻出现的两条轨迹一定是不同的人（确定的异人对）；
  · 一条轨迹断开后 2 秒内在附近出现的新轨迹，大概率是同一个人（近似同人对）；
  · 跨课次匹配的循环一致性：A→B、B→C 与 A→C 的结果是否吻合。
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime
from itertools import permutations
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA  # noqa: E402

CAMS = ("cam_01", "cam_02", "cam_03")
FILE_RE = re.compile(r"^(\d{14})_(cam_0[1-4])(_fixed)?\.mkv$", re.I)
THRS = [0.60, 0.65, 0.70, 0.72, 0.75, 0.80, 0.85]
TILE_W, TILE_H = 96, 192


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _parse_time(text: str | None) -> float:
    if not text:
        return 0.0
    v = 0.0
    for part in str(text).split(":"):
        v = v * 60 + float(part)
    return v


def _mmss(sec: float) -> str:
    s = int(round(sec))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60:02d}:{s % 60:02d}"


def _suite_dir(name: str) -> Path:
    return DATA / "outputs" / "eval_suite" / name


def _diag_dir(run: str) -> Path:
    return DATA / "outputs" / "diag" / run


def _label_dir(run: str) -> Path:
    return DATA / "outputs" / "label" / run


def _pct(v: Any, fmt: str = "{:.0%}") -> str:
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)


def _q(a: list[float] | np.ndarray, q: float) -> float | None:
    a = [x for x in a if x is not None]
    return float(np.percentile(a, q)) if len(a) else None


# ---------------------------------------------------------------- 1. find videos


def discover(root: Path, token: str) -> dict[str, Any]:
    """Session folder by full id or prefix; the recording with the most data if there are several."""
    cands = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(token))
    if len(cands) != 1:
        raise SystemExit(f"{root} 下以 {token} 开头的文件夹有 {len(cands)} 个，请给出更长的课程 id")
    folder = cands[0]
    rec: dict[str, dict[str, Path]] = defaultdict(dict)
    for f in folder.iterdir():
        m = FILE_RE.match(f.name)
        if not m:
            continue
        ts, cam, fixed = m.group(1), m.group(2).lower(), m.group(3)
        if cam not in rec[ts] or fixed:
            rec[ts][cam] = f
    if not rec:
        raise SystemExit(f"{folder} 里没有 <时间>_cam_0X.mkv 录像")
    ts = max(rec, key=lambda t: sum(p.stat().st_size for p in rec[t].values()))
    files = {c: str(rec[ts][c]) for c in CAMS if c in rec[ts]}
    if not files:
        raise SystemExit(f"{folder} 里没有 cam_01..03 的录像")
    return {"id": folder.name, "short": folder.name[:8], "folder": str(folder), "ts": ts,
            "date": datetime.strptime(ts, "%Y%m%d%H%M%S").strftime("%Y-%m-%d"),
            "files": files, "other_recordings": sorted(t for t in rec if t != ts)}


# ---------------------------------------------------------------- 2. pick the busiest window


def make_detector() -> Callable[[np.ndarray], list[list[float]]]:
    from src.identity.sequential_enroll import _detect_persons_pose, _load_yolo

    backend, kind = _load_yolo()
    return lambda frame: [d["bbox"] for d in _detect_persons_pose(backend, kind, frame, 0.4)]


def scan_activity(video: str, detector: Callable, every_s: float = 5.0, min_h: float = 100.0
                  ) -> list[tuple[float, int]]:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"打不开 {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
    step = max(1, int(round(fps * every_s)))
    out: list[tuple[float, int]] = []
    idx = 0
    try:
        while True:
            if idx % step == 0:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                n = sum(1 for b in detector(frame) if b[3] - b[1] >= min_h)
                out.append((round(idx / fps, 2), n))
                if len(out) % 60 == 0:
                    print(f"    扫描到 {_mmss(idx / fps)}，当前 {n} 人", flush=True)
            elif not cap.grab():
                break
            idx += 1
    finally:
        cap.release()
    return out


def pick_window(curve: list[tuple[float, int]], duration: float) -> tuple[float, float]:
    """Start of the duration-long window with the most people on average (mean count)."""
    if not curve:
        return 0.0, 0.0
    ts = np.array([t for t, _ in curve], float)
    cs = np.array([c for _, c in curve], float)
    best, best_s = -1.0, 0.0
    last = ts[-1]
    for t0 in ts:
        if t0 + duration > last + 1e-6 and best >= 0:
            break
        m = cs[(ts >= t0) & (ts < t0 + duration)]
        if len(m) and m.mean() > best:
            best, best_s = float(m.mean()), float(t0)
    return best_s, best


# ---------------------------------------------------------------- 3/4. run the existing tools


_CTX = threading.local()  # per worker thread: log prefix and log file of the session it works on
_PROCS: set = set()
_PRINT = threading.Lock()


def _say(text: str) -> None:
    tag = getattr(_CTX, "tag", None)
    log = getattr(_CTX, "log", None)
    with _PRINT:
        print(f"[{tag}] {text}" if tag else text, flush=True)
        if log is not None:
            with open(log, "a", encoding="utf-8") as f:
                f.write(text + "\n")


def _run(cmd: list[str]) -> None:
    """Run a tool; its output goes to the console (prefixed with the class when in a worker) and run.log."""
    env = dict(os.environ, PYTHONPATH=str(ROOT), PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    _say("  $ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    proc = subprocess.Popen(cmd, env=env, cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    _PROCS.add(proc)
    try:
        for line in proc.stdout:
            _say(line.rstrip("\r\n"))
        rc = proc.wait()
    finally:
        _PROCS.discard(proc)
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)


def _in_review(s: dict, args: argparse.Namespace) -> bool:
    rv = getattr(args, "review", None)
    return rv is not None and (not rv or any(s["id"].startswith(t) for t in rv))


def _diag_done(run: str, review: bool) -> bool:
    d = _diag_dir(run)
    if not (d / "report.md").is_file():
        return False
    return not review or ((d / "poses.jsonl.gz").is_file() and (d / "pieces.npz").is_file())


def run_session(s: dict, args: argparse.Namespace, suite: Path) -> dict:
    """All steps of one class in this thread (window, diagnosis, grouping, review)."""
    prepare_window(s, args, suite)
    redo = run_diag(s, args)
    run_cpu_steps(s, args, redo)
    return s


def prepare_window(s: dict, args: argparse.Namespace, suite: Path) -> dict:
    run = f"{args.name}_{s['short']}"
    s["run"] = run
    sdir = suite / "sessions" / s["short"]
    sdir.mkdir(parents=True, exist_ok=True)
    # window
    start_map = dict(x.split("=", 1) for x in (args.start or []))
    start_txt = next((v for k, v in start_map.items() if s["id"].startswith(k)), None)
    end_map = dict(x.split("=", 1) for x in (getattr(args, "end", None) or []))
    end_txt = next((v for k, v in end_map.items() if s["id"].startswith(k)), None)
    full = bool(getattr(args, "full", False))
    act_path = sdir / "activity.json"
    if full:  # whole class read from the first frame: no seeking, no window to pick
        s["start"] = _parse_time(start_txt) if start_txt is not None else 0.0
        s["window_mean_persons"], s["window_source"] = None, "full"
    elif start_txt is not None:
        s["start"], s["window_mean_persons"], s["window_source"] = _parse_time(start_txt), None, "manual"
    elif act_path.is_file():
        s.update(json.loads(act_path.read_text(encoding="utf-8"))["window"])
    else:
        cam = args.scan_cam if args.scan_cam in s["files"] else next(iter(s["files"]))
        print(f"[suite] {s['short']} 扫描 {cam} 人数以选时段…", flush=True)
        curve = scan_activity(s["files"][cam], make_detector())
        start, mean = pick_window(curve, args.duration)
        win = {"start": start, "window_mean_persons": mean, "window_source": f"auto({cam})"}
        act_path.write_text(json.dumps({"cam": cam, "curve": curve, "window": win}), encoding="utf-8")
        s.update(win)
    if full:
        dur = max(0.0, _parse_time(end_txt) - s["start"]) if end_txt is not None else 0.0  # 0 = to the end
    else:
        dur = args.duration
    s["duration"] = dur
    return s


def _cams(s: dict) -> list[str]:
    return [a for c in CAMS if c in s["files"] for a in (f"--{c}", s["files"][c])]


def run_diag(s: dict, args: argparse.Namespace) -> bool:
    """GPU step. Returns True when the diagnosis was (re)run now (later steps then redo too)."""
    run, dur = s["run"], s["duration"]
    review = _in_review(s, args)
    ran = False
    if not _diag_done(run, review):
        span = f"{dur:.0f} 秒" if dur > 0 else "到录像结尾"
        extra = " + 保存姿态与人物小段（复核用）" if review else ""
        _say(f"[suite] {s['short']} 身份诊断 {_mmss(s['start'])} 起 {span}{extra}")
        rtmw = getattr(args, "rtmw_cameras", None)
        _run([sys.executable, str(ROOT / "scripts" / "diag_identity.py"), "--gallery-session", args.gallery,
              "--name", run, *_cams(s), "--start", str(s["start"]), "--duration", str(dur)]
             + ([] if args.video else ["--no-video"])
             + (["--save-poses", "--save-pieces"] if review else [])
             + (["--rtmw-cameras", *rtmw] if review and rtmw else []))
        ran = True
    meta = _diag_dir(run) / "run.json"
    if meta.is_file():  # the span actually covered (a recording can be shorter than asked, or read to its end)
        s["duration"] = float(json.loads(meta.read_text(encoding="utf-8"))["duration"]) or s["duration"]
    return ran


def run_cpu_steps(s: dict, args: argparse.Namespace, redo: bool = False) -> None:
    """Appearance grouping (decodes the videos again) and, with --review, the review pages."""
    run = s["run"]
    feats, tracks = _label_dir(run) / "features.npz", _diag_dir(run) / "tracks.jsonl"
    if not feats.is_file() or (tracks.is_file() and feats.stat().st_mtime < tracks.stat().st_mtime):
        _say(f"[suite] {s['short']} 外观分组")
        _run([sys.executable, str(ROOT / "scripts" / "label_tracks.py"), "prepare", "--run", run,
              "--gallery", args.gallery, *_cams(s), "--start", str(s["start"]), "--force"])
    if _in_review(s, args):
        # always: review.py build is incremental (the replay is redone only when its inputs,
        # the action types or the detection code changed; clips are reused)
        _say(f"[suite] {s['short']} 复核页面")
        cmd = [sys.executable, str(ROOT / "scripts" / "review.py"), "build", "--diag", run,
               "--calib-dir", str(getattr(args, "calib_dir", None) or "auto"),
               "--per-type", str(getattr(args, "per_type", 40))]
        for opt in ("checkpoints", "ffmpeg", "sync_json"):
            if getattr(args, opt, None):
                cmd += [f"--{opt.replace('_', '-')}", str(getattr(args, opt))]
        types = action_types_for(s, args)
        if types:
            cmd += ["--action-types", types]
        if redo:
            cmd.append("--force")
        _run(cmd)


def action_types_for(s: dict, args: argparse.Namespace) -> str | None:
    """--action-types: "shot" for every class, "909104f8=free_throw" for one (wins)."""
    out = None
    for item in getattr(args, "action_types", None) or []:
        key, sep, val = item.partition("=")
        if not sep:
            out = out or item
    for item in getattr(args, "action_types", None) or []:
        key, sep, val = item.partition("=")
        if sep and s["id"].startswith(key.strip()):
            out = val.strip()
    return out


# ---------------------------------------------------------------- per-session analysis


def load_features(label: Path) -> dict[str, np.ndarray]:
    z = np.load(label / "features.npz")
    return {str(k): np.asarray(v, np.float32) for k, v in zip(z["keys"], z["feats"])}


def load_samples(label: Path) -> dict[str, list[tuple[float, float, np.ndarray]]]:
    """Per-sample embeddings saved by label_tracks prepare: key → [(t, box height, unit feature)] by time."""
    z = np.load(label / "features.npz")
    out: dict[str, list] = defaultdict(list)
    if "s_keys" not in z.files:
        return out
    for k, t, h, f in zip(z["s_keys"], z["s_t"], z["s_h"], z["s_feats"]):
        f = np.asarray(f, np.float32)
        out[str(k)].append((float(t), float(h), f / (np.linalg.norm(f) + 1e-8)))
    for v in out.values():
        v.sort(key=lambda x: x[0])
    return out


Pair = tuple[str, float, str, float, float]  # (track a, t a, track b, t b, similarity)


def _overlap(a: list[float], b: list[float]) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def frame_pairs(samples: dict[str, list], neg_pairs: list[tuple[str, str]],
                boxes: dict[str, dict[float, list[float]]] | None = None, min_span: float = 4.0
                ) -> tuple[list[Pair], list[Pair], list[Pair]]:
    """Single-frame ReID pairs.

    edge: first vs last sample of a long track. A track usually starts/ends at an occlusion, so these are
          its worst crops (kept only to show that effect).
    mid:  second vs second-to-last sample (interior frames, ≥ min_span/2 apart): same person, cleaner crops.
    neg:  two tracks on screen together on one camera, closest samples ≤1 s apart; both tracks must be on
          screen at both sample times with boxes that do not overlap at all (overlapping boxes put the same
          front person in both crops; a track that ends just as another starts on the same person is a
          hand-over, not two people).
    """
    edge, mid, neg = [], [], []
    for k, v in samples.items():
        if len(v) >= 2 and v[-1][0] - v[0][0] >= min_span:
            edge.append((k, v[0][0], k, v[-1][0], float(v[0][2] @ v[-1][2])))
        if len(v) >= 4 and v[-2][0] - v[1][0] >= min_span / 2:
            mid.append((k, v[1][0], k, v[-2][0], float(v[1][2] @ v[-2][2])))
    for a, b in neg_pairs:
        A, B = samples.get(a), samples.get(b)
        if not (A and B):
            continue
        for dt, i, j in sorted((abs(x[0] - y[0]), i, j) for i, x in enumerate(A) for j, y in enumerate(B)):
            if dt > 1.0:
                break
            if boxes is not None:
                ba, bb = boxes.get(a, {}), boxes.get(b, {})
                both = [(ba.get(round(t, 2)), bb.get(round(t, 2))) for t in {A[i][0], B[j][0]}]
                if any(x is None or y is None or _overlap(x, y) for x, y in both):
                    continue
            neg.append((a, A[i][0], b, B[j][0], float(A[i][2] @ B[j][2])))
            break
    return edge, mid, neg


def _sim(pairs: list[Pair]) -> np.ndarray:
    return np.array([p[4] for p in pairs], float)


def pair_sheet(label: Path, pairs: list[Pair], path: Path, per_row: int = 4) -> bool:
    """Crops of the given pairs side by side (from label_tracks' crops/), for a quick look."""
    def crop(key: str, t: float):
        hits = sorted((label / "crops").glob(f"{key.replace('#', '_')}_*_{t:.2f}.jpg"))
        return cv2.imread(str(hits[0])) if hits else None

    cells = []
    for a, ta, b, tb, sim in pairs:
        cells.append(np.hstack([_tile(crop(a, ta), f"{a.replace('cam_', 'c')} {_mmss(ta)}", f"{sim:.2f}"),
                                _tile(crop(b, tb), f"{b.replace('cam_', 'c')} {_mmss(tb)}", ""),
                                np.full((TILE_H + 32, 10, 3), 255, np.uint8)]))
    if not cells:
        return False
    while len(cells) % per_row:
        cells.append(np.full_like(cells[0], 255))
    rows = [np.hstack(cells[i:i + per_row]) for i in range(0, len(cells), per_row)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows))
    return True


def load_groups(label: Path) -> dict[str, str]:
    with (label / "tracks.csv").open(encoding="utf-8-sig") as f:
        return {r["track"]: r["group"] for r in csv.DictReader(f) if r.get("group")}


def fragment_pairs(tl: dict[str, dict], max_gap: float = 2.0, max_dist: float = 1.0) -> list[tuple[str, str]]:
    """A track ends and, within max_gap s, a new track starts nearby on the same camera (likely the same person)."""
    by_cam: dict[str, list[str]] = defaultdict(list)
    for k, d in tl.items():
        by_cam[d["cam"]].append(k)
    pairs = []
    for keys in by_cam.values():
        for a in keys:
            A = tl[a]
            ax = A["obs"][-1][1]
            ah = max(1.0, ax[3] - ax[1])
            acx, acy = (ax[0] + ax[2]) / 2, (ax[1] + ax[3]) / 2
            best, bk = None, None
            for b in keys:
                B = tl[b]
                gap = B["t0"] - A["t1"]
                if b == a or not 0.0 < gap <= max_gap:
                    continue
                bx = B["obs"][0][1]
                d = np.hypot((bx[0] + bx[2]) / 2 - acx, (bx[1] + bx[3]) / 2 - acy)
                if d <= max_dist * ah and (best is None or gap < best):
                    best, bk = gap, b
            if bk:
                pairs.append((a, bk))
    return pairs


def cooccur_pairs(tl: dict[str, dict], min_overlap: float = 0.5) -> list[tuple[str, str]]:
    """Two tracks on screen at the same time on the same camera: certainly different people."""
    keys = sorted(tl)
    out = []
    for i, a in enumerate(keys):
        A = tl[a]
        for b in keys[i + 1:]:
            B = tl[b]
            if A["cam"] == B["cam"] and min(A["t1"], B["t1"]) - max(A["t0"], B["t0"]) >= min_overlap:
                out.append((a, b))
    return out


def sanity(records: list[dict], s: dict, args: argparse.Namespace) -> dict[str, Any]:
    """Does the diagnosis look at the window the activity scan picked? (A broken recording index makes the
    container seek land elsewhere: the people the scan counted are then simply not there.)"""
    ts = np.array(sorted({float(r["t"]) for r in records}))
    d = np.diff(ts)
    d = d[d > 0]
    # frame step = the smallest gap (frames without anyone have no records; t is rounded to 0.01 s)
    fps = 1.0 / float(d[d <= d.min() * 1.6 + 0.011].mean()) if len(d) else 15.0
    n_frames = max(1.0, s["duration"] * fps)
    cam = getattr(args, "scan_cam", "cam_03")
    density = sum(1 for r in records if r["cam"] == cam) / n_frames
    scan = s.get("window_mean_persons")
    ratio = density / scan if scan else None
    issues = []
    if ratio is not None and ratio < 0.15:  # misaligned runs measured 0.05–0.07; aligned ones 0.23–0.64
        issues.append(f"{cam} 每帧平均只有 {density:.1f} 人，而扫描该时段平均 {scan:.1f} 人：诊断读到的很可能不是这个时段"
                      "（录像索引损坏时会定位错位）。请用 --redo 重跑这堂课")
    if not records:
        issues.append("诊断没有任何检测结果")
    return {"fps": fps, "density": density, "scan_mean": scan, "ratio": ratio, "issues": issues}


def id_switches(records: list[dict]) -> tuple[int, int]:
    """(switches, tracks with ≥1 switch): student id changes along a track, unassigned frames ignored."""
    seq: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    for r in records:
        if r.get("student_id"):
            seq[(r["cam"], r["track_id"])].append((float(r["t"]), r["student_id"]))
    sw, tracks = 0, 0
    for obs in seq.values():
        obs.sort()
        n = sum(1 for (_, a), (_, b) in zip(obs, obs[1:]) if a != b)
        sw += n
        tracks += n > 0
    return sw, tracks


def segments(records: list[dict], start: float, duration: float, fps: float, seg: float = 300.0
             ) -> list[dict[str, Any]]:
    """The class in seg-second slices: how busy it is and how identity behaves, to see how much a 5-minute
    window depends on which part of the class it was taken from."""
    if duration <= 0 or seg <= 0:
        return []
    n = max(1, int(np.ceil(duration / seg - 1e-6)))
    cams = {r["cam"] for r in records} or {"cam_03"}
    first: dict[tuple, float] = {}
    seq: dict[tuple, list[tuple[float, str]]] = defaultdict(list)
    by: list[list[dict]] = [[] for _ in range(n)]
    for r in records:
        t = float(r["t"])
        key = (r["cam"], r["track_id"])
        first[key] = min(first.get(key, t), t)
        if r.get("student_id"):
            seq[key].append((t, r["student_id"]))
        i = int((t - start) // seg)
        if 0 <= i < n:
            by[i].append(r)
    switch_t = []
    for obs in seq.values():
        obs.sort()
        switch_t += [tb for (_, a), (tb, b) in zip(obs, obs[1:]) if a != b]
    starts = np.array(sorted(first.values()))
    switch_t = np.array(sorted(switch_t))
    rows = []
    for i, rs in enumerate(by):
        t0 = start + i * seg
        t1 = min(start + duration, t0 + seg)
        if t1 - t0 < min(60.0, seg / 2) and rows:  # a short tail: too few frames to say anything
            continue
        minutes = (t1 - t0) / 60.0
        ident = [r for r in rs if r.get("student_id")]
        conf = Counter(r.get("confidence") for r in ident)
        cand = [r["candidates"] for r in rs if len(r.get("candidates") or []) >= 2]
        rows.append({
            "t0": t0, "t1": t1,
            "persons_per_frame": len(rs) / max(1.0, (t1 - t0) * fps * len(cams)),
            "new_tracks_per_min": int(((starts >= t0) & (starts < t1)).sum()) / minutes,
            "switches_per_min": int(((switch_t >= t0) & (switch_t < t1)).sum()) / minutes,
            "identified": len(ident) / len(rs) if rs else None,
            "high": conf["high"] / len(ident) if ident else None,
            "sticky": conf["sticky"] / len(ident) if ident else None,
            "near_tie": float(np.mean([c[0]["score"] - c[1]["score"] < 0.03 for c in cand])) if cand else None,
        })
    return rows


def agreement(records: list[dict], groups: dict[str, str], min_share: float = 0.10) -> dict[str, Any]:
    """System student ids vs appearance groups (both unverified: disagreement marks places to check)."""
    g_sid: dict[str, Counter] = defaultdict(Counter)
    for r in records:
        g = groups.get(f"{r['cam']}#{r['track_id']}")
        if g and r.get("student_id"):
            g_sid[g][r["student_id"]] += 1
    sid_g: dict[str, Counter] = defaultdict(Counter)
    for g, c in g_sid.items():
        for sid, n in c.items():
            sid_g[sid][g] += n
    tot = sum(sum(c.values()) for c in g_sid.values()) or 1
    rows = []
    for g, c in sorted(g_sid.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        sid, top = c.most_common(1)[0]
        rows.append({"group": g, "frames": n, "top_sid": sid, "top_share": top / n,
                     "sids": [s for s, v in c.most_common() if v / n >= min_share]})
    sid_rows = []
    for sid, c in sorted(sid_g.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(c.values())
        sid_rows.append({"sid": sid, "frames": n, "groups": [g for g, v in c.most_common() if v / n >= min_share]})
    return {
        "group_purity": sum(max(c.values()) for c in g_sid.values()) / tot,
        "sid_purity": sum(max(c.values()) for c in sid_g.values()) / tot,
        "groups_multi_sid": sum(1 for r in rows if len(r["sids"]) > 1),
        "sids_multi_group": sum(1 for r in sid_rows if len(r["groups"]) > 1),
        "groups": rows, "sids": sid_rows,
    }


def session_metrics(s: dict, args: argparse.Namespace, out: Path | None = None) -> dict[str, Any]:
    lt, vde, re_ = _script("label_tracks"), _script("verify_day_enroll"), _script("reid_eval")
    tracks = _diag_dir(s["run"]) / "tracks.jsonl"
    label = _label_dir(s["run"])
    records = lt.load_records(tracks)
    tl = lt.tracklets_from(records)
    feats = load_features(label)
    groups = load_groups(label)
    minutes = max(s["duration"], 1.0) / 60.0

    per_cam = {}
    for cam in CAMS:
        ks = [k for k, d in tl.items() if d["cam"] == cam]
        if not ks:
            continue
        frames = {r["t"] for r in records if r["cam"] == cam}
        n_rec = sum(1 for r in records if r["cam"] == cam)
        life = [tl[k]["t1"] - tl[k]["t0"] for k in ks]
        long_frames = sum(len(tl[k]["obs"]) for k in ks if tl[k]["t1"] - tl[k]["t0"] >= 10)
        per_cam[cam] = {"tracks": len(ks), "tracks_per_min": len(ks) / minutes,
                        "persons_per_frame": n_rec / max(1, len(frames)),
                        "life_p25": _q(life, 25), "life_p50": _q(life, 50), "life_p75": _q(life, 75),
                        "long_share": long_frames / max(1, n_rec)}
    frag = fragment_pairs(tl)
    neg = cooccur_pairs(tl)
    samples = load_samples(label)
    boxes = {k: {round(t, 2): bb for t, bb in d["obs"]} for k, d in tl.items()}
    edge, mid, negp = frame_pairs(samples, neg, boxes)
    sp, sn, se = _sim(mid), _sim(negp), _sim(edge)
    # fragment pairs at the same level as the negatives: last frame of A vs first frame of B
    # (comparing track means instead favours long tracks, whose averaged features all look alike)
    fs = np.array([float(samples[a][-1][2] @ samples[b][0][2]) for a, b in frag if samples.get(a) and samples.get(b)])
    ver = re_.verification(fs, sn) if len(fs) and len(sn) else {}
    fver = re_.verification(sp, sn) if len(sp) and len(sn) else {}
    ever = re_.verification(se, sn) if len(se) and len(sn) else {}
    sheets = {}
    if out is not None:
        for name, pairs in (("hard_neg", sorted(negp, key=lambda p: -p[4])[:12]),
                            ("hard_pos", sorted(mid, key=lambda p: p[4])[:12])):
            f = out / f"{s['short']}_{name}.jpg"
            if pair_sheet(label, pairs, f):
                sheets[name] = f.name
    sw, sw_tracks = id_switches(records)
    life_all = [d["t1"] - d["t0"] for d in tl.values()]

    # how many people does ReID see at different thresholds
    keys = sorted(k for k in tl if k in feats)
    group_counts = {}
    by_thr = lt.group_tracklets_multi(keys, feats, tl, THRS)
    for thr in THRS:
        g = by_thr[thr]
        sizes = Counter()
        for k, gi in g.items():
            sizes[gi] += len(tl[k]["obs"])
        group_counts[f"{thr:.2f}"] = sum(1 for v in sizes.values() if v >= args.min_group_frames)
    sys_m = vde.tracks_metrics(records)
    check = sanity(records, s, args)
    return {
        "check": check, "ok": not check["issues"],
        "tracks": len(tl), "tracks_per_min": len(tl) / minutes, "life_p50": _q(life_all, 50),
        "per_cam": per_cam,
        "frag_pairs": len(frag), "frag_per_min": len(frag) / minutes,
        "reid": {"frag_sim_p10": _q(fs, 10), "frag_sim_p50": _q(fs, 50), "neg_sim_p50": _q(sn, 50),
                 "neg_sim_p99": _q(sn, 99), "neg_sim_max": float(sn.max()) if len(sn) else None,
                 "auc": ver.get("auc"), "eer": ver.get("eer"),
                 "frag_above_neg_p99": float((fs > np.percentile(sn, 99)).mean()) if len(fs) and len(sn) else None,
                 "n_frag": int(len(fs)), "n_neg": int(len(sn))},
        "frame": {"n_pos": int(len(sp)), "n_neg": int(len(sn)), "auc": fver.get("auc"), "eer": fver.get("eer"),
                  "pos_p10": fver.get("pos_p10"), "pos_p50": fver.get("pos_p50"), "neg_p50": fver.get("neg_p50"),
                  "neg_p99": fver.get("neg_p99"), "tar_far1": fver.get("tar_far1"), "tar_far5": fver.get("tar_far5"),
                  "edge_n": int(len(se)), "edge_auc": ever.get("auc"), "edge_p50": ever.get("pos_p50")},
        "pair_sheets": sheets,
        "system": sys_m,
        "switches": sw, "switches_per_min": sw / minutes, "tracks_with_switch": sw_tracks,
        "group_counts": group_counts,
        "agreement": agreement(records, groups),
        "segments": segments(records, float(s["start"]), float(s["duration"]), check["fps"],
                             float(getattr(args, "segment", 300.0) or 300.0)),
    }


# ---------------------------------------------------------------- cross-class (body only)


def person_groups(s: dict, min_frames: int, max_groups: int) -> dict[str, dict]:
    label = _label_dir(s["run"])
    doc = json.loads((label / "tracklets.json").read_text(encoding="utf-8"))
    obs = doc["tracklets"]
    feats = load_features(label)
    groups = load_groups(label)
    by_g: dict[str, list[str]] = defaultdict(list)
    for k, g in groups.items():
        if k in feats:
            by_g[g].append(k)
    crops = defaultdict(list)
    for p in (label / "crops").glob("*.jpg"):
        parts = p.stem.split("_")
        if len(parts) == 5:
            crops[f"{parts[0]}_{parts[1]}#{parts[2]}"].append(p)
    out = {}
    for g, ks in by_g.items():
        w = np.array([len(obs[k]) for k in ks], float)
        if w.sum() < min_frames:
            continue
        proto = (np.stack([feats[k] for k in ks]) * w[:, None]).sum(0)
        proto /= np.linalg.norm(proto) + 1e-8
        ks.sort(key=lambda k: -len(obs[k]))
        rep, cams = [], set()
        for k in ks:  # one crop per camera first, from the longest tracks
            cam = k.split("#")[0]
            if crops.get(k) and cam not in cams:
                cs = sorted(crops[k])
                rep.append(str(cs[len(cs) // 2]))
                cams.add(cam)
            if len(rep) >= 2:
                break
        out[g] = {"proto": proto, "frames": int(w.sum()), "tracks": len(ks), "crops": rep}
    top = sorted(out, key=lambda g: -out[g]["frames"])[:max_groups]
    return {g: out[g] for g in top}


def gallery_bodies(gallery: str) -> dict[str, np.ndarray]:
    root = DATA / "enrollment" / gallery
    out = {}
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        bs = [np.load(p).astype(np.float32).reshape(-1) for p in sorted(d.glob("body_*.npy"))]
        if bs:
            m = np.mean([b / (np.linalg.norm(b) + 1e-8) for b in bs], axis=0)
            out[d.name] = m / (np.linalg.norm(m) + 1e-8)
    return out


def _mat(P: dict[str, dict], Q: dict[str, dict] | dict[str, np.ndarray]) -> tuple[list, list, np.ndarray]:
    a, b = list(P), list(Q)
    A = np.stack([P[x]["proto"] for x in a])
    B = np.stack([Q[y]["proto"] if isinstance(Q[y], dict) else Q[y] for y in b])
    return a, b, A @ B.T


def pair_stats(P: dict, Q: dict) -> dict[str, Any]:
    from scipy.optimize import linear_sum_assignment

    a, b, S = _mat(P, Q)
    best = S.argmax(1)
    col_best = S.argmax(0)
    srt = np.sort(S, axis=1)
    margin = srt[:, -1] - (srt[:, -2] if S.shape[1] > 1 else 0.0)
    mutual = np.array([col_best[best[i]] == i for i in range(len(a))])
    r, c = linear_sum_assignment(-S)
    return {"n": len(a), "m": len(b), "best_p50": float(np.median(S.max(1))), "margin_p50": float(np.median(margin)),
            "mutual": float(mutual.mean()), "hungarian_p50": float(np.median(S[r, c])),
            "best": {a[i]: (b[best[i]], float(S[i, best[i]]), float(margin[i]), bool(mutual[i])) for i in range(len(a))}}


def cycle_consistency(best: dict[tuple[str, str], dict], sizes: dict[str, int] | None = None
                      ) -> tuple[float | None, float | None, int]:
    """Share of A→B→C agreeing with A→C, and what random matching would give (1 / people in C)."""
    ok = tot = 0
    rnd = []
    sessions = sorted({x for k in best for x in k})
    for x, y, z in permutations(sessions, 3):
        bxy, byz, bxz = best.get((x, y)), best.get((y, z)), best.get((x, z))
        if not (bxy and byz and bxz):
            continue
        for g, (gy, *_r) in bxy.items():
            if gy in byz and g in bxz:
                tot += 1
                ok += byz[gy][0] == bxz[g][0]
        n_z = sizes[z] if sizes and z in sizes else len({v[0] for v in bxz.values()})
        rnd.append(1.0 / max(1, n_z))
    return (ok / tot if tot else None), (float(np.mean(rnd)) if rnd else None), tot


def cross_class(sessions: list[dict], args: argparse.Namespace, suite: Path) -> dict[str, Any]:
    vde = _script("verify_day_enroll")
    P = {s["short"]: person_groups(s, args.min_group_frames, args.class_size + 4) for s in sessions}
    P = {k: v for k, v in P.items() if v}
    dates = {s["short"]: s["date"] for s in sessions}
    pairs, best = {}, {}
    for x in P:
        for y in P:
            if x != y:
                st = pair_stats(P[x], P[y])
                best[(x, y)] = st["best"]
                pairs[f"{x}>{y}"] = {k: v for k, v in st.items() if k != "best"}
    cyc, cyc_rand, cyc_n = cycle_consistency(best, {x: len(v) for x, v in P.items()})
    # same averaging level as the cross-class prototypes: the nearest *other* person within one class
    within_nn = []
    for groups in P.values():
        if len(groups) >= 2:
            A = np.stack([g["proto"] for g in groups.values()])
            W = A @ A.T
            np.fill_diagonal(W, -np.inf)
            within_nn += W.max(1).tolist()
    G = gallery_bodies(args.gallery)
    g_date = None
    try:
        g_date = discover(Path(args.root), args.gallery[:8])["date"]
    except SystemExit:
        pass
    vs_gallery = {}
    if G:
        for x, groups in P.items():
            st = pair_stats(groups, {k: {"proto": v} for k, v in G.items()})
            assigned = Counter(v[0] for v in st["best"].values())
            gap = ((datetime.fromisoformat(dates[x]) - datetime.fromisoformat(g_date)).days if g_date else None)
            vs_gallery[x] = {k: v for k, v in st.items() if k != "best"}
            vs_gallery[x].update({"days": gap, "distinct": len(assigned),
                                  "conflicts": sum(1 for n in assigned.values() if n > 1),
                                  "best": {g: list(v) for g, v in st["best"].items()}})
    # timeline sheets for the anchor class
    anchor = next((x for x in P if args.anchor and x.startswith(args.anchor[:8])), None) or \
        max(P, key=lambda x: dates[x])
    order = sorted((x for x in P if x != anchor), key=lambda x: dates[x])
    tdir = suite / "timeline"
    tdir.mkdir(parents=True, exist_ok=True)
    for old in tdir.glob("*.jpg"):
        old.unlink()
    prev = DATA / "outputs" / "live" / args.gallery / "enroll_preview"
    judge_rows = []
    for g, info in sorted(P[anchor].items(), key=lambda kv: -kv[1]["frames"]):
        tiles = [_tile(c, f"{dates[anchor][5:]} {g}", f"{info['frames']}f") for c in info["crops"][:2]]
        tiles.append(np.full((TILE_H + 32, 8, 3), 255, np.uint8))
        for y in order:
            gy, sim, mg, mu = best[(anchor, y)][g]
            crop = P[y][gy]["crops"][0] if P[y][gy]["crops"] else None
            tiles.append(_tile(crop, f"{dates[y][5:]} {gy}", f"{sim:.2f}{' M' if mu else ''}"))
            judge_rows.append([anchor, g, y, dates[y], gy, f"{sim:.3f}", f"{mg:.3f}", "Y" if mu else "", ""])
        if G and anchor in vs_gallery:
            sid, sim, mg, mu = vs_gallery[anchor]["best"][g]
            img = vde._person_crop(prev / f"{sid}.jpg")
            tiles.append(_tile(img, f"REG {sid}", f"{sim:.2f}{' M' if mu else ''}"))
        cv2.imwrite(str(tdir / f"{anchor}_{g}.jpg"), np.hstack(tiles))
    jp = suite / "cross_class_judge.csv"
    if not jp.is_file() or not _judged(jp):
        with jp.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["基准课", "基准组", "对比课", "对比日期", "匹配组", "相似度", "领先", "互为最像", "判断"])
            w.writerows(judge_rows)
    return {"anchor": anchor, "order": order, "groups": {x: len(v) for x, v in P.items()}, "pairs": pairs,
            "within_nn_p50": _q(within_nn, 50), "within_nn_p90": _q(within_nn, 90),
            "cycle": cyc, "cycle_random": cyc_rand, "cycle_n": cyc_n, "gallery_date": g_date,
            "vs_gallery": {x: {k: v for k, v in d.items() if k != "best"} for x, d in vs_gallery.items()},
            "timeline": sorted(p.name for p in tdir.glob("*.jpg"))}


def _tile(img: Any, line1: str, line2: str = "") -> np.ndarray:
    if isinstance(img, (str, Path)):
        img = cv2.imread(str(img))
    tile = np.full((TILE_H + 32, TILE_W, 3), 40, np.uint8)
    if img is not None and getattr(img, "size", 0):
        s = min(TILE_W / img.shape[1], TILE_H / img.shape[0])
        im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        y, x = (TILE_H - im.shape[0]) // 2, (TILE_W - im.shape[1]) // 2
        tile[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.putText(tile, line1, (2, TILE_H + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (255, 255, 255), 1)
    cv2.putText(tile, line2, (2, TILE_H + 27), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (120, 230, 255), 1)
    return tile


def _judged(path: Path) -> bool:
    with path.open(encoding="utf-8-sig") as f:
        return any((r.get("判断") or "").strip() for r in csv.DictReader(f))


def judge_summary(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    by: dict[str, Counter] = defaultdict(Counter)
    mutual: Counter = Counter()
    with path.open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            v = (r.get("判断") or "").strip().lower()
            if v in ("对", "y", "yes", "1", "✓", "correct"):
                ok = True
            elif v in ("错", "n", "no", "0", "x", "×", "wrong"):
                ok = False
            else:
                continue
            by[r["对比日期"]]["ok" if ok else "bad"] += 1
            mutual[(r.get("互为最像") == "Y", ok)] += 1
    if not by:
        return None
    tot_ok = sum(c["ok"] for c in by.values())
    tot = sum(c["ok"] + c["bad"] for c in by.values())
    return {"total": tot, "accuracy": tot_ok / tot,
            "by_date": {d: c["ok"] / (c["ok"] + c["bad"]) for d, c in sorted(by.items())},
            "mutual_acc": (mutual[(True, True)] / (mutual[(True, True)] + mutual[(True, False)])
                           if mutual[(True, True)] + mutual[(True, False)] else None),
            "nonmutual_acc": (mutual[(False, True)] / (mutual[(False, True)] + mutual[(False, False)])
                              if mutual[(False, True)] + mutual[(False, False)] else None)}


# ---------------------------------------------------------------- report


def _svg_bars(title: str, labels: list[str], series: dict[str, list[float | None]], fmt: str = "{:.2f}",
              width: int = 640) -> str:
    colors = ["#4c78a8", "#f58518", "#54a24b", "#e45756"]
    vals = [v for vs in series.values() for v in vs if v is not None]
    vmax = max(vals) if vals else 1.0
    vmax = vmax if vmax > 0 else 1.0
    n, k = len(labels), len(series)
    row_h = 14 * k + 10
    h = 40 + n * row_h + 20
    left = 120
    out = [f'<svg viewBox="0 0 {width} {h}" width="100%" style="max-width:{width}px" role="img">',
           f'<text x="0" y="16" font-size="13" font-weight="600" fill="currentColor">{html.escape(title)}</text>']
    for j, name in enumerate(series):
        out.append(f'<rect x="{left + j * 140}" y="24" width="10" height="10" fill="{colors[j % 4]}"/>'
                   f'<text x="{left + j * 140 + 14}" y="33" font-size="11" fill="currentColor">{html.escape(name)}</text>')
    for i, lab in enumerate(labels):
        y0 = 44 + i * row_h
        out.append(f'<text x="0" y="{y0 + row_h / 2}" font-size="11" fill="currentColor">{html.escape(lab)}</text>')
        for j, (name, vs) in enumerate(series.items()):
            v = vs[i]
            if v is None:
                continue
            wv = (width - left - 60) * max(0.0, v) / vmax
            y = y0 + j * 14
            out.append(f'<rect x="{left}" y="{y}" width="{wv:.1f}" height="11" fill="{colors[j % 4]}"/>'
                       f'<text x="{left + wv + 4:.1f}" y="{y + 10}" font-size="10" fill="currentColor">'
                       f'{fmt.format(v)}</text>')
    out.append("</svg>")
    return "".join(out)


def _svg_activity(curve: list, start: float, dur: float, label: str, width: int = 640) -> str:
    if not curve:
        return ""
    ts = [t for t, _ in curve]
    cs = [c for _, c in curve]
    tmax, cmax = max(ts) or 1.0, max(max(cs), 1)
    h = 90
    pts = " ".join(f"{20 + (width - 30) * t / tmax:.1f},{h - 15 - (h - 35) * c / cmax:.1f}" for t, c in curve)
    x0 = 20 + (width - 30) * start / tmax
    x1 = 20 + (width - 30) * min(tmax, start + dur) / tmax
    return (f'<svg viewBox="0 0 {width} {h}" width="100%" style="max-width:{width}px">'
            f'<rect x="{x0:.1f}" y="18" width="{max(1.0, x1 - x0):.1f}" height="{h - 33}" fill="#f58518" opacity="0.25"/>'
            f'<polyline points="{pts}" fill="none" stroke="#4c78a8" stroke-width="1.2"/>'
            f'<text x="0" y="12" font-size="11" fill="currentColor">{html.escape(label)}（最多 {cmax} 人，'
            f'橙色为评测时段，横轴 0–{_mmss(tmax)}）</text></svg>')


def _cell_color(v: float | None, lo: float, hi: float) -> str:
    if v is None:
        return ""
    x = min(1.0, max(0.0, (v - lo) / (hi - lo if hi > lo else 1.0)))
    return f' style="background: rgba(76,120,168,{0.12 + 0.6 * x:.2f})"'


def findings(S: list[dict], M: dict[str, dict], X: dict[str, Any], J: dict | None,
             W: dict[str, Any] | None = None, bad: list[dict] | None = None) -> list[str]:
    """Rule-based observations over the sessions that passed the data check (S)."""
    out = []
    if W and W.get("status") == "mismatch":
        out.append(f"**身体特征模型没有加载上权重**：{W.get('path')} 里的参数与 OSNet 只对上 {W['matched']}/{W['model_keys']} 个"
                   f"（文件里 {W['module_prefixed']} 个参数名带 module. 前缀）。当前直播和本评测用的身体特征相当于随机网络，"
                   "下面所有身体相似度相关的结论都要在修复后重测。")
    if bad:
        out.append("**数据检查未通过、已从汇总中排除**：" + "；".join(
            f"{s['date']} {s['short']}（{M[s['short']]['check']['issues'][0]}）" for s in bad))
    if not S:
        return out
    v = lambda sec, k: [M[s["short"]][sec].get(k) for s in S if M[s["short"]][sec].get(k) is not None]  # noqa: E731
    life = [M[s["short"]]["life_p50"] for s in S if M[s["short"]]["life_p50"] is not None]
    tpm = [M[s["short"]]["tracks_per_min"] for s in S]
    fpm = [M[s["short"]]["frag_per_min"] for s in S]
    longs = [c["long_share"] for s in S for c in M[s["short"]]["per_cam"].values()]
    if life:
        out.append(f"**跟踪**：每分钟新建 {min(tpm):.0f}–{max(tpm):.0f} 条轨迹，轨迹寿命中位 {min(life):.1f}–{max(life):.1f} 秒，"
                   f"但 ≥10 秒的长轨迹覆盖了 {min(longs):.0%}–{max(longs):.0%} 的检测帧；“断开后 2 秒内原地重现”每分钟约 "
                   f"{np.median(fpm):.1f} 次。注意：轨迹长不等于跟踪对——长轨迹中途可能被别人接管，"
                   "请看 pairs/*_hard_pos.jpg（同一条轨迹里最不像的两帧），若多为两个人，说明跟踪串人是主要问题之一。")
    seg = [r for s in S for r in (M[s["short"]].get("segments") or [])
           if len(M[s["short"]].get("segments") or []) >= 2 and r["persons_per_frame"] > 0]
    if len(seg) >= 6:
        seg.sort(key=lambda r: r["persons_per_frame"])
        third = len(seg) // 3
        lo, hi = seg[:third], seg[-third:]
        sw = [r["switches_per_min"] for r in seg]
        st = [r["sticky"] for r in seg if r["sticky"] is not None]
        out.append(f"**随时间变化**：各时段换学号每分钟 {min(sw):.1f}–{max(sw):.1f} 次"
                   + (f"、沿用身份 {min(st):.0%}–{max(st):.0%}" if st else "")
                   + f"；人最多的三分之一时段（每帧每机位 ≥{hi[0]['persons_per_frame']:.1f} 人）换学号中位 "
                   f"{np.median([r['switches_per_min'] for r in hi]):.1f} 次/分钟，人最少的三分之一 "
                   f"{np.median([r['switches_per_min'] for r in lo]):.1f} 次/分钟。只取 5 分钟评测时，取在哪一段会明显影响结论。")
    fa1, tar, pos, neg = v("frame", "auc"), v("frame", "tar_far1"), v("frame", "pos_p50"), v("frame", "neg_p50")
    if fa1 and tar:
        ea = v("frame", "edge_auc")
        out.append(f"**单帧身体特征能否区分人**：同一条轨迹中段两帧 vs 同框（不重叠）的两人，AUC {min(fa1):.2f}–{max(fa1):.2f}"
                   f"（0.5 为随机）；相似度中位 同一人 {np.median(pos):.2f} / 不同人 {np.median(neg):.2f}；"
                   f"只允许 1% 误认时能认出的比例 {min(tar):.0%}–{max(tar):.0%}。"
                   + (f"换成轨迹首尾两帧时 AUC {min(ea):.2f}–{max(ea):.2f}，轨迹开始/结束处的截图质量明显更差。"
                      if ea and np.median(ea) < np.median(fa1) - 0.05 else "")
                   + ("单帧身体特征区分能力很弱。" if max(fa1) < 0.7 else ""))
    aucs = v("reid", "auc")
    if aucs:
        out.append(f"**断轨接续**：断轨前后（前段最后一帧 vs 后段第一帧）vs 同框两人，AUC {min(aucs):.2f}–{max(aucs):.2f}。")
    st, tie = v("system", "sticky"), v("system", "near_tie_lt_0.03")
    if st and tie:
        sw = [M[s["short"]]["switches_per_min"] for s in S]
        out.append(f"**系统身份（用第一次课注册库）**：靠“沿用之前身份”的占 {min(st):.0%}–{max(st):.0%}，"
                   f"前两名几乎打平的帧占 {min(tie):.0%}–{max(tie):.0%}；每分钟轨迹内换学号 {min(sw):.0f}–{max(sw):.0f} 次。")
    hubs = Counter(M[s["short"]]["system"].get("hub_sid") for s in S)
    hub, n_hub = hubs.most_common(1)[0]
    if hub and n_hub >= 2:
        out.append(f"**“万能学号”**：{hub} 在 {n_hub}/{len(S)} 堂课里都是最常被排第一的候选（占比 "
                   + "、".join(_pct(M[s['short']]['system'].get('hub_top1_share')) for s in S
                              if M[s['short']]['system'].get('hub_sid') == hub)
                   + "），说明注册库里个别学生的特征“像所有人”。")
    gp = [M[s["short"]]["agreement"]["group_purity"] for s in S]
    out.append(f"**系统学号与外观分组的一致性**：同一外观组里最常见学号的占比 {min(gp):.0%}–{max(gp):.0%}。"
               "两者都没有人工确认，低说明至少一方在把不同的人混在一起，请对照截图墙核对。")
    if X.get("pairs") and X.get("within_nn_p50") is not None:
        cross = float(np.median([p["best_p50"] for p in X["pairs"].values()]))
        mutual = float(np.median([p["mutual"] for p in X["pairs"].values()]))
        nn = X["within_nn_p50"]
        out.append(f"**不用人脸的跨课次识别**：别的课里“最像的人”相似度中位 {cross:.2f}；同一堂课里最像的“另一个人”中位 {nn:.2f}"
                   f"（同样用每人的平均特征）。互为最像的比例中位 {mutual:.0%}。"
                   + ("跨课次的“最像者”并不比同一堂课里的其他人更像，身体特征跨课次基本无法认人。"
                      if cross <= nn + 0.02 else "跨课次最像者明显比同课他人更像，身体特征跨课次保留一定区分能力。"))
        if X.get("cycle") is not None:
            out.append(f"**循环一致性**：A→B→C 与 A→C 结果一致的比例 {X['cycle']:.0%}（随机约 {X['cycle_random']:.0%}）。"
                       "明显高于随机说明跨课次匹配有信号，接近随机说明基本是噪声。")
    if X.get("vs_gallery"):
        vg = sorted(X["vs_gallery"].items(), key=lambda kv: kv[1].get("days") or 0)
        txt = "，".join(f"{d.get('days')} 天后 {d['best_p50']:.2f}（{d['distinct']} 个学生被用到）" for _x, d in vg)
        out.append(f"**与第一次课注册库（只用身体特征）**：每堂课的外观组去找最像的注册学生：{txt}。"
                   "被用到的学生数远少于组数，说明多人被认成同几个学生。")
    if J:
        out.append(f"**人工判断**：已判断 {J['total']} 条跨课次匹配，正确 {J['accuracy']:.0%}；互为最像的正确率 "
                   f"{_pct(J['mutual_acc'])}，非互为最像 {_pct(J['nonmutual_acc'])}。")
    return out


def build_report(suite: Path, cfg: dict, S: list[dict], M: dict, X: dict, W: dict | None = None) -> None:
    vde = _script("verify_day_enroll")
    J = judge_summary(suite / "cross_class_judge.csv")
    labs = [f"{s['date'][5:]} {s['short']}" + ("" if M[s["short"]]["ok"] else " ⚠") for s in S]
    good = [s for s in S if M[s["short"]]["ok"]]
    F = findings(good, M, X, J, W, [s for s in S if not M[s["short"]]["ok"]])
    rel = lambda p: os.path.relpath(p, suite).replace("\\", "/")  # noqa: E731

    def table(head: list[str], rows: list[list[str]]) -> str:
        return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")

    def md_table(head: list[str], rows: list[list[str]]) -> str:
        strip = lambda c: re.sub(r"<[^>]+>", "", c)  # noqa: E731
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join(strip(c) for c in r) + " |" for r in rows])

    sec: list[tuple[str, str, str]] = []  # (title, html, md)
    rows = []
    for s in S:
        m = M[s["short"]]
        rows.append([s["date"], s["short"], f"{_mmss(s['start'])}–{_mmss(s['start'] + s['duration'])}",
                     s.get("window_source", ""), "/".join(c[-2:] for c in s["files"]),
                     f"{np.mean([v['persons_per_frame'] for v in m['per_cam'].values()]):.1f}",
                     str(m["tracks"]), str(X["groups"].get(s["short"], "-")),
                     "通过" if m["ok"] else "⚠ " + "；".join(m["check"]["issues"])])
    head = ["日期", "课程", "评测时段", "时段来源", "机位", "平均每帧人数", "轨迹数", "外观组（≥阈值帧）", "数据检查"]
    acts = ""
    for s in S:
        p = suite / "sessions" / s["short"] / "activity.json"
        if p.is_file():
            d = json.loads(p.read_text(encoding="utf-8"))
            acts += _svg_activity(d["curve"], s["start"], s["duration"], f"{s['date']} {s['short']} {d['cam']}")
    sec.append(("1. 概览", table(head, rows) + acts, md_table(head, rows)))

    head = ["课程", "轨迹/分钟", "寿命 p25/p50/p75（秒）", "≥10 秒轨迹覆盖的帧", "断轨重现/分钟"]
    rows = []
    for s, lab in zip(S, labs):
        m = M[s["short"]]
        for cam, c in m["per_cam"].items():
            rows.append([f"{lab} {cam}", f"{c['tracks_per_min']:.0f}",
                         f"{_pct(c['life_p25'], '{:.1f}')} / {_pct(c['life_p50'], '{:.1f}')} / {_pct(c['life_p75'], '{:.1f}')}",
                         _pct(c["long_share"]), ""])
        rows.append([f"<b>{lab} 合计</b>", f"{m['tracks_per_min']:.0f}", f"中位 {_pct(m['life_p50'], '{:.1f}')}", "",
                     f"{m['frag_per_min']:.1f}"])
    chart = _svg_bars("每分钟新建轨迹 / 断轨重现次数", labs,
                      {"轨迹/分钟": [M[s["short"]]["tracks_per_min"] for s in S],
                       "断轨重现/分钟": [M[s["short"]]["frag_per_min"] for s in S]}, "{:.0f}")
    sec.append(("2. 单堂课：跟踪", chart + table(head, rows), md_table(head, rows)))

    seg_html, seg_md = "", ""
    head = ["时段", "每帧每机位人数", "新轨迹/分钟", "换学号/分钟", "有学号", "high", "沿用 sticky", "前两名打平"]
    for s, lab in zip(S, labs):
        sg = M[s["short"]].get("segments") or []
        if len(sg) < 2:
            continue
        rows = [[f"{_mmss(r['t0'])}–{_mmss(r['t1'])}", f"{r['persons_per_frame']:.1f}", f"{r['new_tracks_per_min']:.0f}",
                 f"{r['switches_per_min']:.1f}", _pct(r["identified"]), _pct(r["high"], "{:.1%}"), _pct(r["sticky"]),
                 _pct(r["near_tie"])] for r in sg]
        chart = _svg_bars(f"{lab}：随时间变化", [_mmss(r["t0"]) for r in sg],
                          {"每帧每机位人数": [r["persons_per_frame"] for r in sg],
                           "换学号/分钟 ÷10": [r["switches_per_min"] / 10 for r in sg]}, "{:.1f}")
        seg_html += f"<h3>{lab}</h3>" + chart + table(head, rows)
        seg_md += f"\n\n**{lab}**\n\n" + md_table(head, rows)
    if seg_html:
        sec.append(("2b. 单堂课：随时间变化", "<p>整堂课按时段切开：看人数多少、身份是否稳定随上课阶段怎么变，"
                    "以及只取 5 分钟时，取在哪一段对结果影响有多大。</p>" + seg_html, seg_md.strip()))

    keys = ["top1_body_p50", "top1_face_p90", "near_tie_lt_0.03", "high", "medium", "sticky",
            "assigned_eq_top1", "fresh_eq_body_best", "top3_color_spread_p50", "hub_top1_share", "hub_sid"]
    names = {k: lab for k, lab, _f in vde.COMPARE_ROWS}
    fmts = {k: f for k, _l, f in vde.COMPARE_ROWS}
    head = ["指标"] + labs
    rows = [[names[k]] + [("-" if M[s["short"]]["system"].get(k) is None else fmts[k].format(M[s["short"]]["system"][k]))
                          for s in S] for k in keys]
    rows.append(["轨迹内换学号/分钟"] + [f"{M[s['short']]['switches_per_min']:.1f}" for s in S])
    rows.append(["外观组内最常见学号占比"] + [_pct(M[s["short"]]["agreement"]["group_purity"]) for s in S])
    rows.append(["学号内最常见外观组占比"] + [_pct(M[s["short"]]["agreement"]["sid_purity"]) for s in S])
    rows.append(["混了多个学号的外观组数"] + [str(M[s["short"]]["agreement"]["groups_multi_sid"]) for s in S])
    rows.append(["跨多个外观组的学号数"] + [str(M[s["short"]]["agreement"]["sids_multi_group"]) for s in S])
    chart = _svg_bars("识别结果构成", labs, {
        "沿用身份 sticky": [M[s["short"]]["system"].get("sticky") for s in S],
        "前两名几乎打平": [M[s["short"]]["system"].get("near_tie_lt_0.03") for s in S],
        "外观组一致性": [M[s["short"]]["agreement"]["group_purity"] for s in S]}, "{:.0%}")
    links = "".join(f'<li>{lab}：<a href="{rel(_diag_dir(s["run"]) / "sheets")}">学号截图墙</a> · '
                    f'<a href="{rel(_label_dir(s["run"]) / "groups")}">外观分组截图墙</a> · '
                    f'<a href="{rel(_diag_dir(s["run"]) / "report.md")}">诊断报告</a></li>' for s, lab in zip(S, labs))
    sec.append(("3. 单堂课：系统身份（用第一次课注册库）", chart + table(head, rows) + f"<ul>{links}</ul>",
                md_table(head, rows)))

    head = ["指标"] + labs
    R = lambda k, f="{:.2f}": [_pct(M[s["short"]]["reid"].get(k), f) for s in S]  # noqa: E731
    Fm = lambda k, f="{:.2f}": [_pct(M[s["short"]]["frame"].get(k), f) for s in S]  # noqa: E731
    rows = [["样本对数：同轨迹中段 / 同轨迹首尾 / 断轨前后 / 同框异人（不重叠）"] + [
                f"{M[s['short']]['frame']['n_pos']} / {M[s['short']]['frame'].get('edge_n', '-')} / "
                f"{M[s['short']]['reid']['n_frag']} / {M[s['short']]['frame']['n_neg']}" for s in S],
            ["AUC：同轨迹中段 vs 同框异人"] + Fm("auc", "{:.3f}"),
            ["AUC：同轨迹首尾 vs 同框异人"] + Fm("edge_auc", "{:.3f}"),
            ["AUC：断轨前后 vs 同框异人"] + R("auc", "{:.3f}"),
            ["等错误率（同轨迹中段）"] + Fm("eer", "{:.1%}"),
            ["相似度中位：同轨迹中段 / 首尾 / 断轨前后 / 同框异人"] + [
                f"{_pct(M[s['short']]['frame'].get('pos_p50'), '{:.2f}')} / {_pct(M[s['short']]['frame'].get('edge_p50'), '{:.2f}')}"
                f" / {_pct(M[s['short']]['reid'].get('frag_sim_p50'), '{:.2f}')}"
                f" / {_pct(M[s['short']]['frame'].get('neg_p50'), '{:.2f}')}" for s in S],
            ["同框异人 p99 / 最高"] + [f"{_pct(M[s['short']]['reid'].get('neg_sim_p99'), '{:.2f}')} / "
                                   f"{_pct(M[s['short']]['reid'].get('neg_sim_max'), '{:.2f}')}" for s in S],
            ["只允许 1% / 5% 误认时能认出（同轨迹中段）"] + [f"{_pct(M[s['short']]['frame'].get('tar_far1'))} / "
                                                   f"{_pct(M[s['short']]['frame'].get('tar_far5'))}" for s in S],
            ["断轨前后高于异人 p99 的比例"] + R("frag_above_neg_p99", "{:.0%}")]
    rows += [[f"外观组数（阈值 {t}，≥{cfg['min_group_frames']} 帧）"] + [str(M[s["short"]]["group_counts"][t]) for s in S]
             for t in M[S[0]["short"]]["group_counts"]]
    chart = _svg_bars("单帧相似度中位：同一人 vs 同框的另一个人", labs, {
        "同轨迹中段": [M[s["short"]]["frame"].get("pos_p50") for s in S],
        "同轨迹首尾": [M[s["short"]]["frame"].get("edge_p50") for s in S],
        "断轨前后": [M[s["short"]]["reid"].get("frag_sim_p50") for s in S],
        "同框异人": [M[s["short"]]["frame"].get("neg_p50") for s in S]})
    sheets = "".join(f'<figure><img src="pairs/{M[s["short"]]["pair_sheets"][k]}" loading="lazy"><figcaption>{lab}：{t}'
                     "</figcaption></figure>" for s, lab in zip(S, labs)
                     for k, t in (("hard_neg", "最像的同框异人（若其实是同一个人，说明“异人”样本混进了重复框）"),
                                  ("hard_pos", "最不像的同轨迹中段两帧（若是两个人，说明轨迹中途换了人）"))
                     if M[s["short"]].get("pair_sheets", {}).get(k))
    note = ("<p>全部是单帧对单帧。同轨迹中段：一条 ≥4 秒的轨迹里第 2 个和倒数第 2 个采样帧（同一个人）。同轨迹首尾：第一帧 vs "
            "最后一帧——轨迹多在遮挡时开始/结束，这两帧质量最差，只用来对比。断轨前后：前一段最后一帧 vs 后一段第一帧。"
            "同框异人：同一机位同时出现、且框完全不重叠的两个人在最接近时刻（≤1 秒）的两帧。AUC 0.5 等于随机，1.0 为完美区分。</p>"
            f"<p>班级约 {cfg['class_size']} 人。外观组数在某个阈值附近接近班级人数，说明身体特征能把这堂课的人分开；"
            "组数远多于人数是一个人被拆散，远少于人数是多人被并成一组。</p>")
    sec.append(("4. 单堂课：重识别模型（无需标注的代理指标）",
                chart + note + table(head, rows) + (f'<h3>难例截图</h3><div class="tl">{sheets}</div>' if sheets else ""),
                md_table(head, rows)))

    if X.get("pairs"):
        shorts = [s["short"] for s in S if s["short"] in X["groups"]]
        lab_of = {s["short"]: f"{s['date'][5:]}" for s in S}
        vals = [v["best_p50"] for v in X["pairs"].values()]
        lo, hi = min(vals), max(vals)
        head = ["行→列"] + [lab_of[y] for y in shorts]
        rows_h, rows_m = [], []
        for x in shorts:
            cells_h, cells_m = [lab_of[x]], [lab_of[x]]
            for y in shorts:
                v = X["pairs"].get(f"{x}>{y}")
                if not v:
                    cells_h.append("—")
                    cells_m.append("—")
                    continue
                cells_h.append(f'<span{_cell_color(v["best_p50"], lo, hi)}>{v["best_p50"]:.2f} / {v["mutual"]:.0%}</span>')
                cells_m.append(f'{v["best_p50"]:.2f} / {v["mutual"]:.0%}')
            rows_h.append(cells_h)
            rows_m.append(cells_m)
        body = ("<p>每格：行这堂课里每个人在列那堂课里最像的人，相似度的中位 / 互为最像的比例。</p>" + table(head, rows_h))
        md = "每格：最像者相似度中位 / 互为最像比例\n\n" + md_table(head, rows_m)
        if X.get("cycle") is not None:
            t = f"循环一致性 {X['cycle']:.0%}（随机约 {X['cycle_random']:.0%}，样本 {X['cycle_n']}）"
            body += f"<p>{t}</p>"
            md += f"\n\n{t}"
        if X.get("vs_gallery"):
            vg = sorted(X["vs_gallery"].items(), key=lambda kv: kv[1].get("days") or 0)
            head2 = ["课程", "距注册（天）", "最像注册学生 相似度中位", "领先中位", "互为最像", "用到的学生数", "多组抢同一学生"]
            rows2 = [[lab_of[x], str(d.get("days")), f"{d['best_p50']:.2f}", f"{d['margin_p50']:.3f}",
                      _pct(d["mutual"]), str(d["distinct"]), str(d["conflicts"])] for x, d in vg]
            body += "<h3>与第一次课注册库（只用身体特征）</h3>" + table(head2, rows2)
            body += _svg_bars("距注册天数 → 最像注册学生的相似度中位", [f"{d.get('days')} 天 {lab_of[x]}" for x, d in vg],
                              {"相似度中位": [d["best_p50"] for _x, d in vg]})
            md += "\n\n与第一次课注册库（只用身体特征）\n\n" + md_table(head2, rows2)
        imgs = "".join(f'<figure><img src="timeline/{n}" loading="lazy"><figcaption>{n}</figcaption></figure>'
                       for n in X["timeline"])
        body += (f"<h3>跨课次对照图（基准：{lab_of[X['anchor']]} {X['anchor']}）</h3>"
                 "<p>每行：基准课里的一个人（前两格）→ 其他各堂课里最像的人（按日期）→ 注册库里最像的学生（REG）。"
                 "格下数字为相似度，M 表示互为最像。可在 cross_class_judge.csv 的“判断”列填 对/错，"
                 "然后运行 <code>eval_suite.py report</code> 统计准确率。</p>" + f'<div class="tl">{imgs}</div>')
        sec.append(("5. 跨课次识别（不用人脸，只用身体特征）", body, md))

    sec.insert(0, ("结论摘要", "<ul>" + "".join(f"<li>{_md_inline(f)}</li>" for f in F) + "</ul>",
                   "\n".join(f"- {f}" for f in F)))
    css = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#666;--line:#ddd;--head:#f4f5f7}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16181b;--fg:#e6e6e6;--mut:#9aa;--line:#333;--head:#202328}}
body{background:var(--bg);color:var(--fg);font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;
max-width:1100px;margin:0 auto;padding:16px}
table{border-collapse:collapse;margin:8px 0 16px;font-size:13px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:left;white-space:nowrap}th{background:var(--head)}
figure{margin:8px 0}.tl figure{display:inline-block;margin:4px 8px 4px 0;vertical-align:top}img{max-width:100%;height:auto;border:1px solid var(--line)}
figcaption,.mut{color:var(--mut);font-size:12px}h2{border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:32px}
"""
    title = f"人物追踪与跨课次识别评测 · {cfg['name']}"
    meta = (f"<p class='mut'>生成于 {time.strftime('%Y-%m-%d %H:%M')} · 注册库 {cfg['gallery']} · 每堂课 "
            f"{'整堂课（从第一帧读到结尾）' if cfg.get('full') else str(round(cfg['duration'])) + ' 秒'} · 班级约 {cfg['class_size']} 人 · 身体特征模型权重检查：{_weight_text(W)}</p>")
    page = (f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{css}</style></head>"
            f"<body><h1>{html.escape(title)}</h1>{meta}"
            + "".join(f"<h2>{t}</h2>{h}" for t, h, _m in sec) + "</body></html>")
    (suite / "report.html").write_text(page, encoding="utf-8")
    md = [f"# {title}", "", re.sub(r"<[^>]+>", "", meta), ""]
    for t, _h, m in sec:
        md += [f"## {t}", "", m, ""]
    (suite / "report.md").write_text("\n".join(md), encoding="utf-8")


def _weight_text(W: dict | None) -> str:
    if not W:
        return "未检查"
    if W.get("status") == "ok":
        return f"正常（{W['matched']}/{W['model_keys']} 个参数加载）"
    if W.get("status") == "mismatch":
        return f"⚠ 只加载了 {W['matched']}/{W['model_keys']} 个参数"
    return f"无法检查（{W.get('error') or W.get('status')}）"


def reid_weight_check() -> dict[str, Any]:
    """Do the OSNet weights actually load? body_reid loads them with strict=False, which silently keeps a
    randomly initialised network when the parameter names do not match (e.g. a ``module.`` prefix)."""
    try:
        import torch
        import torchreid

        from src.identity.backends import get_runtime_config

        path = get_runtime_config().get("reid_path")
        if not path or not Path(path).exists():
            return {"status": "missing", "path": path}
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("state_dict", state)
        model = torchreid.models.build_model(name="osnet_x1_0", num_classes=1, pretrained=False)
        want = {k for k in model.state_dict() if not k.startswith("classifier")}
        have = {k for k in state if not k.startswith("classifier")}
        matched = len(want & have)
        return {"status": "ok" if matched == len(want) else "mismatch", "path": str(path),
                "model_keys": len(want), "matched": matched, "file_keys": len(state),
                "module_prefixed": sum(1 for k in state if str(k).startswith("module.")), "example": list(state)[:3]}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}


def _md_inline(text: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", html.escape(text))


def _json_safe(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def analyse(suite: Path, cfg: dict, sessions: list[dict]) -> Path:
    args = argparse.Namespace(**cfg)
    print("[suite] 分析单堂课…", flush=True)
    M = {s["short"]: session_metrics(s, args, suite / "pairs") for s in sessions}
    for s in sessions:
        for msg in M[s["short"]]["check"]["issues"]:
            print(f"[suite] ⚠ {s['date']} {s['short']}: {msg}", flush=True)
    W = reid_weight_check()
    print(f"[suite] 身体特征模型权重：{_weight_text(W)}", flush=True)
    good = [s for s in sessions if M[s["short"]]["ok"]]
    print("[suite] 分析跨课次…", flush=True)
    X = cross_class(good, args, suite) if len(good) >= 2 else {"groups": {}, "pairs": {}, "timeline": []}
    build_report(suite, cfg, sessions, M, X, W)
    (suite / "summary.json").write_text(json.dumps(_json_safe({
        "config": cfg, "sessions": sessions, "per_session": M, "cross_class": X, "reid_weights": W,
        "judge": judge_summary(suite / "cross_class_judge.csv")}), ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[suite] 报告 → {suite / 'report.html'}", flush=True)
    return suite / "report.html"


def _work_order(sessions: list[dict], args: argparse.Namespace) -> list[dict]:
    """Review classes first (their pages are wanted first), then the longest recordings first."""
    def size(s: dict) -> int:
        return sum(Path(f).stat().st_size for f in s["files"].values() if Path(f).is_file())
    return sorted(sessions, key=lambda s: (not _in_review(s, args), -size(s)))


def run_pipeline(sessions: list[dict], args: argparse.Namespace, on_done: Callable[[dict], None]) -> dict[str, str]:
    """--jobs diagnoses at a time on the GPU; grouping / review pages on --cpu-jobs other threads.

    Returns {class id: error} for classes that failed (the others are finished)."""
    jobs = max(1, int(getattr(args, "jobs", 1) or 1))
    cpu_jobs = max(1, int(getattr(args, "cpu_jobs", None) or jobs))
    gpu_q: queue.Queue = queue.Queue()
    cpu_q: queue.Queue = queue.Queue()
    for s in _work_order(sessions, args):
        gpu_q.put(s)
    errors: dict[str, str] = {}

    def bind(s: dict) -> None:
        _CTX.tag = s["short"] if jobs > 1 or cpu_jobs > 1 else None
        _CTX.log = _suite_dir(args.name) / "sessions" / s["short"] / "run.log"

    def gpu_worker() -> None:
        while True:
            try:
                s = gpu_q.get_nowait()
            except queue.Empty:
                return
            bind(s)
            try:
                cpu_q.put((s, run_diag(s, args)))
            except Exception as exc:  # noqa: BLE001 — report, keep the other classes going
                errors[s["id"]] = f"{type(exc).__name__}: {exc}"
                _say(f"[suite] {s['short']} 身份诊断失败：{errors[s['id']]}")

    def cpu_worker() -> None:
        while True:
            item = cpu_q.get()
            if item is None:
                return
            s, redo = item
            bind(s)
            try:
                run_cpu_steps(s, args, redo)
                on_done(s)
            except Exception as exc:  # noqa: BLE001
                errors[s["id"]] = f"{type(exc).__name__}: {exc}"
                _say(f"[suite] {s['short']} 失败：{errors[s['id']]}")

    gpus = [threading.Thread(target=gpu_worker, daemon=True) for _ in range(jobs)]
    cpus = [threading.Thread(target=cpu_worker, daemon=True) for _ in range(cpu_jobs)]
    for t in gpus + cpus:
        t.start()
    try:
        for t in gpus:
            while t.is_alive():
                t.join(0.5)
        for _ in cpus:
            cpu_q.put(None)
        for t in cpus:
            while t.is_alive():
                t.join(0.5)
    except KeyboardInterrupt:
        print("\n[suite] 中断：结束正在运行的子进程…（已完成的课下次自动跳过）", flush=True)
        for proc in list(_PROCS):
            proc.terminate()
        raise
    return errors


def cmd_run(args: argparse.Namespace) -> None:
    for item in getattr(args, "action_types", None) or []:  # a typo fails now, not after hours of diagnosis
        from src.action.registry import parse_action_types

        try:
            parse_action_types(item.partition("=")[2] if "=" in item else item)
        except ValueError as exc:
            sys.exit(f"--action-types {item}：{exc}")
    suite = _suite_dir(args.name)
    suite.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    sessions = sorted((discover(root, t) for t in args.sessions), key=lambda s: s["date"])
    cfg = {k: v for k, v in vars(args).items() if k not in ("func", "redo")}
    for s in sessions:
        if any(s["id"].startswith(t) for t in (args.redo or [])):
            for d in (_diag_dir(f"{args.name}_{s['short']}"), _label_dir(f"{args.name}_{s['short']}")):
                if d.is_dir():
                    print(f"[suite] --redo：删除 {d}", flush=True)
                    shutil.rmtree(d)
    for i, s in enumerate(sessions, 1):  # pick windows first (one GPU scan at a time, in this process)
        print(f"\n[suite] ({i}/{len(sessions)}) {s['date']} {s['id']}  录像 {s['ts']}", flush=True)
        if s["other_recordings"]:
            print(f"[suite]   该课还有其他录像 {s['other_recordings']}，按数据量选用 {s['ts']}", flush=True)
        prepare_window(s, args, suite)
        (suite / "sessions" / s["short"]).mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    def save(_s: dict | None = None) -> None:
        with lock:
            (suite / "suite.json").write_text(json.dumps({"config": cfg, "sessions": sessions}, ensure_ascii=False,
                                                         indent=1), encoding="utf-8")

    t0 = time.time()
    errors = run_pipeline(sessions, args, save)
    save()
    if errors:
        print(f"\n[suite] {len(errors)} 堂课没完成（{time.time() - t0:.0f}s）：", flush=True)
        for sid, err in errors.items():
            print(f"  {sid}: {err}", flush=True)
        sys.exit("修好后重跑同一条命令，已完成的课自动跳过")
    print(f"\n[suite] 全部课程处理完（{time.time() - t0:.0f}s），开始分析", flush=True)
    analyse(suite, cfg, sessions)


def cmd_report(args: argparse.Namespace) -> None:
    suite = _suite_dir(args.name)
    p = suite / "suite.json"
    if not p.is_file():
        sys.exit(f"找不到 {p}，先运行 run")
    doc = json.loads(p.read_text(encoding="utf-8"))
    analyse(suite, doc["config"], doc["sessions"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="诊断 + 外观分组 + 分析 + 报告")
    r.add_argument("--name", required=True, help="本次评测的名字（输出目录名）")
    r.add_argument("--gallery", required=True, help="注册库 id（第一次课）")
    r.add_argument("--sessions", nargs="+", required=True, help="课程 id 或其前缀，空格分隔")
    r.add_argument("--root", default=str(ROOT / "sessions"), help="录像根目录（默认 仓库/sessions）")
    r.add_argument("--duration", type=float, default=300.0, help="每堂课评测多少秒（默认 300）")
    r.add_argument("--start", nargs="*", default=None, help="手动指定时段起点，如 c95a3958=20:00 6cb8f2bb=40:00")
    r.add_argument("--scan-cam", default="cam_03", help="自动选时段时扫描的机位（默认 cam_03）")
    r.add_argument("--class-size", type=int, default=16, help="班级人数（默认 16）")
    r.add_argument("--min-group-frames", type=int, default=150, help="外观组至少多少帧才算一个人（默认 150）")
    r.add_argument("--anchor", default=None, help="跨课次对照图的基准课（默认最近一堂）")
    r.add_argument("--video", action="store_true", help="诊断时输出带框标注视频（更慢、更占空间）")
    r.add_argument("--full", action="store_true",
                   help="整堂课：每堂课从第一帧读到结尾（不选时段、不跳转；适合夜间跑），--start / --end 可截掉头尾")
    r.add_argument("--end", nargs="*", default=None, help="配合 --full，指定结束时间，如 c95a3958=40:00（注册环节之前）")
    r.add_argument("--segment", type=float, default=300.0, help="随时间变化表的分段长度（秒，默认 300）")
    r.add_argument("--redo", nargs="*", default=None,
                   help="这些课的诊断和外观分组删掉重做（保留已选的时段），如 --redo 6cb8f2bb 1d8bd393")
    r.add_argument("--jobs", type=int, default=1, help="同时跑几堂课的身份诊断（共用显卡；16 GB 显存建议 3）")
    r.add_argument("--cpu-jobs", type=int, default=None, help="同时做几堂课的外观分组 / 复核页面（默认同 --jobs）")
    r.add_argument("--review", nargs="*", default=None,
                   help="这些课顺便生成课后复核页面（不写课程 = 全部）：诊断时保存姿态和人物小段，之后跑 review.py build")
    r.add_argument("--rtmw-cameras", nargs="*", default=None,
                   help="复核课的诊断用哪些机位跑 RTMW 姿态（默认按 live.yaml，与直播一致；cam_03 更快）")
    r.add_argument("--calib-dir", default="auto", help="复核时算角度用的标定目录（默认 data/calibration 下最新的 live_*）")
    r.add_argument("--sync-json", default=None, help="复核时的机位时间偏移（默认 0）")
    r.add_argument("--checkpoints", default=None, help="提示语词表 checkpoints.yaml 或边缘端 jar")
    r.add_argument("--per-type", type=int, default=40, help="复核页面每类动作最多几个（默认 40）")
    r.add_argument("--action-types", nargs="*", default=None,
                   help="复核时按每堂课练的动作复现，如 909104f8=free_throw 52c66983=shot（不带课程 = 全部课）")
    r.add_argument("--ffmpeg", default=None, help="截片段用的 ffmpeg（默认在 PATH 里找）")
    r.set_defaults(func=cmd_run)
    p = sub.add_parser("report", help="只重新分析并生成报告")
    p.add_argument("--name", required=True)
    p.set_defaults(func=cmd_report)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
