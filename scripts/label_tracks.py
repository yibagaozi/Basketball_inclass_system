#!/usr/bin/env python3
"""给身份诊断的结果做真实标注，并用标注评估识别准确率。

  prepare  读一次 diag_identity 的 tracks.jsonl 和录像，把轨迹按同一天的身体外观自动分组，
           每组生成一张截图墙；你只需给每组填学号。
    python scripts/label_tracks.py prepare --run d_first \
        --cam_01 <录像> --cam_02 <录像> --cam_03 <录像> --start 20:00 [--gallery <注册库id>]

  regroup  换一个分组阈值重新分组（不重新读录像）。
    python scripts/label_tracks.py regroup --run d_first --thr 0.68

  eval     用标注评估一次或多次诊断结果（同一段录像、同样的 --start/--duration/--stride）。
    python scripts/label_tracks.py eval --run d_first data/outputs/diag/d_first/tracks.jsonl [更多 tracks.jsonl]

标注目录 data/outputs/label/<run>/：
  groups/g_XXX.jpg  每组的截图墙（每条轨迹一格，标机位#轨迹号 时间）
  groups.csv        每组一行，在 truth 列填：学号（如 stu_12）/ none（不是学生，如老师）/
                    mixed（组里混了多个人，到 tracks.csv 逐条填）/ 留空（看不清，不参与评估）
  tracks.csv        每条轨迹一行；truth 列非空时覆盖所在组的标注
  students.jpg      注册库缩略图（给了 --gallery 时），方便对照
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA  # noqa: E402
from src.utils.video_io import seek_to  # noqa: E402

CAMS = ("cam_01", "cam_02", "cam_03")
TILE_W, TILE_H = 96, 192
MAX_SAMPLES = 6
MAX_TILES = 40
SKIP = {"", "?", "bad"}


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


def _out(run: str) -> Path:
    return DATA / "outputs" / "label" / run


def _key(cam: str, tid: int) -> str:
    return f"{cam}#{tid}"


def load_records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def tracklets_from(records: list[dict]) -> dict[str, dict]:
    tl: dict[str, dict] = {}
    for r in records:
        k = _key(r["cam"], int(r["track_id"]))
        d = tl.setdefault(k, {"cam": r["cam"], "track_id": int(r["track_id"]), "obs": []})
        d["obs"].append((round(float(r["t"]), 2), [float(v) for v in r["bbox"]]))
    for d in tl.values():
        d["obs"].sort(key=lambda o: o[0])
        d["t0"], d["t1"] = d["obs"][0][0], d["obs"][-1][0]
    return tl


def _sample_obs(obs: list, n: int = MAX_SAMPLES) -> list:
    if len(obs) <= n:
        return list(obs)
    idx = np.linspace(0, len(obs) - 1, n).round().astype(int)
    return [obs[i] for i in sorted(set(idx.tolist()))]


def _crop(bgr: np.ndarray, bbox: list[float]) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    return cv2.resize(bgr[y1:y2, x1:x2], (TILE_W, TILE_H))


def extract(tl: dict[str, dict], files: dict[str, str], start: float, stride: int,
            embedder: Any, samples: list | None = None, seek: str = "decode"
            ) -> tuple[dict[str, np.ndarray], dict[str, list]]:
    """Read each video once (same frame timing as diag_identity) and embed sampled boxes.

    ``samples`` (optional) collects every embedded sample as (track key, t, box height, embedding).
    """
    want: dict[str, dict[float, list]] = defaultdict(lambda: defaultdict(list))
    for k, d in tl.items():
        for t, bbox in _sample_obs(d["obs"]):
            want[d["cam"]][t].append((k, bbox))
    embs: dict[str, list] = defaultdict(list)
    crops: dict[str, list] = defaultdict(list)
    for cam, need in want.items():
        if cam not in files:
            print(f"[label] 缺少 {cam} 的录像，跳过该机位的 {len(need)} 个采样帧", flush=True)
            continue
        cap = cv2.VideoCapture(str(files[cam]))
        if not cap.isOpened():
            sys.exit(f"打不开 {cam}: {files[cam]}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        try:
            seek_to(cap, start, fps, seek, label=cam)
        except RuntimeError as exc:
            sys.exit(str(exc))
        t_end = max(need)
        k_step = 0
        left = len(need)
        while left:
            for _ in range(stride - 1):
                cap.grab()
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            t = round(start + k_step * stride / fps, 2)
            k_step += 1
            if t in need:
                left -= 1
                for k, bbox in need[t]:
                    c = _crop(bgr, bbox)
                    if c is None:
                        continue
                    crops[k].append((t, c))
                    e = embedder.embed(bgr, bbox)
                    if e is not None:
                        e = np.asarray(e, np.float32).reshape(-1)
                        embs[k].append(e)
                        if samples is not None:
                            samples.append((k, t, float(bbox[3] - bbox[1]), e))
            if t > t_end + 1.0:
                break
        cap.release()
        print(f"[label] {cam}: 取到 {len(need) - left}/{len(need)} 个采样帧", flush=True)
    feats = {}
    for k, lst in embs.items():
        m = np.mean([e / (np.linalg.norm(e) + 1e-8) for e in lst], axis=0)
        feats[k] = m / (np.linalg.norm(m) + 1e-8)
    return feats, crops


def group_tracklets(keys: list[str], feats: dict[str, np.ndarray], tl: dict[str, dict],
                    thr: float) -> dict[str, int]:
    """Average-linkage clustering; two tracks seen at the same time on the same camera never merge."""
    return group_tracklets_multi(keys, feats, tl, [thr])[thr]


def group_tracklets_multi(keys: list[str], feats: dict[str, np.ndarray], tl: dict[str, dict],
                          thrs: list[float]) -> dict[float, dict[str, int]]:
    """group_tracklets at several thresholds from one clustering run.

    Greedy average linkage: repeatedly merge the most similar pair of groups until the best similarity drops
    below the threshold. A higher threshold stops the same merge sequence earlier, so one run down to the lowest
    threshold gives every threshold. Each row keeps its best partner, so a merge costs O(n) instead of a full
    n×n scan (a whole class has thousands of tracks).
    """
    keys = [k for k in keys if k in feats]
    n = len(keys)
    if n == 0:
        return {t: {} for t in thrs}
    X = np.stack([feats[k] for k in keys])
    S = X @ X.T
    cam = np.array([tl[k]["cam"] for k in keys])
    t0 = np.array([tl[k]["t0"] for k in keys], float)
    t1 = np.array([tl[k]["t1"] for k in keys], float)
    overlap = np.minimum(t1[:, None], t1[None, :]) - np.maximum(t0[:, None], t0[None, :])
    S[(cam[:, None] == cam[None, :]) & (overlap > 0.3)] = -np.inf  # seen together: never the same person
    np.fill_diagonal(S, -np.inf)
    size = np.ones(n)
    best = S.max(1)
    arg = S.argmax(1)
    stop = min(thrs)
    merges: list[tuple[int, int, float]] = []
    while True:
        i = int(np.argmax(best))
        v = float(best[i])
        if not np.isfinite(v) or v < stop:
            break
        j = int(arg[i])
        merges.append((i, j, v))
        row = (size[i] * S[i] + size[j] * S[j]) / (size[i] + size[j])  # -inf (never merge) stays -inf
        S[i], S[:, i] = row, row
        S[i, i] = -np.inf
        S[j], S[:, j] = -np.inf, -np.inf
        size[i] += size[j]
        best[j] = -np.inf
        best[i], arg[i] = S[i].max(), S[i].argmax()
        stale = np.flatnonzero(((arg == i) | (arg == j)) & np.isfinite(best))
        stale = stale[stale != i]
        for k in stale:
            best[k], arg[k] = S[k].max(), S[k].argmax()
        col = S[:, i]
        up = (col > best) | ((col == best) & (i < arg) & np.isfinite(col))
        up[i] = False
        best[up], arg[up] = col[up], i
    out = {}
    for thr in thrs:
        members = {x: [x] for x in range(n)}
        for i, j, v in merges:
            if v < thr:
                break
            members[i] += members.pop(j)
        order = sorted(members.values(), key=lambda m: -sum(len(tl[keys[x]]["obs"]) for x in m))
        out[thr] = {keys[x]: g for g, m in enumerate(order) for x in m}
    return out


def _write_groups(out: Path, tl: dict[str, dict], groups: dict[str, int], crops: dict[str, list]) -> None:
    gdir = out / "groups"
    gdir.mkdir(parents=True, exist_ok=True)
    for old in gdir.glob("g_*.jpg"):
        old.unlink()
    by_g: dict[int, list[str]] = defaultdict(list)
    for k, g in groups.items():
        by_g[g].append(k)
    rows = []
    for g, ks in sorted(by_g.items()):
        ks.sort(key=lambda k: -len(tl[k]["obs"]))
        frames = sum(len(tl[k]["obs"]) for k in ks)
        cams = sorted({tl[k]["cam"] for k in ks})
        rows.append([f"g_{g:03d}", len(ks), frames, "/".join(c[-2:] for c in cams),
                     _mmss(min(tl[k]["t0"] for k in ks)), _mmss(max(tl[k]["t1"] for k in ks)), ""])
        tiles = []
        for k in ks[:MAX_TILES]:
            cs = crops.get(k) or []
            if not cs:
                continue
            t, c = cs[len(cs) // 2]
            tile = np.full((TILE_H + 16, TILE_W, 3), 30, np.uint8)
            tile[:TILE_H] = c
            cv2.putText(tile, f"{k.replace('cam_0', 'c')} {_mmss(t)}", (1, TILE_H + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
            tiles.append(tile)
        if not tiles:
            continue
        cols = min(10, len(tiles))
        n_rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((n_rows * (TILE_H + 16) + 28, cols * TILE_W, 3), 30, np.uint8)
        more = f"  (+{len(ks) - MAX_TILES} more)" if len(ks) > MAX_TILES else ""
        cv2.putText(sheet, f"g_{g:03d}  tracks={len(ks)} frames={frames}{more}", (4, 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1)
        for i, tile in enumerate(tiles):
            y, x = 28 + (i // cols) * (TILE_H + 16), (i % cols) * TILE_W
            sheet[y:y + TILE_H + 16, x:x + TILE_W] = tile
        cv2.imwrite(str(gdir / f"g_{g:03d}.jpg"), sheet)
    with (out / "groups.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["group", "tracks", "frames", "cams", "from", "to", "truth"])
        w.writerows(rows)
    with (out / "tracks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["track", "group", "cam", "track_id", "from", "to", "frames", "truth"])
        for k in sorted(tl, key=lambda k: (groups.get(k, 10 ** 6), tl[k]["cam"], tl[k]["t0"])):
            d = tl[k]
            g = groups.get(k)
            w.writerow([k, "" if g is None else f"g_{g:03d}", d["cam"], d["track_id"],
                        _mmss(d["t0"]), _mmss(d["t1"]), len(d["obs"]), ""])


def _labels_filled(out: Path) -> bool:
    for name in ("groups.csv", "tracks.csv"):
        p = out / name
        if p.is_file():
            with p.open(encoding="utf-8-sig") as f:
                if any((r.get("truth") or "").strip() for r in csv.DictReader(f)):
                    return True
    return False


def _students_sheet(gallery: str, out: Path) -> None:
    spec = importlib.util.spec_from_file_location("verify_day_enroll", ROOT / "scripts" / "verify_day_enroll.py")
    vde = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vde)
    prev = DATA / "outputs" / "live" / gallery / "enroll_preview"
    tiles = [vde._tile(vde._person_crop(p), p.stem) for p in sorted(prev.glob("stu_*.jpg"))]
    if not tiles:
        return
    cols = 8
    blank = np.full_like(tiles[0], 40)
    tiles += [blank] * (-len(tiles) % cols)
    rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(out / "students.jpg"), np.vstack(rows))


def cmd_prepare(args: argparse.Namespace) -> None:
    from src.identity.embedders import create_body_embedder

    run_dir = DATA / "outputs" / "diag" / args.run
    tracks = run_dir / "tracks.jsonl"
    if not tracks.is_file():
        sys.exit(f"找不到 {tracks}（先用 diag_identity.py --name {args.run} 跑一次）")
    out = _out(args.run)
    if _labels_filled(out) and not args.force:
        sys.exit(f"{out} 里已经有标注，重新 prepare 会覆盖；确认要覆盖请加 --force")
    out.mkdir(parents=True, exist_ok=True)
    files = {c: getattr(args, c) for c in CAMS if getattr(args, c)}
    tl = tracklets_from(load_records(tracks))
    print(f"[label] {len(tl)} 条轨迹，读取录像取样…", flush=True)
    t0 = time.time()
    samples: list = []
    feats, crops = extract(tl, files, _parse_time(args.start), max(1, args.stride), create_body_embedder(),
                           samples=samples, seek=getattr(args, "seek", "decode"))
    groups = group_tracklets(sorted(tl), feats, tl, args.thr)
    dim = len(next(iter(feats.values()))) if feats else 512
    np.savez_compressed(
        out / "features.npz",
        keys=np.array(list(feats)),
        feats=np.stack(list(feats.values())) if feats else np.zeros((0, dim), np.float32),
        s_keys=np.array([s[0] for s in samples]),
        s_t=np.array([s[1] for s in samples], np.float32),
        s_h=np.array([s[2] for s in samples], np.float32),
        s_feats=np.stack([s[3] for s in samples]) if samples else np.zeros((0, dim), np.float32),
    )
    cdir = out / "crops"
    cdir.mkdir(exist_ok=True)
    for k, cs in crops.items():
        for i, (t, c) in enumerate(cs):
            cv2.imwrite(str(cdir / f"{k.replace('#', '_')}_{i}_{t:.2f}.jpg"), c)
    (out / "tracklets.json").write_text(json.dumps(
        {"run": args.run, "start": _parse_time(args.start), "stride": args.stride,
         "tracklets": {k: d["obs"] for k, d in tl.items()}}, ensure_ascii=False), encoding="utf-8")
    _write_groups(out, tl, groups, crops)
    if args.gallery:
        _students_sheet(args.gallery, out)
    n_groups = len(set(groups.values()))
    print(f"[label] {len(tl)} 条轨迹 → {n_groups} 组（阈值 {args.thr}），{time.time() - t0:.0f}s", flush=True)
    print(f"[label] 截图墙 → {out / 'groups'}\n[label] 在 {out / 'groups.csv'} 的 truth 列填学号", flush=True)


def _load_crops(out: Path) -> dict[str, list]:
    crops: dict[str, list] = defaultdict(list)
    for p in sorted((out / "crops").glob("*.jpg")):
        cam1, cam2, tid, _i, t = p.stem.split("_")
        img = cv2.imread(str(p))
        if img is not None:
            crops[f"{cam1}_{cam2}#{tid}"].append((float(t), img))
    return crops


def cmd_regroup(args: argparse.Namespace) -> None:
    out = _out(args.run)
    if _labels_filled(out) and not args.force:
        sys.exit(f"{out} 里已经有标注，重新分组会覆盖；确认要覆盖请加 --force")
    z = np.load(out / "features.npz")
    feats = {str(k): v for k, v in zip(z["keys"], z["feats"])}
    doc = json.loads((out / "tracklets.json").read_text(encoding="utf-8"))
    tl = tracklets_from([
        {"cam": k.split("#")[0], "track_id": int(k.split("#")[1]), "t": t, "bbox": b}
        for k, obs in doc["tracklets"].items() for t, b in obs])
    groups = group_tracklets(sorted(tl), feats, tl, args.thr)
    _write_groups(out, tl, groups, _load_crops(out))
    print(f"[label] {len(tl)} 条轨迹 → {len(set(groups.values()))} 组（阈值 {args.thr}）")


# ---------------------------------------------------------------- eval


def load_truth(out: Path) -> dict[tuple[str, float], list[tuple[list[float], str]]]:
    """(cam, t) → [(bbox, truth)]; truth is a student id or 'none'."""
    doc = json.loads((out / "tracklets.json").read_text(encoding="utf-8"))
    g_lab: dict[str, str] = {}
    with (out / "groups.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            g_lab[r["group"]] = (r.get("truth") or "").strip()
    t_lab: dict[str, str] = {}
    t_grp: dict[str, str] = {}
    with (out / "tracks.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            t_lab[r["track"]] = (r.get("truth") or "").strip()
            t_grp[r["track"]] = r.get("group") or ""
    truth: dict[tuple[str, float], list] = defaultdict(list)
    for k, obs in doc["tracklets"].items():
        lab = t_lab.get(k) or g_lab.get(t_grp.get(k, ""), "")
        if lab.lower() in SKIP or lab.lower() == "mixed":
            continue
        lab = "none" if lab.lower() == "none" else lab
        cam = k.split("#")[0]
        for t, bbox in obs:
            truth[(cam, round(float(t), 2))].append((bbox, lab))
    return truth


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def evaluate(truth: dict, records: list[dict], iou_thr: float = 0.5) -> dict[str, Any]:
    by_frame: dict[tuple[str, float], list[dict]] = defaultdict(list)
    for r in records:
        by_frame[(r["cam"], round(float(r["t"]), 2))].append(r)
    c = Counter()
    by_conf: dict[str, Counter] = defaultdict(Counter)
    stu_frames: Counter = Counter()
    stu_hit: Counter = Counter()
    absorbed: dict[str, Counter] = defaultdict(Counter)  # assigned sid → truth counts
    seq: dict[tuple[str, int], list[tuple[float, str | None, str]]] = defaultdict(list)
    for key, gts in truth.items():
        recs = by_frame.get(key, [])
        used: set[int] = set()
        for bbox, lab in gts:
            best, bi = 0.0, -1
            for i, r in enumerate(recs):
                if i in used:
                    continue
                v = _iou(bbox, r["bbox"])
                if v > best:
                    best, bi = v, i
            if bi < 0 or best < iou_thr:
                c["missed_detection"] += 1
                continue
            used.add(bi)
            r = recs[bi]
            sid = r.get("student_id")
            conf = r.get("confidence") or "none"
            seq[(r["cam"], int(r["track_id"]))].append((key[1], sid, lab))
            if lab == "none":
                c["nonstudent"] += 1
                c["nonstudent_assigned"] += bool(sid)
                if sid:
                    absorbed[sid]["none"] += 1
                continue
            c["student"] += 1
            stu_frames[lab] += 1
            if not sid:
                c["unassigned"] += 1
                by_conf["none"]["n"] += 1
            elif sid == lab:
                c["correct"] += 1
                stu_hit[lab] += 1
                by_conf[conf]["n"] += 1
                by_conf[conf]["ok"] += 1
                absorbed[sid][lab] += 1
            else:
                c["wrong"] += 1
                by_conf[conf]["n"] += 1
                absorbed[sid][lab] += 1
    switches = 0
    for obs in seq.values():
        obs.sort()
        prev = None
        for _, sid, _lab in obs:
            if sid and prev and sid != prev:
                switches += 1
            prev = sid or prev
    assigned = c["correct"] + c["wrong"]
    return {
        "counts": dict(c),
        "accuracy": c["correct"] / c["student"] if c["student"] else None,
        "precision": c["correct"] / assigned if assigned else None,
        "wrong_rate": c["wrong"] / c["student"] if c["student"] else None,
        "unassigned_rate": c["unassigned"] / c["student"] if c["student"] else None,
        "nonstudent_assigned_rate": c["nonstudent_assigned"] / c["nonstudent"] if c["nonstudent"] else None,
        "by_conf": {k: dict(v) for k, v in by_conf.items()},
        "recall_by_student": {s: stu_hit[s] / n for s, n in stu_frames.items()},
        "purity_by_sid": {s: cnt.get(s, 0) / sum(cnt.values()) for s, cnt in absorbed.items()},
        "absorbed": {s: dict(cnt) for s, cnt in absorbed.items()},
        "switches": switches,
    }


def _pct(v: float | None) -> str:
    return "-" if v is None else f"{v:.0%}"


def eval_report(out: Path, runs: list[Path]) -> str:
    truth = load_truth(out)
    if not truth:
        sys.exit("还没有可用的标注：在 groups.csv / tracks.csv 的 truth 列填学号后再评估")
    names = [p.parent.name for p in runs]
    res = [evaluate(truth, load_records(p)) for p in runs]
    n_truth = sum(len(v) for v in truth.values())
    lines = [f"# 身份识别准确率（标注：{out.name}）", "",
             f"已标注 {n_truth} 个“人×帧”。正确 = 认成的学号与标注一致；错误 = 认成了别人；未识别 = 没给学号。", "",
             "| 指标 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]

    def row(label: str, f) -> None:
        lines.append(f"| {label} | " + " | ".join(f(r) for r in res) + " |")

    row("学生帧数", lambda r: str(r["counts"].get("student", 0)))
    row("**正确率**（正确 / 学生帧）", lambda r: _pct(r["accuracy"]))
    row("**错误率**（认成别人）", lambda r: _pct(r["wrong_rate"]))
    row("未识别", lambda r: _pct(r["unassigned_rate"]))
    row("给出学号时的准确度", lambda r: _pct(r["precision"]))
    for conf in ("high", "medium", "low", "sticky"):
        row(f"  {conf}：占学生帧 / 准确度", lambda r, c=conf: (
            f"{r['by_conf'].get(c, {}).get('n', 0) / max(1, r['counts'].get('student', 0)):.0%} / "
            f"{_pct((r['by_conf'].get(c, {}).get('ok', 0) / r['by_conf'][c]['n']) if r['by_conf'].get(c, {}).get('n') else None)}"))
    row("非学生被认成学生", lambda r: _pct(r["nonstudent_assigned_rate"]))
    row("轨迹内换学号次数", lambda r: str(r["switches"]))
    row("检测没对上的标注框", lambda r: str(r["counts"].get("missed_detection", 0)))
    lines += ["", "## 每个学生被认对的比例", "", "| 学生 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    studs = sorted({s for r in res for s in r["recall_by_student"]})
    for s in studs:
        lines.append(f"| {s} | " + " | ".join(_pct(r["recall_by_student"].get(s)) for r in res) + " |")
    lines += ["", "## 学号纯度（被认成该学号的帧里，真是本人的比例；低 = 吸人）", "",
              "| 学号 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s in sorted({s for r in res for s in r["purity_by_sid"]}):
        cells = []
        for r in res:
            p = r["purity_by_sid"].get(s)
            top = Counter({k: v for k, v in r["absorbed"].get(s, {}).items() if k != s}).most_common(2)
            extra = ("，混入 " + "、".join(f"{k}×{v}" for k, v in top)) if top else ""
            cells.append(f"{_pct(p)}{extra}" if p is not None else "-")
        lines.append(f"| {s} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def cmd_eval(args: argparse.Namespace) -> None:
    out = _out(args.run)
    runs = [Path(p) for p in args.tracks]
    for p in runs:
        if not p.is_file():
            sys.exit(f"找不到 {p}")
    text = eval_report(out, runs)
    dest = Path(args.out) if args.out else out / "eval.md"
    dest.write_text(text, encoding="utf-8")
    print(text)
    print(f"→ {dest}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="按外观把轨迹分组，生成截图墙和标注表")
    p.add_argument("--run", required=True, help="diag_identity 的 --name")
    for cam in CAMS:
        p.add_argument(f"--{cam}", default=None)
    p.add_argument("--start", default=None, help="与诊断时相同的 --start")
    p.add_argument("--stride", type=int, default=1, help="与诊断时相同的 --stride")
    p.add_argument("--thr", type=float, default=0.72, help="分组阈值（身体相似度，默认 0.72）")
    p.add_argument("--gallery", default=None, help="注册库 id：生成 students.jpg 缩略图方便对照")
    p.add_argument("--force", action="store_true", help="覆盖已有标注")
    p.add_argument("--seek", choices=["decode", "msec"], default="decode", help="与诊断时相同的 --seek")
    g = sub.add_parser("regroup", help="换阈值重新分组（不读录像）")
    g.add_argument("--run", required=True)
    g.add_argument("--thr", type=float, required=True)
    g.add_argument("--force", action="store_true")
    e = sub.add_parser("eval", help="用标注评估一个或多个 tracks.jsonl")
    e.add_argument("--run", required=True, help="标注所在的 run 名")
    e.add_argument("tracks", nargs="+")
    e.add_argument("--out", default=None)
    args = ap.parse_args()
    {"prepare": cmd_prepare, "regroup": cmd_regroup, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
