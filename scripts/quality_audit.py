#!/usr/bin/env python3
"""人脸 / 身体特征 / 跟踪质量审计：找出“人脸认不清、课内追踪不稳”的具体原因（不需要人工标注）。

  python scripts/quality_audit.py --suite eval1 --sessions c95a3958 909104f8

用 eval_suite 已经跑过的课（同一个评测时段、同一份诊断结果），重新读录像，每条轨迹每秒取一帧，记录：
  人脸：检测到几张脸、两眼间距（像素）、左右转头程度、检测置信度、清晰度、特征模长，以及与注册库的匹配分；
  身体：框高、被前面的人挡住的比例、是否被画面边缘截断、清晰度，以及与注册库的匹配分（比较几种打分方法）；
  跟踪：两人交叉后是否换人、轨迹在什么情况下断开、轨迹中途特征突变。
输出 data/outputs/quality/<name>/：report.html / report.md / summary.json / samples_<课>.csv / sheets/*.jpg

评测依据（都不需要标注）：同一条轨迹相隔 ≥2 秒的两帧是同一个人；同一机位同一时刻、框不重叠的两个人一定是不同的人；
质量高、分数高且多次一致的人脸匹配作为“人脸锚定”的近似真值，用来估计身体匹配的准确率。
"""

from __future__ import annotations

import argparse
import csv
import html
import importlib.util
import json
import os
import re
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

IOD_BINS = [(0, 10), (10, 14), (14, 18), (18, 24), (24, 1e9)]
YAW_BINS = [(0, 0.2), (0.2, 0.4), (0.4, 1e9)]
OCC_BINS = [(0, 0.01), (0.01, 0.2), (0.2, 0.5), (0.5, 1.01)]
H_BINS = [(0, 250), (250, 350), (350, 500), (500, 1e9)]
GATES = [0, 8, 12, 16, 20, 24, 32]
BODY_W, BODY_H, FACE_S = 72, 144, 64


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _q(a, q):
    a = [x for x in a if x is not None]
    return float(np.percentile(a, q)) if len(a) else None


def _f(v, fmt="{:.2f}"):
    return "-" if v is None or (isinstance(v, float) and np.isnan(v)) else fmt.format(v)


def _out(name: str) -> Path:
    return DATA / "outputs" / "quality" / name


# ---------------------------------------------------------------- geometry / quality primitives


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(a) -> float:
    return max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))


def iou(a, b) -> float:
    i = _inter(a, b)
    return i / (_area(a) + _area(b) - i)


def occlusion(box, others) -> tuple[float, float]:
    """(covered by people in front, covered by anyone) as a share of this box. In front = lower box bottom."""
    front = [o for o in others if o[3] > box[3]]
    return (max((_inter(box, o) / _area(box) for o in front), default=0.0),
            max((_inter(box, o) / _area(box) for o in others), default=0.0))


def truncated(box, shape, margin: float = 2.0) -> bool:
    h, w = shape[:2]
    return box[0] <= margin or box[1] <= margin or box[2] >= w - margin or box[3] >= h - margin


def sharpness(img) -> float:
    if img is None or img.size == 0:
        return 0.0
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return float(cv2.Laplacian(cv2.resize(g, (64, 64)), cv2.CV_64F).var())


def face_geometry(kps) -> tuple[float, float]:
    """(inter-ocular distance in px, yaw proxy): nose offset from the eye midpoint / eye distance (0 = frontal)."""
    k = np.asarray(kps, float)
    iod = float(np.linalg.norm(k[1] - k[0]))
    yaw = float((k[2, 0] - (k[0, 0] + k[1, 0]) / 2.0) / max(iod, 1e-3))
    return iod, yaw


def _crop(img, box, pad: float = 0.0):
    h, w = img.shape[:2]
    bw, bh = box[2] - box[0], box[3] - box[1]
    x1, y1 = max(0, int(box[0] - pad * bw)), max(0, int(box[1] - pad * bh))
    x2, y2 = min(w, int(box[2] + pad * bw)), min(h, int(box[3] + pad * bh))
    return img[y1:y2, x1:x2] if x2 > x1 and y2 > y1 else None


def face_probe(app, bgr: np.ndarray, body_box: list[float]) -> dict[str, Any]:
    """Same face crop and choice as the live InsightFaceEmbedder, plus quality measures of the chosen face."""
    from src.identity.perception import _estimate_face_bbox

    fb = _estimate_face_bbox(body_box, bgr.shape)
    h, w = bgr.shape[:2]
    bw, bh = max(1.0, fb[2] - fb[0]), max(1.0, fb[3] - fb[1])
    x1, y1 = max(0, int(fb[0] - 0.15 * bw)), max(0, int(fb[1] - 0.15 * bh))
    x2, y2 = min(w, int(fb[2] + 0.15 * bw)), min(h, int(fb[3] + 0.15 * bh))
    if x2 <= x1 or y2 <= y1:
        return {"n_faces": 0}
    crop = bgr[y1:y2, x1:x2]
    scale = 1.0
    ch, cw = crop.shape[:2]
    if max(ch, cw) < 320:
        scale = 320.0 / max(ch, cw)
        crop = cv2.resize(crop, (int(cw * scale), int(ch * scale)))
    faces = app.get(crop)
    out: dict[str, Any] = {"n_faces": len(faces)}
    if not faces:
        return out
    upper = [f for f in faces if (float(f.bbox[1]) + float(f.bbox[3])) / 2.0 <= 0.80 * crop.shape[0]]
    f = max(upper or faces, key=lambda f: float(f.det_score))
    box = [float(f.bbox[0]) / scale + x1, float(f.bbox[1]) / scale + y1,
           float(f.bbox[2]) / scale + x1, float(f.bbox[3]) / scale + y1]
    kps = np.asarray(f.kps, float) / scale + np.array([x1, y1])
    iod, yaw = face_geometry(kps)
    cx = (box[0] + box[2]) / 2
    raw = getattr(f, "embedding", None)
    out.update({
        "det": float(f.det_score), "iod": iod, "yaw": yaw, "face_h": box[3] - box[1],
        "norm": float(np.linalg.norm(raw)) if raw is not None else None,
        "inside": bool(body_box[0] <= cx <= body_box[2] and box[3] <= body_box[1] + 0.45 * (body_box[3] - body_box[1])),
        "sharp": sharpness(_crop(bgr, box)),
        "emb": np.asarray(f.normed_embedding, np.float32), "box": box,
    })
    return out


# ---------------------------------------------------------------- frame extraction


def sample_grid(records: list[dict], every: float) -> dict[str, dict[float, list[dict]]]:
    """Per camera: one frame per `every` seconds (the same frames for all tracks), all records at those frames."""
    by: dict[str, dict[float, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by[r["cam"]][round(float(r["t"]), 2)].append(r)
    out = {}
    for cam, frames in by.items():
        keep, nxt = {}, None
        for t in sorted(frames):
            if nxt is None or t >= nxt - 1e-6:
                keep[t] = frames[t]
                nxt = t + every
        out[cam] = keep
    return out


def _label_checks(label: Path, cam: str, n: int = 8) -> dict[float, list[tuple[str, np.ndarray]]]:
    """The earliest label_tracks samples of a camera: reference embeddings to prove the frames line up."""
    p = label / "features.npz"
    if not p.is_file():
        return {}
    z = np.load(p)
    if "s_keys" not in z.files:
        return {}
    rows = sorted((float(t), str(k), f) for k, t, f in zip(z["s_keys"], z["s_t"], z["s_feats"])
                  if str(k).startswith(cam + "#"))[:n]
    out: dict[float, list] = defaultdict(list)
    for t, k, f in rows:
        out[round(t, 2)].append((k, np.asarray(f, np.float32) / (np.linalg.norm(f) + 1e-8)))
    return out


def extract(session: dict, records: list[dict], every: float, seek: str, face_app, body, crops_dir: Path,
            stride: int = 1) -> list[dict]:
    from src.utils.video_io import seek_to

    grid = sample_grid(records, every)
    label = DATA / "outputs" / "label" / session["run"]
    crops_dir.mkdir(parents=True, exist_ok=True)
    start = float(session["start"])
    samples: list[dict] = []
    for cam, need in sorted(grid.items()):
        path = session["files"].get(cam)
        if not path:
            continue
        checks = _label_checks(label, cam)
        modes = [seek] if seek != "auto" else ["msec", "decode"]
        for mode in modes:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                sys.exit(f"打不开 {cam}: {path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
            seek_to(cap, start, fps, mode, label=cam)
            got: list[dict] = []
            sims: list[float] = []
            aligned = None if checks else True
            t_end = max(need)
            k = 0
            while True:
                for _ in range(stride - 1):
                    cap.grab()
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    break
                t = round(start + k * stride / fps, 2)
                k += 1
                if aligned is None and t in checks:
                    for key, ref in checks[t]:
                        r = next((x for x in records if x["cam"] == cam and round(float(x["t"]), 2) == t
                                  and f"{cam}#{int(x['track_id'])}" == key), None)
                        if r is not None:
                            e = body.embed(bgr, r["bbox"])
                            if e is not None:
                                e = np.asarray(e, np.float32).reshape(-1)
                                sims.append(float(e / (np.linalg.norm(e) + 1e-8) @ ref))
                    if len(sims) >= 6 or t >= max(checks):
                        aligned = bool(sims) and float(np.median(sims)) >= 0.95
                        print(f"[quality] {cam} 定位方式 {mode}：与外观分组样本的一致度 {np.median(sims) if sims else 0:.3f}"
                              + ("" if aligned else " → 不一致"), flush=True)
                        if not aligned:
                            break
                if t in need:
                    got += _process_frame(bgr, cam, t, need[t], face_app, body, crops_dir, len(samples) + len(got))
                if t > t_end + 1.0:
                    break
            cap.release()
            if aligned is None:
                aligned = False
            if aligned:
                samples += got
                print(f"[quality] {cam}: {len(got)} 个样本", flush=True)
                break
            for p in crops_dir.glob(f"{cam}_*.jpg"):
                p.unlink()
        else:
            sys.exit(f"{cam} 的画面与诊断结果对不上（两种定位方式都试过）。请用 eval_suite --redo 重跑这堂课")
    return samples


def _process_frame(bgr, cam, t, recs, face_app, body, crops_dir, base) -> list[dict]:
    boxes = [[float(v) for v in r["bbox"]] for r in recs]
    if hasattr(body, "embed_batch"):
        embs = body.embed_batch(bgr, boxes)
    else:
        embs = [body.embed(bgr, b) for b in boxes]
    out = []
    for i, (r, box, e) in enumerate(zip(recs, boxes, embs)):
        if e is None:
            continue
        e = np.asarray(e, np.float32).reshape(-1)
        others = [b for j, b in enumerate(boxes) if j != i]
        occ_f, occ_a = occlusion(box, others)
        idx = base + len(out)
        name = f"{cam}_{idx}"
        crop = _crop(bgr, box)
        if crop is not None:
            cv2.imwrite(str(crops_dir / f"{name}.jpg"), cv2.resize(crop, (BODY_W, BODY_H)))
        fp = face_probe(face_app, bgr, box) if face_app is not None else {"n_faces": 0}
        if fp.get("box") is not None:
            fc = _crop(bgr, fp["box"], 0.25)
            if fc is not None:
                cv2.imwrite(str(crops_dir / f"{name}_f.jpg"), cv2.resize(fc, (FACE_S, FACE_S)))
        out.append({
            "i": idx, "crop": name, "cam": cam, "t": t, "key": f"{cam}#{int(r['track_id'])}", "bbox": box,
            "h": box[3] - box[1], "occ": occ_f, "occ_any": occ_a, "trunc": truncated(box, bgr.shape),
            "sharp": sharpness(crop), "sid": r.get("student_id"), "conf": r.get("confidence"),
            "body": e / (np.linalg.norm(e) + 1e-8),
            "n_faces": fp.get("n_faces", 0), "f_det": fp.get("det"), "f_iod": fp.get("iod"), "f_yaw": fp.get("yaw"),
            "f_h": fp.get("face_h"), "f_norm": fp.get("norm"), "f_inside": fp.get("inside"),
            "f_sharp": fp.get("sharp"), "face": fp.get("emb"),
        })
    return out


def save_samples(path: Path, samples: list[dict]) -> None:
    meta = [{k: v for k, v in s.items() if k not in ("body", "face")} for s in samples]
    dim_f = next((len(s["face"]) for s in samples if s["face"] is not None), 512)
    np.savez_compressed(path.with_suffix(".npz"),
                        body=np.stack([s["body"] for s in samples]) if samples else np.zeros((0, 512), np.float32),
                        face=np.stack([s["face"] if s["face"] is not None else np.zeros(dim_f, np.float32)
                                       for s in samples]) if samples else np.zeros((0, dim_f), np.float32),
                        has_face=np.array([s["face"] is not None for s in samples], bool))
    path.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


def load_samples(path: Path) -> list[dict]:
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    z = np.load(path.with_suffix(".npz"))
    for s, b, f, hf in zip(meta, z["body"], z["face"], z["has_face"]):
        s["body"] = np.asarray(b, np.float32)
        s["face"] = np.asarray(f, np.float32) if hf else None
    return meta


# ---------------------------------------------------------------- pairs and verification


def make_pairs(samples: list[dict], min_gap: float = 2.0, per_track: int = 15, seed: int = 0
               ) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
    """Positives: same track ≥ min_gap s apart (capped per track). Negatives: same camera and frame, boxes apart."""
    rng = np.random.default_rng(seed)
    by_key: dict[str, list[int]] = defaultdict(list)
    by_frame: dict[tuple, list[int]] = defaultdict(list)
    for n, s in enumerate(samples):
        by_key[s["key"]].append(n)
        by_frame[(s["cam"], s["t"])].append(n)
    pos = []
    for idx in by_key.values():
        cand = [(a, b) for x, a in enumerate(idx) for b in idx[x + 1:] if abs(samples[b]["t"] - samples[a]["t"]) >= min_gap]
        if len(cand) > per_track:
            cand = [cand[i] for i in sorted(rng.choice(len(cand), per_track, replace=False))]
        pos += cand
    neg = [(a, b) for idx in by_frame.values() for x, a in enumerate(idx) for b in idx[x + 1:]
           if _inter(samples[a]["bbox"], samples[b]["bbox"]) == 0]
    return pos, neg


def binned_verification(samples, pos, neg, vec: str, value, bins, re_, higher_is_better: bool = True) -> list[dict]:
    """Verification per quality bin. A pair belongs to the bin of its worse sample."""
    def bin_of(v):
        return next((i for i, (lo, hi) in enumerate(bins) if lo <= v < hi), None)

    def pair_bin(a, b):
        va, vb = value(samples[a]), value(samples[b])
        if va is None or vb is None or samples[a][vec] is None or samples[b][vec] is None:
            return None
        return bin_of(min(va, vb) if higher_is_better else max(va, vb))

    P: dict[int, list[float]] = defaultdict(list)
    N: dict[int, list[float]] = defaultdict(list)
    for pairs, acc in ((pos, P), (neg, N)):
        for a, b in pairs:
            i = pair_bin(a, b)
            if i is not None:
                acc[i].append(float(samples[a][vec] @ samples[b][vec]))
    rows = []
    for i, bn in enumerate(bins):
        p, n = np.array(P[i]), np.array(N[i])
        v = re_.verification(p, n) if len(p) and len(n) else {"n_pos": int(len(p)), "n_neg": int(len(n))}
        rows.append({"bin": bn, **{k: v.get(k) for k in ("n_pos", "n_neg", "auc", "tar_far1", "pos_p50", "neg_p50",
                                                        "neg_p99", "eer")}})
    return rows


# ---------------------------------------------------------------- gallery


def load_gallery(gallery: str) -> dict[str, dict]:
    from src.identity.enrollment import EnrollmentGallery

    g = EnrollmentGallery(gallery)
    out = {}
    for sid in g.list_students():
        d = g.load_student(sid)
        n = lambda v: np.asarray(v, np.float32).reshape(-1) / (np.linalg.norm(v) + 1e-8)  # noqa: E731
        out[sid] = {"face": [n(f) for f in d.get("face") or []], "body": [n(b) for b in d.get("body") or []]}
    return out


def gallery_scores(X: np.ndarray, G: dict[str, list[np.ndarray]], method: str,
                   center: np.ndarray | None = None) -> tuple[list[str], np.ndarray]:
    """(sids, scores N×S) for gallery scoring methods: max (live), centroid, top3, centered, csls."""
    sids = [s for s in G if G[s]]
    if not sids or not len(X):
        return sids, np.zeros((len(X), len(sids)))
    if method in ("centered", "csls") and center is not None:
        Xc = X - center
        Xc /= np.linalg.norm(Xc, axis=1, keepdims=True) + 1e-8
    else:
        Xc = X
    cols = []
    for s in sids:
        M = np.stack(G[s])
        if method == "max":
            cols.append((X @ M.T).max(1))
        elif method == "top3":
            S = np.sort(X @ M.T, axis=1)[:, ::-1]
            cols.append(S[:, :3].mean(1))
        else:
            c = M.mean(0)
            if method in ("centered", "csls") and center is not None:
                c = c - center
            c = c / (np.linalg.norm(c) + 1e-8)
            cols.append((Xc if method in ("centered", "csls") else X) @ c)
    S = np.stack(cols, 1)
    if method == "csls":
        S = S - S.mean(0, keepdims=True)  # hubness: remove how much each student resembles everyone
    return sids, S


def top1(sids: list[str], S: np.ndarray) -> tuple[list[str | None], np.ndarray, np.ndarray]:
    if not len(S) or not sids:
        return [None] * len(S), np.zeros(len(S)), np.zeros(len(S))
    o = np.argsort(-S, axis=1)
    best = S[np.arange(len(S)), o[:, 0]]
    second = S[np.arange(len(S)), o[:, 1]] if S.shape[1] > 1 else np.full(len(S), -1.0)
    return [sids[i] for i in o[:, 0]], best, best - second


def _frontal(yaw, limit: float = 0.35) -> bool:
    return yaw is not None and abs(yaw) <= limit


def face_anchors(samples, fsid, fbest, fmargin, gate, thr: float = 0.55, margin: float = 0.08,
                 min_votes: int = 2) -> dict[str, str]:
    """Track → student, when ≥ min_votes good faces of the track agree (≥ 2/3) with high, clear gallery matches."""
    votes: dict[str, list[str]] = defaultdict(list)
    for n, s in enumerate(samples):
        if gate(s) and fsid[n] is not None and fbest[n] >= thr and fmargin[n] >= margin:
            votes[s["key"]].append(fsid[n])
    out = {}
    for k, v in votes.items():
        sid, c = Counter(v).most_common(1)[0]
        if c >= min_votes and c >= 2 * len(v) / 3:
            out[k] = sid
    return out


# ---------------------------------------------------------------- tracking


def tracking_events(records: list[dict], samples: list[dict], neg_p50: float | None, minutes: float,
                    iou_thr: float = 0.3) -> dict[str, Any]:
    lt = _script("label_tracks")
    tl = lt.tracklets_from(records)
    frames: dict[tuple, list[tuple[str, list]]] = defaultdict(list)
    for r in records:
        frames[(r["cam"], round(float(r["t"]), 2))].append((f"{r['cam']}#{int(r['track_id'])}", r["bbox"]))
    # crossing episodes
    episodes: dict[tuple, list[float]] = defaultdict(list)
    for (cam, t), lst in frames.items():
        for x, (ka, ba) in enumerate(lst):
            for kb, bb in lst[x + 1:]:
                if iou(ba, bb) >= iou_thr:
                    episodes[tuple(sorted((ka, kb)))].append(t)
    by_key: dict[str, list[int]] = defaultdict(list)
    for n, s in enumerate(samples):
        by_key[s["key"]].append(n)

    def near(key, t, before: bool, span: float = 3.0):
        idx = [n for n in by_key.get(key, []) if (samples[n]["t"] <= t if before else samples[n]["t"] >= t)
               and abs(samples[n]["t"] - t) <= span and samples[n]["occ_any"] < 0.2]
        return (max if before else min)(idx, key=lambda n: samples[n]["t"]) if idx else None

    events = []
    for (ka, kb), ts in episodes.items():
        ts = sorted(ts)
        groups, cur = [], [ts[0]]
        for t in ts[1:]:
            if t - cur[-1] > 1.0:
                groups.append(cur)
                cur = [t]
            else:
                cur.append(t)
        groups.append(cur)
        for g in groups:
            ab, aa = near(ka, g[0] - 0.3, True), near(ka, g[-1] + 0.3, False)
            bb, ba = near(kb, g[0] - 0.3, True), near(kb, g[-1] + 0.3, False)
            ev = {"a": ka, "b": kb, "t0": g[0], "t1": g[-1], "score": None, "idx": [ab, aa, bb, ba]}
            if None not in (ab, aa, bb, ba):
                v = lambda i: samples[i]["body"]  # noqa: E731
                keep = float(v(ab) @ v(aa) + v(bb) @ v(ba))
                swap = float(v(ab) @ v(ba) + v(bb) @ v(aa))
                ev["score"] = swap - keep
            events.append(ev)
    scored = [e for e in events if e["score"] is not None]
    swaps = [e for e in scored if e["score"] > 0.10]
    # how tracks end
    fw = max((float(r["bbox"][2]) for r in records), default=1920.0)
    fh = max((float(r["bbox"][3]) for r in records), default=1080.0)
    ends = Counter()
    for k, d in tl.items():
        if d["t1"] - d["t0"] < 1.0:
            continue
        t1, box = d["obs"][-1]
        others = [b for kk, b in frames[(d["cam"], round(t1, 2))] if kk != k]
        if box[0] <= 4 or box[2] >= fw - 4 or box[3] >= fh - 4:
            ends["出画"] += 1
        elif any(iou(box, o) >= 0.1 or _inter(box, o) / _area(box) >= 0.3 for o in others):
            ends["与他人重叠时"] += 1
        else:
            ends["其他（漏检/姿态）"] += 1
    # silent drift: consecutive samples of one track suddenly unlike each other, nobody overlapping
    drift = 0
    if neg_p50 is not None:
        for idx in by_key.values():
            idx = sorted(idx, key=lambda n: samples[n]["t"])
            for a, b in zip(idx, idx[1:]):
                A, B = samples[a], samples[b]
                if B["t"] - A["t"] <= 1.6 and A["occ_any"] < 0.05 and B["occ_any"] < 0.05 and \
                        float(A["body"] @ B["body"]) < neg_p50:
                    drift += 1
    # identity flips near crossings
    seq: dict[str, list[tuple[float, str]]] = defaultdict(list)
    for r in records:
        if r.get("student_id"):
            seq[f"{r['cam']}#{int(r['track_id'])}"].append((float(r["t"]), r["student_id"]))
    cross_t: dict[str, list[float]] = defaultdict(list)
    for (ka, kb), ts in episodes.items():
        cross_t[ka] += ts
        cross_t[kb] += ts
    flips = flips_near = 0
    for k, obs in seq.items():
        obs.sort()
        ct = np.array(sorted(cross_t.get(k, [])))
        for (_, a), (t, b) in zip(obs, obs[1:]):
            if a != b:
                flips += 1
                if len(ct) and np.min(np.abs(ct - t)) <= 1.0:
                    flips_near += 1
    n_end = sum(ends.values()) or 1
    return {"crossings": len(events), "crossings_per_min": len(events) / minutes, "scored": len(scored),
            "swaps": len(swaps), "swaps_per_min": len(swaps) / minutes,
            "swap_share": len(swaps) / len(scored) if scored else None,
            "ends": {k: v / n_end for k, v in ends.items()}, "n_ends": sum(ends.values()),
            "drift": drift, "drift_per_min": drift / minutes,
            "flips": flips, "flips_near_crossing": flips_near / flips if flips else None,
            "events": sorted(scored, key=lambda e: -e["score"])[:16]}


# ---------------------------------------------------------------- analysis of one session


def analyse_session(s: dict, samples: list[dict], records: list[dict], G: dict[str, dict], args) -> dict[str, Any]:
    re_ = _script("reid_eval")
    minutes = max(1.0, float(s["duration"])) / 60.0
    pos, neg = make_pairs(samples)
    has_f = [x for x in samples if x["face"] is not None]
    yaw_abs = lambda x: abs(x["f_yaw"]) if x["f_yaw"] is not None else None  # noqa: E731

    face = {
        "n": len(samples), "detected": len(has_f) / max(1, len(samples)),
        "multi_face": float(np.mean([x["n_faces"] > 1 for x in samples])) if samples else None,
        "outside_body": float(np.mean([not x["f_inside"] for x in has_f])) if has_f else None,
        "iod": [_q([x["f_iod"] for x in has_f], q) for q in (10, 50, 90)],
        "yaw": [_q([yaw_abs(x) for x in has_f], q) for q in (10, 50, 90)],
        "det": [_q([x["f_det"] for x in has_f], q) for q in (10, 50, 90)],
        "frontal_share": float(np.mean([yaw_abs(x) < 0.2 for x in has_f])) if has_f else None,
        "by_iod": binned_verification(samples, pos, neg, "face", lambda x: x["f_iod"], IOD_BINS, re_),
        "by_yaw": binned_verification(samples, pos, neg, "face", yaw_abs, YAW_BINS, re_, higher_is_better=False),
    }
    # gallery face matching (live: max over samples)
    FG = {k: v["face"] for k, v in G.items()}
    BG = {k: v["body"] for k, v in G.items()}
    dim_f = next((len(x["face"]) for x in samples if x["face"] is not None), 512)
    Fx = np.stack([x["face"] if x["face"] is not None else np.zeros(dim_f, np.float32) for x in samples]) \
        if samples else np.zeros((0, dim_f))
    fs_sids, FS = gallery_scores(Fx, FG, "max")
    fsid, fbest, fmargin = top1(fs_sids, FS)
    for n, x in enumerate(samples):
        if x["face"] is None:
            fsid[n], fbest[n], fmargin[n] = None, 0.0, 0.0

    def gate_fn(g):
        return lambda x: (x["face"] is not None and (x["f_iod"] or 0) >= g and _frontal(x["f_yaw"])
                          and (x["f_det"] or 0) >= 0.7 and bool(x["f_inside"]))

    keys_long = {x["key"] for x in samples}
    span = defaultdict(list)
    for x in samples:
        span[x["key"]].append(x["t"])
    keys_long = {k for k in keys_long if max(span[k]) - min(span[k]) >= 3.0}
    gates = []
    for g in GATES:
        gf = gate_fn(g)
        ok = [n for n, x in enumerate(samples) if gf(x)]
        okset = set(ok)
        P = np.array([float(samples[a]["face"] @ samples[b]["face"]) for a, b in pos if a in okset and b in okset])
        N = np.array([float(samples[a]["face"] @ samples[b]["face"]) for a, b in neg if a in okset and b in okset])
        v = re_.verification(P, N) if len(P) and len(N) else {}
        votes: dict[str, list[str]] = defaultdict(list)
        for n in ok:
            votes[samples[n]["key"]].append(fsid[n])
        agree = [Counter(v_).most_common(1)[0][1] / len(v_) for v_ in votes.values() if len(v_) >= 2]
        gates.append({"iod": g, "faces": len(ok), "share": len(ok) / max(1, len(samples)),
                      "n_pos": int(len(P)), "n_neg": int(len(N)), "auc": v.get("auc"), "tar_far1": v.get("tar_far1"),
                      "pos_p50": v.get("pos_p50"), "neg_p99": v.get("neg_p99"),
                      "gallery_p50": _q([fbest[n] for n in ok], 50), "gallery_ge_055": float(np.mean([fbest[n] >= 0.55 for n in ok])) if ok else None,
                      "track_agree": float(np.mean(agree)) if agree else None,
                      "track_coverage": len({samples[n]["key"] for n in ok} & keys_long) / max(1, len(keys_long))})
    face["gates"] = gates
    good = [r for r in gates if r["auc"] is not None and r["n_pos"] >= 20 and r["auc"] >= 0.95
            and (r["tar_far1"] or 0) >= 0.5]
    face["recommended_gate"] = good[0]["iod"] if good else None
    testable = [r for r in gates if r["auc"] is not None and r["n_pos"] >= 20]
    face["gate_status"] = "ok" if good else ("unreliable" if testable else "too_few")
    gate_iod = face["recommended_gate"] if face["recommended_gate"] is not None else 16
    anchors = face_anchors(samples, fsid, fbest, fmargin, gate_fn(gate_iod))
    face["anchor_gate"] = gate_iod
    face["anchored_tracks"] = len(anchors)
    face["anchored_share"] = float(np.mean([x["key"] in anchors for x in samples])) if samples else None

    # body
    body = {
        "occ_share": float(np.mean([x["occ"] >= 0.2 for x in samples])) if samples else None,
        "trunc_share": float(np.mean([x["trunc"] for x in samples])) if samples else None,
        "h": [_q([x["h"] for x in samples], q) for q in (10, 50, 90)],
        "by_occ": binned_verification(samples, pos, neg, "body", lambda x: x["occ"], OCC_BINS, re_,
                                      higher_is_better=False),
        "by_h": binned_verification(samples, pos, neg, "body", lambda x: x["h"], H_BINS, re_),
    }
    P = np.array([float(samples[a]["body"] @ samples[b]["body"]) for a, b in pos])
    N = np.array([float(samples[a]["body"] @ samples[b]["body"]) for a, b in neg])
    body["all"] = re_.verification(P, N) if len(P) and len(N) else {}
    clean = lambda n: samples[n]["occ_any"] < 0.05 and not samples[n]["trunc"]  # noqa: E731
    Pc = np.array([float(samples[a]["body"] @ samples[b]["body"]) for a, b in pos if clean(a) and clean(b)])
    Nc = np.array([float(samples[a]["body"] @ samples[b]["body"]) for a, b in neg if clean(a) and clean(b)])
    body["clean"] = re_.verification(Pc, Nc) if len(Pc) and len(Nc) else {}
    # gallery body scoring methods
    Bx = np.stack([x["body"] for x in samples]) if samples else np.zeros((0, 512))
    center = Bx.mean(0) if len(Bx) else None
    by_key: dict[str, list[int]] = defaultdict(list)
    for n, x in enumerate(samples):
        by_key[x["key"]].append(n)
    methods = {}
    for m in ("max", "top3", "centroid", "centered", "csls"):
        sids, S = gallery_scores(Bx, BG, m, center)
        t1, best, margin = top1(sids, S)
        cnt = Counter(t1)
        stab = [Counter(t1[n] for n in idx).most_common(1)[0][1] / len(idx) for idx in by_key.values() if len(idx) >= 3]
        lab = [(t1[n], anchors[samples[n]["key"]]) for n in range(len(samples)) if samples[n]["key"] in anchors]
        clean_lab = [(t1[n], anchors[samples[n]["key"]]) for n in range(len(samples))
                     if samples[n]["key"] in anchors and clean(n)]
        methods[m] = {"hub_sid": cnt.most_common(1)[0][0] if cnt else None,
                      "hub_share": cnt.most_common(1)[0][1] / len(t1) if t1 else None,
                      "distinct": len(cnt), "stability": float(np.mean(stab)) if stab else None,
                      "near_tie": float(np.mean(margin < 0.03)) if len(margin) else None,
                      "acc_anchor": float(np.mean([a == b for a, b in lab])) if lab else None, "n_anchor": len(lab),
                      "acc_anchor_clean": float(np.mean([a == b for a, b in clean_lab])) if clean_lab else None}
    body["methods"] = methods
    sys_lab = [(x["sid"], anchors[x["key"]]) for x in samples if x["key"] in anchors and x["sid"]]
    body["system_acc_anchor"] = float(np.mean([a == b for a, b in sys_lab])) if sys_lab else None
    # gallery audit: how much each enrolled student resembles everyone (hubness) and its own consistency
    sids, S = gallery_scores(Bx, BG, "max")
    t1_live, _b, _m = top1(sids, S)
    live_cnt = Counter(t1_live)
    gal = []
    for j, sid in enumerate(sids):
        own = BG[sid]
        intra = [float(a @ b) for x, a in enumerate(own) for b in own[x + 1:]]
        fown = FG.get(sid) or []
        fintra = [float(a @ b) for x, a in enumerate(fown) for b in fown[x + 1:]]
        gal.append({"sid": sid, "n_body": len(own), "n_face": len(fown),
                    "body_intra": float(np.mean(intra)) if intra else None,
                    "face_intra": float(np.mean(fintra)) if fintra else None,
                    "mean_sim": float(S[:, j].mean()) if len(S) else None,
                    "top1_share": live_cnt.get(sid, 0) / max(1, len(t1_live))})
    body["gallery"] = sorted(gal, key=lambda r: -(r["top1_share"] or 0))
    neg_p50 = body["all"].get("neg_p50")
    track = tracking_events(records, samples, neg_p50, minutes)
    return {"face": face, "body": body, "track": track, "anchors": anchors,
            "fsid": fsid, "fbest": [float(v) for v in fbest]}


# ---------------------------------------------------------------- sheets


def _tile(path_or_img, l1: str, l2: str = "", w: int = BODY_W, h: int = BODY_H):
    img = cv2.imread(str(path_or_img)) if isinstance(path_or_img, (str, Path)) else path_or_img
    tile = np.full((h + 30, w, 3), 40, np.uint8)
    if img is not None and getattr(img, "size", 0):
        s = min(w / img.shape[1], h / img.shape[0])
        im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        y, x = (h - im.shape[0]) // 2, (w - im.shape[1]) // 2
        tile[y:y + im.shape[0], x:x + im.shape[1]] = im
    cv2.putText(tile, l1, (2, h + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)
    cv2.putText(tile, l2, (2, h + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (120, 230, 255), 1)
    return tile


def _grid(tiles: list[np.ndarray], per_row: int) -> np.ndarray | None:
    if not tiles:
        return None
    hh = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((hh - t.shape[0], t.shape[1], 3), 255, np.uint8)]) if t.shape[0] < hh else t
             for t in tiles]
    while len(tiles) % per_row:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + per_row]) for i in range(0, len(tiles), per_row)])


def write_sheets(out: Path, s: dict, samples: list[dict], A: dict, gallery: str) -> dict[str, str]:
    vde = _script("verify_day_enroll")
    crops = out / "crops" / s["short"]
    sheets = out / "sheets"
    sheets.mkdir(parents=True, exist_ok=True)
    made = {}
    # faces by inter-ocular distance: what each quality level looks like
    tiles = []
    rng = np.random.default_rng(0)
    for lo, hi in IOD_BINS:
        idx = [n for n, x in enumerate(samples) if x["face"] is not None and lo <= (x["f_iod"] or 0) < hi]
        for n in (rng.choice(idx, min(8, len(idx)), replace=False) if idx else []):
            x = samples[n]
            tiles.append(_tile(crops / f"{x['crop']}_f.jpg", f"iod {x['f_iod']:.0f} yaw {x['f_yaw']:+.1f}",
                               f"det {x['f_det']:.2f} {A['fsid'][n] or ''} {A['fbest'][n]:.2f}", FACE_S * 2, FACE_S * 2))
    img = _grid(tiles, 8)
    if img is not None:
        cv2.imwrite(str(sheets / f"{s['short']}_faces_by_quality.jpg"), img)
        made["faces_by_quality"] = f"{s['short']}_faces_by_quality.jpg"
    # best faces vs the enrolled student they match
    prev = DATA / "outputs" / "live" / gallery / "enroll_preview"
    best = sorted((n for n, x in enumerate(samples) if x["face"] is not None and _frontal(x["f_yaw"])),
                  key=lambda n: -(samples[n]["f_iod"] or 0))
    seen, tiles = set(), []
    for n in best:
        if samples[n]["key"] in seen:
            continue
        seen.add(samples[n]["key"])
        x = samples[n]
        tiles.append(np.hstack([_tile(crops / f"{x['crop']}_f.jpg", f"{x['key'].replace('cam_', 'c')}",
                                      f"iod {x['f_iod']:.0f}", FACE_S * 2, FACE_S * 2),
                                _tile(vde._person_crop(prev / f"{A['fsid'][n]}.jpg") if A["fsid"][n] else None,
                                      f"{A['fsid'][n] or '-'}", f"face {A['fbest'][n]:.2f}", FACE_S * 2, FACE_S * 2),
                                np.full((FACE_S * 2 + 30, 8, 3), 255, np.uint8)]))
        if len(tiles) >= 24:
            break
    img = _grid(tiles, 4)
    if img is not None:
        cv2.imwrite(str(sheets / f"{s['short']}_best_faces.jpg"), img)
        made["best_faces"] = f"{s['short']}_best_faces.jpg"
    # suspected swaps at crossings: A before, A after | B before, B after
    tiles = []
    for e in A["track"]["events"]:
        if e["score"] is None or e["score"] <= 0.10:
            continue
        ab, aa, bb, ba = e["idx"]
        row = [_tile(crops / f"{samples[i]['crop']}.jpg", lab, f"t {samples[i]['t']:.0f}")
               for i, lab in ((ab, "A before"), (aa, "A after"), (bb, "B before"), (ba, "B after"))]
        row.append(np.full((BODY_H + 30, 10, 3), 255, np.uint8))
        tiles.append(np.hstack(row))
    img = _grid(tiles, 3)
    if img is not None:
        cv2.imwrite(str(sheets / f"{s['short']}_swaps.jpg"), img)
        made["swaps"] = f"{s['short']}_swaps.jpg"
    # the enrolled students that attract the most matches
    tiles = [_tile(vde._person_crop(prev / f"{r['sid']}.jpg"), r["sid"], f"top1 {r['top1_share']:.0%}")
             for r in A["body"]["gallery"][:8]]
    img = _grid(tiles, 8)
    if img is not None:
        cv2.imwrite(str(sheets / f"{s['short']}_gallery_hubs.jpg"), img)
        made["gallery_hubs"] = f"{s['short']}_gallery_hubs.jpg"
    return made


def write_samples_csv(path: Path, samples: list[dict], A: dict) -> None:
    cols = ["crop", "cam", "t", "key", "h", "occ", "occ_any", "trunc", "sharp", "sid", "conf", "n_faces", "f_det",
            "f_iod", "f_yaw", "f_h", "f_norm", "f_inside", "f_sharp"]
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols + ["face_top1", "face_score", "face_anchor"])
        for n, x in enumerate(samples):
            w.writerow([round(x[c], 3) if isinstance(x[c], float) else x[c] for c in cols]
                       + [A["fsid"][n] or "", round(A["fbest"][n], 3), A["anchors"].get(x["key"], "")])


# ---------------------------------------------------------------- report


def _bins_label(b, unit="") -> str:
    lo, hi = b
    if hi >= 1e8:
        return f"≥{lo:g}{unit}"
    return f"{lo:g}–{hi:g}{unit}"


def findings(S: list[dict], R: dict[str, dict]) -> list[str]:
    out = []
    for s in S:
        A = R[s["short"]]
        f, b, t = A["face"], A["body"], A["track"]
        lab = f"{s['date']} {s['short']}"
        g = f["recommended_gate"]
        gr = next((r for r in f["gates"] if r["iod"] == (g if g is not None else 16)), None)
        g0 = f["gates"][0]
        out.append(
            f"**{lab} 人脸**：{f['detected']:.0%} 的样本“检测到人脸”，两眼间距中位 {_f(f['iod'][1], '{:.0f}')} 像素，正脸（转头 <0.2）占 "
            f"{_f(f['frontal_share'], '{:.0%}')}；同一人 vs 不同人的区分度：不加门槛 AUC {_f(g0['auc'])}"
            + (f"，加门槛（两眼间距 ≥{gr['iod']}px、正脸、置信度 ≥0.7）后 AUC {_f(gr['auc'])}、1% 误认下认出 {_f(gr['tar_far1'], '{:.0%}')}，"
               f"但只有 {gr['share']:.0%} 的样本过门槛，{gr['track_coverage']:.0%} 的轨迹至少有一张。" if gr else "。")
            + (f"建议门槛：两眼间距 ≥{g}px。" if g is not None else
               "样本太少（每档门槛都不足 20 对同一人样本），无法判断门槛。" if f.get("gate_status") == "too_few" else
               "没有哪个门槛能让人脸可靠（AUC≥0.95 且 1% 误认下认出 ≥50%）。"))
        cl, al = b["clean"], b["all"]
        occ = [r for r in b["by_occ"] if r["auc"] is not None]
        out.append(f"**{lab} 身体特征**：全部样本 AUC {_f(al.get('auc'))}，无遮挡、未截断时 AUC {_f(cl.get('auc'))}；"
                   + "；".join(f"被挡 {_bins_label(r['bin'])} 时 {_f(r['auc'])}" for r in occ)
                   + f"。{_f(b['occ_share'], '{:.0%}')} 的样本被前面的人挡住 ≥20%。")
        ms = b["methods"]
        best = max(ms, key=lambda m: (ms[m]["acc_anchor"] or 0, ms[m]["stability"] or 0))
        out.append(f"**{lab} 注册库打分方法**：现用“取所有样本最高分”时，{ms['max']['hub_sid']} 占了 {_f(ms['max']['hub_share'], '{:.0%}')} 的第一名，"
                   f"轨迹内一致度 {_f(ms['max']['stability'], '{:.0%}')}"
                   + (f"，在人脸锚定的 {f['anchored_tracks']} 条轨迹上准确率 {_f(ms['max']['acc_anchor'], '{:.0%}')}" if ms['max']['acc_anchor'] is not None else "")
                   + f"；表现最好的是“{METHOD_NAMES[best]}”（一致度 {_f(ms[best]['stability'], '{:.0%}')}"
                   + (f"，锚定准确率 {_f(ms[best]['acc_anchor'], '{:.0%}')}" if ms[best]['acc_anchor'] is not None else "") + "）。"
                   + (f"系统当时给出的学号在锚定轨迹上的准确率 {_f(b['system_acc_anchor'], '{:.0%}')}。" if b["system_acc_anchor"] is not None else ""))
        ends = t["ends"]
        out.append(f"**{lab} 跟踪**：每分钟 {t['crossings_per_min']:.1f} 次两人交叉，其中可判断的有 {_f(t['swap_share'], '{:.0%}')} 疑似交叉后换人"
                   f"（每分钟 {t['swaps_per_min']:.1f} 次）；轨迹结束时 {_f(ends.get('与他人重叠时'), '{:.0%}')} 正与他人重叠、"
                   f"{_f(ends.get('出画'), '{:.0%}')} 出画；无遮挡下特征突变每分钟 {t['drift_per_min']:.1f} 次；系统换学号中 "
                   f"{_f(t['flips_near_crossing'], '{:.0%}')} 发生在交叉前后 1 秒内。")
    return out


METHOD_NAMES = {"max": "所有样本最高分（现用）", "top3": "前 3 高平均", "centroid": "样本均值", "centered": "去公共分量后均值",
                "csls": "去公共分量 + 去“万能”偏置"}


def suggestions(S: list[dict], R: dict[str, dict]) -> list[str]:
    out = []
    gates = [R[s["short"]]["face"]["recommended_gate"] for s in S]
    if any(g is not None for g in gates):
        g = max(x for x in gates if x is not None)
        out.append(f"人脸只在质量达标时参与匹配（两眼间距 ≥{g}px、正脸、检测置信度 ≥0.7、脸在身体框上部）。"
                   "现在 compute_alpha 收到的“人脸分”恒为 1.0，只要检测到脸就给满权重 0.20，低质量人脸在持续注入噪声。")
    elif all(R[s["short"]]["face"].get("gate_status") == "too_few" for s in S):
        out.append("人脸样本太少，无法判断质量门槛：加长评测时段（eval_suite --duration）或缩短取样间隔（--every 0.5）后重跑。")
    else:
        out.append("在现有画面下找不到让人脸可靠的质量门槛：要靠录制条件（近距离入口机位 / 更高分辨率）解决，"
                   "算法上应把人脸权重降为 0，除非质量达标。")
    occ = [R[s["short"]]["body"]["by_occ"] for s in S]
    clean = [r[0]["auc"] for r in occ if r[0]["auc"] is not None]
    heavy = [r[-2]["auc"] for r in occ if r[-2]["auc"] is not None]
    if clean and heavy and np.mean(heavy) < np.mean(clean) - 0.05:
        out.append("被前面的人挡住 ≥20% 时身体特征明显变差：遮挡帧不做新的注册库判定、不更新轨迹特征，沿用遮挡前的身份。")
    ms = [R[s["short"]]["body"]["methods"] for s in S]
    better = [m for m in ("top3", "centroid", "centered", "csls")
              if all((x[m]["stability"] or 0) > (x["max"]["stability"] or 0) + 0.03 for x in ms)]
    if better:
        out.append("注册库身体打分改为 " + " / ".join(METHOD_NAMES[m] for m in better)
                   + "：比现在的“取所有样本最高分”更稳定，“万能学号”占比也更低。")
    sw = [R[s["short"]]["track"]["swaps_per_min"] for s in S]
    if sw and max(sw) >= 0.5:
        out.append("交叉后换人较多：两人框重叠期间冻结身份，分开后用重叠前的外观特征重新配对（两条轨迹互换检查）。")
    return out


def build_report(out: Path, cfg: dict, S: list[dict], R: dict[str, dict], sheets: dict[str, dict]) -> None:
    es = _script("eval_suite")
    labs = [f"{s['date'][5:]} {s['short']}" for s in S]
    sec: list[tuple[str, str, str]] = []

    def table(head, rows):
        return ("<table><thead><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr></thead><tbody>"
                + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table>")

    def md(head, rows):
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join(re.sub(r"<[^>]+>", "", str(c)) for c in r) + " |" for r in rows])

    def img(name):
        return f'<figure><img src="sheets/{name}" loading="lazy"><figcaption>{name}</figcaption></figure>'

    F, G = findings(S, R), suggestions(S, R)
    sec.append(("结论", "<ul>" + "".join(f"<li>{es._md_inline(x)}</li>" for x in F) + "</ul>",
                "\n".join(f"- {x}" for x in F)))
    sec.append(("改进建议（按数据自动生成，需结合截图确认）", "<ol>" + "".join(f"<li>{html.escape(x)}</li>" for x in G) + "</ol>",
                "\n".join(f"{i}. {x}" for i, x in enumerate(G, 1))))

    # face
    body_h, body_m = "", ""
    for s, lab in zip(S, labs):
        f = R[s["short"]]["face"]
        head = ["两眼间距", "同一人对", "不同人对", "AUC", "1% 误认下认出", "同一人中位", "不同人 p99"]
        rows = [[_bins_label(r["bin"], "px"), r["n_pos"], r["n_neg"], _f(r["auc"], "{:.3f}"), _f(r["tar_far1"], "{:.0%}"),
                 _f(r["pos_p50"]), _f(r["neg_p99"])] for r in f["by_iod"]]
        head2 = ["门槛：两眼间距≥", "过门槛样本", "占比", "AUC", "1% 误认下认出", "注册库最高分中位", "≥0.55 占比",
                 "同轨迹人脸投票一致", "≥3 秒轨迹覆盖"]
        rows2 = [[f"{r['iod']}px", r["faces"], _f(r["share"], "{:.0%}"), _f(r["auc"], "{:.3f}"), _f(r["tar_far1"], "{:.0%}"),
                  _f(r["gallery_p50"]), _f(r["gallery_ge_055"], "{:.0%}"), _f(r["track_agree"], "{:.0%}"),
                  _f(r["track_coverage"], "{:.0%}")] for r in f["gates"]]
        info = (f"<p>样本 {f['n']}，检测到人脸 {f['detected']:.0%}，裁剪区内多于一张脸 {_f(f['multi_face'], '{:.0%}')}，"
                f"选中的脸不在身体框上部 {_f(f['outside_body'], '{:.0%}')}；两眼间距 p10/中位/p90 "
                f"{' / '.join(_f(v, '{:.0f}') for v in f['iod'])} 像素；转头程度中位 {_f(f['yaw'][1])}；检测置信度中位 {_f(f['det'][1])}。"
                f"门槛均含：正脸（|转头|≤0.35）、检测置信度 ≥0.7、脸在身体框上部。</p>")
        chart = es._svg_bars(f"{lab} 人脸区分度 AUC（按两眼间距）", [_bins_label(r["bin"], "px") for r in f["by_iod"]],
                             {"AUC": [r["auc"] for r in f["by_iod"]]}, "{:.2f}")
        imgs = "".join(img(sheets[s["short"]][k]) for k in ("faces_by_quality", "best_faces") if k in sheets[s["short"]])
        body_h += f"<h3>{lab}</h3>{info}{chart}{table(head, rows)}<h4>质量门槛</h4>{table(head2, rows2)}<div class='tl'>{imgs}</div>"
        body_m += f"### {lab}\n\n{re.sub(r'<[^>]+>', '', info)}\n\n{md(head, rows)}\n\n质量门槛\n\n{md(head2, rows2)}\n\n"
    sec.append(("人脸质量", body_h, body_m))

    # body
    body_h, body_m = "", ""
    for s, lab in zip(S, labs):
        b = R[s["short"]]["body"]
        head = ["被前面的人挡住", "同一人对", "不同人对", "AUC", "1% 误认下认出", "同一人中位", "不同人中位"]
        rows = [[_bins_label(r["bin"]), r["n_pos"], r["n_neg"], _f(r["auc"], "{:.3f}"), _f(r["tar_far1"], "{:.0%}"),
                 _f(r["pos_p50"]), _f(r["neg_p50"])] for r in b["by_occ"]]
        rows += [[f"人高 {_bins_label(r['bin'], 'px')}", r["n_pos"], r["n_neg"], _f(r["auc"], "{:.3f}"),
                  _f(r["tar_far1"], "{:.0%}"), _f(r["pos_p50"]), _f(r["neg_p50"])] for r in b["by_h"]]
        head2 = ["打分方法", "“万能学号”", "其占第一比例", "用到的学生数", "轨迹内一致度", "前两名几乎打平", "人脸锚定准确率",
                 "锚定准确率（无遮挡）"]
        rows2 = [[METHOD_NAMES[m], v["hub_sid"], _f(v["hub_share"], "{:.0%}"), v["distinct"], _f(v["stability"], "{:.0%}"),
                  _f(v["near_tie"], "{:.0%}"), _f(v["acc_anchor"], "{:.0%}") + f"（{v['n_anchor']}）",
                  _f(v["acc_anchor_clean"], "{:.0%}")] for m, v in b["methods"].items()]
        head3 = ["学生", "身体样本", "人脸样本", "身体样本互相似度", "人脸样本互相似度", "与本课所有人平均相似度", "被排第一的比例"]
        rows3 = [[r["sid"], r["n_body"], r["n_face"], _f(r["body_intra"]), _f(r["face_intra"]), _f(r["mean_sim"]),
                  _f(r["top1_share"], "{:.0%}")] for r in b["gallery"]]
        info = (f"<p>全部样本 AUC {_f(b['all'].get('auc'), '{:.3f}')}（同一人中位 {_f(b['all'].get('pos_p50'))} / 不同人中位 "
                f"{_f(b['all'].get('neg_p50'))}）；无遮挡、未截断 AUC {_f(b['clean'].get('auc'), '{:.3f}')}。"
                f"被挡 ≥20% 的样本 {_f(b['occ_share'], '{:.0%}')}，被画面边缘截断 {_f(b['trunc_share'], '{:.0%}')}；"
                f"人高 p10/中位/p90 {' / '.join(_f(v, '{:.0f}') for v in b['h'])} 像素。"
                f"系统当时给出的学号在人脸锚定轨迹上的准确率 {_f(b['system_acc_anchor'], '{:.0%}')}。</p>")
        chart = es._svg_bars(f"{lab} 身体区分度 AUC（按遮挡）", [_bins_label(r["bin"]) for r in b["by_occ"]],
                             {"AUC": [r["auc"] for r in b["by_occ"]]}, "{:.2f}")
        imgs = img(sheets[s["short"]]["gallery_hubs"]) if "gallery_hubs" in sheets[s["short"]] else ""
        body_h += (f"<h3>{lab}</h3>{info}{chart}{table(head, rows)}<h4>注册库打分方法对比</h4>{table(head2, rows2)}"
                   f"<h4>注册库体检（按被排第一的比例）</h4>{table(head3, rows3)}<div class='tl'>{imgs}</div>")
        body_m += (f"### {lab}\n\n{re.sub(r'<[^>]+>', '', info)}\n\n{md(head, rows)}\n\n注册库打分方法对比\n\n{md(head2, rows2)}"
                   f"\n\n注册库体检\n\n{md(head3, rows3)}\n\n")
    sec.append(("身体特征与注册库匹配质量", body_h, body_m))

    # tracking
    head = ["指标"] + labs
    T = [R[s["short"]]["track"] for s in S]
    rows = [["两人交叉 / 分钟"] + [_f(t["crossings_per_min"], "{:.1f}") for t in T],
            ["可判断的交叉中疑似换人"] + [_f(t["swap_share"], "{:.0%}") + f"（{t['swaps']}/{t['scored']}）" for t in T],
            ["疑似换人 / 分钟"] + [_f(t["swaps_per_min"], "{:.1f}") for t in T],
            ["轨迹结束时正与他人重叠"] + [_f(t["ends"].get("与他人重叠时"), "{:.0%}") for t in T],
            ["轨迹结束时出画"] + [_f(t["ends"].get("出画"), "{:.0%}") for t in T],
            ["轨迹结束：其他（漏检/姿态）"] + [_f(t["ends"].get("其他（漏检/姿态）"), "{:.0%}") for t in T],
            ["无遮挡下特征突变 / 分钟"] + [_f(t["drift_per_min"], "{:.1f}") for t in T],
            ["系统换学号发生在交叉前后 1 秒内"] + [_f(t["flips_near_crossing"], "{:.0%}") for t in T]]
    imgs = "".join(img(sheets[s["short"]]["swaps"]) for s in S if "swaps" in sheets[s["short"]])
    note = ("<p>交叉：同一机位两条轨迹的框重叠（IoU≥0.3）。疑似换人：重叠前 A、B 的外观与重叠后“互换”更像（差值 >0.10）。"
            "截图每组为 A 前 / A 后 / B 前 / B 后。</p>")
    sec.append(("课内跟踪质量", note + table(head, rows) + f"<div class='tl'>{imgs}</div>", md(head, rows)))

    css = """
:root{--bg:#fff;--fg:#1d1d1f;--mut:#666;--line:#ddd;--head:#f4f5f7}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#16181b;--fg:#e6e6e6;--mut:#9aa;--line:#333;--head:#202328}}
body{background:var(--bg);color:var(--fg);font:14px/1.6 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif;max-width:1100px;margin:0 auto;padding:16px}
table{border-collapse:collapse;margin:8px 0 16px;font-size:13px;display:block;overflow-x:auto}
th,td{border:1px solid var(--line);padding:4px 8px;text-align:left;white-space:nowrap}th{background:var(--head)}
figure{margin:8px 0}.tl figure{display:inline-block;margin:4px 8px 4px 0;vertical-align:top}img{max-width:100%;height:auto;border:1px solid var(--line)}
figcaption,.mut{color:var(--mut);font-size:12px}h2{border-bottom:1px solid var(--line);padding-bottom:4px;margin-top:32px}
"""
    title = f"人脸 / 身体特征 / 跟踪质量审计 · {cfg['name']}"
    meta = (f"<p class='mut'>生成于 {time.strftime('%Y-%m-%d %H:%M')} · 来源评测 {cfg['suite']} · 注册库 {cfg['gallery']} · "
            f"每 {cfg['every']:g} 秒取一帧</p>")
    page = (f"<!doctype html><html lang='zh'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>{html.escape(title)}</title><style>{css}</style></head><body><h1>{html.escape(title)}</h1>"
            f"{meta}" + "".join(f"<h2>{t}</h2>{h}" for t, h, _m in sec) + "</body></html>")
    (out / "report.html").write_text(page, encoding="utf-8")
    lines = [f"# {title}", "", re.sub(r"<[^>]+>", "", meta), ""]
    for t, _h, m in sec:
        lines += [f"## {t}", "", m, ""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main


def _models():
    from src.identity.embedders import create_body_embedder, try_load_insightface

    app = try_load_insightface()
    if app is None:
        print("[quality] 警告：InsightFace 不可用，跳过人脸部分", flush=True)
    return app, create_body_embedder()


def run(args: argparse.Namespace) -> Path:
    es, lt = _script("eval_suite"), _script("label_tracks")
    suite = es._suite_dir(args.suite)
    p = suite / "suite.json"
    if not p.is_file():
        sys.exit(f"找不到 {p}：先用 eval_suite.py run --name {args.suite} 跑过这些课")
    doc = json.loads(p.read_text(encoding="utf-8"))
    cfg = {"name": args.name or f"{args.suite}_quality", "suite": args.suite, "gallery": doc["config"]["gallery"],
           "every": args.every}
    out = _out(cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    sessions = [s for s in doc["sessions"] if any(s["id"].startswith(t) for t in args.sessions)]
    if not sessions:
        sys.exit(f"{args.suite} 里没有这些课：{args.sessions}")
    G = load_gallery(cfg["gallery"])
    models = None
    R, sheets = {}, {}
    for s in sessions:
        records = lt.load_records(es._diag_dir(s["run"]) / "tracks.jsonl")
        cache = out / f"samples_{s['short']}"
        if cache.with_suffix(".npz").is_file() and not args.force:
            samples = load_samples(cache)
            print(f"[quality] {s['date']} {s['short']}: 读取已提取的 {len(samples)} 个样本", flush=True)
        else:
            print(f"[quality] {s['date']} {s['short']}: 读取录像提取样本（{es._mmss(s['start'])} 起 {s['duration']:.0f} 秒）",
                  flush=True)
            models = models or _models()
            samples = extract(s, records, args.every, args.seek, models[0], models[1], out / "crops" / s["short"])
            save_samples(cache, samples)
        A = analyse_session(s, samples, records, G, args)
        sheets[s["short"]] = write_sheets(out, s, samples, A, cfg["gallery"])
        write_samples_csv(out / f"samples_{s['short']}.csv", samples, A)
        R[s["short"]] = A
    build_report(out, cfg, sessions, R, sheets)
    slim = {k: {kk: vv for kk, vv in v.items() if kk not in ("fsid", "fbest", "anchors")} for k, v in R.items()}
    for v in slim.values():
        v["track"] = {kk: vv for kk, vv in v["track"].items() if kk != "events"}
    (out / "summary.json").write_text(json.dumps(es._json_safe({"config": cfg, "sessions": sessions, "results": slim}),
                                                 ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[quality] 报告 → {out / 'report.html'}", flush=True)
    return out / "report.html"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--suite", required=True, help="eval_suite 的评测名（如 eval1），复用它的时段和诊断结果")
    ap.add_argument("--sessions", nargs="+", required=True, help="要审计的课（前 8 位），建议 1–2 堂")
    ap.add_argument("--name", default=None, help="输出目录名（默认 <suite>_quality）")
    ap.add_argument("--every", type=float, default=1.0, help="每条轨迹每隔几秒取一帧（默认 1）")
    ap.add_argument("--seek", choices=["auto", "decode", "msec"], default="auto",
                    help="定位方式：auto 先快速定位，与外观分组的样本核对不上再逐帧解码（默认）")
    ap.add_argument("--force", action="store_true", help="重新读录像提取样本（默认复用已提取的）")
    run(ap.parse_args())


if __name__ == "__main__":
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    main()
