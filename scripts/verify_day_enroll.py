#!/usr/bin/env python3
"""用录像验证“每节课快速注册 + 人脸跨课次关联”。

三个子命令：

  build    从一段录像建当天的注册库（与 run_live_ws.py enroll --video 同一套扫描/聚类/写库），
           可指定起点和时长；不写全局人脸库（data/identity/ 不变）。
    python scripts/verify_day_enroll.py build --session t1030_day --video <cam_02录像> \
        --start 35:00 --duration 300 [--expected-persons 16]

  link     只读比对：当天注册库的每个人，用全局人脸库同样的打分和阈值去匹配第一次课的注册库，
           看能不能认回第一次课的学号；同时给出跨课次的身体/衣着相似度做对照。
    python scripts/verify_day_enroll.py link --ref <第一次课id> --day t1030_day [--labels labels.csv]

  compare  并排比较几次 diag_identity 的 tracks.jsonl（例如 用第一次课库 vs 用当天库）。
    python scripts/verify_day_enroll.py compare data/outputs/diag/a/tracks.jsonl data/outputs/diag/b/tracks.jsonl

输出：build → data/enrollment/<session>/、data/outputs/live/<session>/enroll_preview/；
      link  → data/outputs/diag/<name>/link_report.md、link_sheets/、labels.csv。
"""

from __future__ import annotations

import argparse
import csv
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

TILE_W, TILE_H = 200, 300


def _parse_time(text: str | None) -> float:
    if not text:
        return 0.0
    v = 0.0
    for part in str(text).split(":"):
        v = v * 60 + float(part)
    return v


def _live_dir(session: str) -> Path:
    return DATA / "outputs" / "live" / session


# ---------------------------------------------------------------- build


def _disable_global_link() -> None:
    """write_enrollment_gallery always links to the global face registry; a test gallery must not."""
    import src.identity.global_registry as gr

    orig = gr.get_global_registry_config

    def _off() -> dict[str, Any]:
        return {**orig(), "enabled": False}

    gr.get_global_registry_config = _off


def cmd_build(args: argparse.Namespace) -> None:
    from src.streaming.live_identity import _finish_enrollment
    from src.identity.sequential_enroll import StreamingFrontalScan, live_scan_kwargs

    gal_dir = DATA / "enrollment" / args.session
    if gal_dir.exists() and any(gal_dir.iterdir()):
        sys.exit(f"{gal_dir} 已存在，换一个 --session 名（本工具不覆盖已有注册库）")
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        sys.exit(f"打不开录像：{args.video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not 0.0 < fps < 1000.0:
        fps = 25.0
    start = _parse_time(args.start)
    if start:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000.0)

    _disable_global_link()
    scan = StreamingFrontalScan(max_queue=32, **live_scan_kwargs())
    interval = 1.0 / max(float(args.sample_hz), 0.5)
    last_keep, idx = -1e9, 0
    t0 = time.time()
    try:
        while True:
            t = idx / fps
            if t >= args.duration or not cap.grab():
                break
            if t - last_keep >= interval:
                ok, fr = cap.retrieve()
                if ok and fr is not None:
                    scan.submit(idx, t, fr.copy())
                    last_keep = t
            idx += 1
    except BaseException:
        scan.close()
        raise
    finally:
        cap.release()
    print(f"[build] 读了 {t:.0f}s 录像（{scan.submitted} 帧），开始聚类写库…", flush=True)
    preview = _live_dir(args.session) / "enroll_preview"
    ids = _finish_enrollment(scan, args.session, args.expected_persons, preview)
    doc = {
        "session_id": args.session, "student_ids": ids, "source": "video",
        "video": str(Path(args.video).resolve()), "start_s": start, "duration_s": args.duration,
        "global_link": "disabled (verify_day_enroll build)",
    }
    _live_dir(args.session).mkdir(parents=True, exist_ok=True)
    (_live_dir(args.session) / "enrollment.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[build] {len(ids)} 人 → {gal_dir}  （{time.time() - t0:.0f}s）", flush=True)
    print(f"[build] 缩略图 → {preview}", flush=True)
    if not ids:
        print("[build] 一个人都没注册上：这段录像里没有人单独、正面、足够大地出现在画面中间。"
              "换一段（如课前集合）或换机位再试。", flush=True)


# ---------------------------------------------------------------- link


def _l2(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, np.float32).reshape(-1)
    return v / (float(np.linalg.norm(v)) + 1e-8)


def _body_centroid(embs: list[np.ndarray]) -> np.ndarray | None:
    if not embs:
        return None
    return _l2(np.mean([_l2(e) for e in embs], axis=0))


def _load(session: str) -> dict[str, dict]:
    from src.identity.enrollment import EnrollmentGallery

    g = EnrollmentGallery(session)
    out = {s: g.load_student(s) for s in g.list_students()}
    if not out:
        sys.exit(f"注册库为空：{DATA / 'enrollment' / session}")
    return out


def decide(scores: list[tuple[str, float]], thr: float, margin: float) -> tuple[str, str | None, float, float]:
    """Same rule as GlobalFaceRegistry.match_face: (decision, best_id, best, gap)."""
    if not scores:
        return "no_face", None, 0.0, 0.0
    best_id, best = scores[0]
    second = scores[1][1] if len(scores) > 1 else 0.0
    gap = best - second
    if best >= thr and gap >= margin:
        return "match", best_id, best, gap
    if best >= thr:
        return "ambiguous", best_id, best, gap
    return "new", best_id, best, gap


def link_rows(day: dict[str, dict], ref: dict[str, dict], cfg: dict[str, Any]) -> list[dict]:
    from src.identity.clothing_color import clothing_color_similarity, student_color_prototype
    from src.identity.global_registry import face_match_score

    cw = float(cfg.get("centroid_weight", 0.6))
    thr = float(cfg.get("face_match_threshold", 0.52))
    margin = float(cfg.get("ambiguity_margin", 0.05))
    ref_body = {s: _body_centroid(d["body"]) for s, d in ref.items()}
    ref_color = {s: student_color_prototype(d["color"]) for s, d in ref.items()}
    rows = []
    for sid, d in day.items():
        faces = list(d["face"])
        scores = sorted(
            ((r, face_match_score(faces, list(rd["face"]), centroid_weight=cw))
             for r, rd in ref.items() if faces and rd["face"]),
            key=lambda x: x[1], reverse=True,
        )
        decision, best_id, best, gap = decide(scores, thr, margin)
        b = _body_centroid(d["body"])
        body = {r: (float(b @ rb) if b is not None and rb is not None else None) for r, rb in ref_body.items()}
        c = student_color_prototype(d["color"])
        color = {r: (clothing_color_similarity(c, rc) if c is not None and rc is not None else None)
                 for r, rc in ref_color.items()}
        body_best = max((r for r in body if body[r] is not None), key=lambda r: body[r], default=None)
        rows.append({
            "day": sid, "n_face": len(faces), "n_body": len(d["body"]), "n_color": len(d["color"]),
            "decision": decision, "pred": best_id, "score": round(best, 4), "gap": round(gap, 4),
            "top3": [(r, round(s, 4)) for r, s in scores[:3]],
            "body_to_pred": None if best_id is None or body.get(best_id) is None else round(body[best_id], 4),
            "color_to_pred": None if best_id is None or color.get(best_id) is None else round(color[best_id], 4),
            "body_best": body_best, "body_best_sim": None if body_best is None else round(body[body_best], 4),
            "body": body, "color": color,
        })
    # Several day entries confidently linked to the same first-class student → conflict.
    taken = Counter(r["pred"] for r in rows if r["decision"] == "match")
    for r in rows:
        r["conflict"] = r["decision"] == "match" and taken[r["pred"]] > 1
    return rows


def _person_crop(path: Path) -> np.ndarray | None:
    """Enroll previews are full frames with the person in a green box; crop to that box."""
    img = cv2.imread(str(path)) if path.is_file() else None
    if img is None:
        return None
    box = _green_box(img)
    if box is None:
        return img
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int(0.15 * (x2 - x1)), int(0.08 * (y2 - y1))
    return img[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]


def _green_box(img: np.ndarray) -> tuple[int, int, int, int] | None:
    """The drawn box is a thin hollow rectangle; green clothing or the printed id is a filled blob."""
    h, w = img.shape[:2]
    b, g, r = cv2.split(img.astype(np.int16))
    mask = ((g > 200) & (r < 80) & (b < 80)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        if cw < 20 or ch < 40 or cw * ch > 0.9 * w * h:
            continue
        fill = float(mask[y:y + ch, x:x + cw].sum()) / (cw * ch)
        if fill > 0.25:  # filled → not the outline
            continue
        if best is None or cw * ch > best[2] * best[3]:
            best = (x, y, cw, ch)
    if best is None:
        return None
    x, y, cw, ch = best
    return x, y, x + cw, y + ch


def _tile(img: np.ndarray | None, label: str, sub: str = "") -> np.ndarray:
    tile = np.full((TILE_H + 40, TILE_W, 3), 40, np.uint8)
    if img is not None and img.size:
        s = min(TILE_W / img.shape[1], TILE_H / img.shape[0])
        im = cv2.resize(img, (max(1, int(img.shape[1] * s)), max(1, int(img.shape[0] * s))))
        y, x = (TILE_H - im.shape[0]) // 2, (TILE_W - im.shape[1]) // 2
        tile[y:y + im.shape[0], x:x + im.shape[1]] = im
    else:
        cv2.putText(tile, "no preview", (40, TILE_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (160, 160, 160), 1)
    cv2.putText(tile, label, (4, TILE_H + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    if sub:
        cv2.putText(tile, sub, (4, TILE_H + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return tile


def _sheet(row: dict, day_s: str, ref_s: str, out: Path) -> Path:
    tiles = [_tile(_person_crop(_live_dir(day_s) / "enroll_preview" / f"{row['day']}.jpg"),
                   f"DAY {row['day']}", row["decision"])]
    for r, s in row["top3"]:
        b = row["body"].get(r)
        tiles.append(_tile(_person_crop(_live_dir(ref_s) / "enroll_preview" / f"{r}.jpg"),
                           f"{r} face {s:.2f}", "" if b is None else f"body {b:.2f}"))
    sep = np.full((TILE_H + 40, 8, 3), 255, np.uint8)
    img = np.hstack([tiles[0], sep, *tiles[1:]]) if len(tiles) > 1 else tiles[0]
    path = out / f"{row['day']}.jpg"
    cv2.imwrite(str(path), img)
    return path


def score_labels(rows: list[dict], labels: dict[str, str]) -> dict[str, Any]:
    """labels: day id → first-class id, 'none' (not in first class) or 'bad'/'' (skip)."""
    res = Counter()
    detail = []
    for r in rows:
        truth = (labels.get(r["day"]) or "").strip()
        if not truth or truth.lower() == "bad":
            res["skipped"] += 1
            continue
        top3 = [x for x, _ in r["top3"]]
        if truth.lower() == "none":
            kind = "wrong_link" if r["decision"] == "match" else "correct_new"
        elif r["decision"] == "match":
            kind = "correct" if r["pred"] == truth else "wrong_link"
        else:
            kind = "missed_in_top1" if r["pred"] == truth else ("missed_in_top3" if truth in top3 else "missed")
        res[kind] += 1
        detail.append((r["day"], truth, r["decision"], r["pred"], kind))
    return {"counts": dict(res), "detail": detail}


def _fmt(v: Any) -> str:
    return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def cmd_link(args: argparse.Namespace) -> None:
    from src.identity.global_registry import get_global_registry_config

    cfg = get_global_registry_config()
    day, ref = _load(args.day), _load(args.ref)
    rows = link_rows(day, ref, cfg)
    name = args.name or f"link_{args.day}_{time.strftime('%m%d_%H%M%S')}"
    out = DATA / "outputs" / "diag" / name
    (out / "link_sheets").mkdir(parents=True, exist_ok=True)
    for r in rows:
        _sheet(r, args.day, args.ref, out / "link_sheets")

    labels_path = out / "labels.csv"
    if not labels_path.exists():
        with labels_path.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["day_id", "predicted", "decision", "face_score", "truth"])
            for r in rows:
                w.writerow([r["day"], r["pred"] or "", r["decision"], r["score"], ""])

    dec = Counter(r["decision"] for r in rows)
    lines = [
        f"# 跨课次关联验证：{args.day} → {args.ref}", "",
        f"当天注册 {len(day)} 人，第一次课注册 {len(ref)} 人。打分与全局人脸库相同："
        f"阈值 {cfg.get('face_match_threshold')}、领先差 {cfg.get('ambiguity_margin')}、"
        f"centroid_weight {cfg.get('centroid_weight')}（configs/cameras.yaml identity.global_registry）。", "",
        "| 结果 | 人数 | 含义 |", "|---|---|---|",
        f"| match | {dec['match']} | 达到阈值且领先第二名足够多，会关联到第一次课的学号 |",
        f"| ambiguous | {dec['ambiguous']} | 达到阈值但和第二名太接近，全局库会当新人处理 |",
        f"| new | {dec['new']} | 低于阈值，全局库会当新人处理 |",
        f"| no_face | {dec['no_face']} | 当天注册没采到人脸样本 |", "",
    ]
    conflicts = sorted({r["pred"] for r in rows if r["conflict"]})
    if conflicts:
        lines += [f"**冲突**：{', '.join(conflicts)} 被当天的多个人同时认领，至少有一个是错的。", ""]
    lines += [
        "| 当天 | 人脸样本 | 结果 | 认成 | 人脸分 | 领先 | 前 3 名 | 与认成者的身体相似度 | 衣着相似度 | 身体最像 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        top3 = ", ".join(f"{s} {v:.2f}" for s, v in r["top3"])
        lines.append(
            f"| {r['day']} | {r['n_face']} | {r['decision']}{' ⚠冲突' if r['conflict'] else ''} | {r['pred'] or '-'} "
            f"| {r['score']:.2f} | {r['gap']:.2f} | {top3} | {_fmt(r['body_to_pred'])} | {_fmt(r['color_to_pred'])} "
            f"| {r['body_best'] or '-'} {_fmt(r['body_best_sim'])} |")
    body_pred = [r["body_to_pred"] for r in rows if r["decision"] == "match" and r["body_to_pred"] is not None]
    if body_pred:
        lines += ["", f"人脸认定为同一人的 {len(body_pred)} 对，跨课次身体相似度中位 {np.median(body_pred):.2f}"
                  "（同一天通常 0.75 以上；明显偏低说明换了衣服，身体特征不能跨课次用）。"]

    if args.labels:
        labels = {}
        with open(args.labels, encoding="utf-8-sig") as f:
            for rec in csv.DictReader(f):
                labels[rec["day_id"].strip()] = rec.get("truth") or ""
        sc = score_labels(rows, labels)
        c = sc["counts"]
        judged = sum(v for k, v in c.items() if k != "skipped")
        lines += ["", "## 对照人工标注", "",
                  f"已标注 {judged} 人（跳过 {c.get('skipped', 0)}）：",
                  f"- 正确关联 {c.get('correct', 0)}，**错误关联 {c.get('wrong_link', 0)}**（会把两个人并成一个长期编号）",
                  f"- 漏关联 {c.get('missed_in_top1', 0) + c.get('missed_in_top3', 0) + c.get('missed', 0)}"
                  f"（其中第一名就是对的 {c.get('missed_in_top1', 0)}、在前 3 名 {c.get('missed_in_top3', 0)}）"
                  "：会被当成新学生，需要老师手工合并",
                  f"- 第一次课没来、正确判为新人 {c.get('correct_new', 0)}", "",
                  "| 当天 | 真实 | 结果 | 认成 | 判定 |", "|---|---|---|---|---|"]
        lines += [f"| {d} | {t} | {dc} | {p or '-'} | {k} |" for d, t, dc, p, k in sc["detail"]]
    else:
        lines += ["", "## 下一步：人工标注", "",
                  f"打开 link_sheets/：每张图第一格是当天注册的人，后面是人脸最像的第一次课 3 个学生。",
                  f"在 {labels_path.name} 的 truth 列填真实对应的第一次课学号；第一次课没有这个人填 none；"
                  "当天这一格本身就混了多个人或拍不清填 bad。填完加 --labels 再跑一次 link。"]
    (out / "link_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "link.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k not in ("body", "color")} for r in rows],
        ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\n[link] 报告 → {out / 'link_report.md'}\n[link] 截图 → {out / 'link_sheets'}\n[link] 标注表 → {labels_path}")


# ---------------------------------------------------------------- compare


def tracks_metrics(src: Path | list[dict]) -> dict[str, float | int | None]:
    """Identity metrics of a diag run: the tracks.jsonl path, or its records already loaded."""
    rows = src if isinstance(src, list) else [json.loads(line) for line in src.open(encoding="utf-8") if line.strip()]
    if not rows:
        return {}

    def pct(a: list[float], q: float) -> float | None:
        a = [x for x in a if x is not None]
        return float(np.percentile(a, q)) if a else None

    def share(a: list[bool]) -> float | None:
        return float(np.mean(a)) if a else None

    cand = [r["candidates"] for r in rows if r.get("candidates")]
    top1_body = [c[0]["body"] for c in cand if c[0].get("body") is not None]
    top1_face = [c[0]["face"] for c in cand if c[0].get("face") is not None]
    gaps = [c[0]["score"] - c[1]["score"] for c in cand if len(c) > 1]
    body_margin = []
    color_spread = []
    for c in cand:
        bs = sorted((x.get("body") or 0.0 for x in c), reverse=True)
        if len(bs) >= 2:
            body_margin.append(bs[0] - bs[1])
        cs = [x.get("color") for x in c]
        if len(cs) >= 2 and all(v is not None for v in cs):
            color_spread.append(max(cs) - min(cs))
    ident = [r for r in rows if r.get("student_id")]
    conf = Counter(r.get("confidence") for r in ident)
    fresh = [r for r in ident if r.get("confidence") in ("high", "medium") and len(r.get("candidates") or []) >= 2]
    life: dict[tuple, list[float]] = defaultdict(list)
    for r in rows:
        life[(r["cam"], r["track_id"])].append(float(r["t"]))
    ts = [float(r["t"]) for r in rows]
    minutes = max((max(ts) - min(ts)) / 60.0, 1e-6)
    top1 = Counter(c[0]["sid"] for c in cand)
    hub_sid, hub_n = top1.most_common(1)[0] if top1 else (None, 0)
    return {
        "records": len(rows),
        "identified": share([bool(r.get("student_id")) for r in rows]),
        "top1_body_p50": pct(top1_body, 50),
        "top1_body_ge_0.72": share([b >= 0.72 for b in top1_body]),
        "top1_face_p90": pct(top1_face, 90),
        "top1_face_ge_0.45": share([f >= 0.45 for f in top1_face]),
        "near_tie_lt_0.03": share([g < 0.03 for g in gaps]),
        "high": conf["high"] / len(ident) if ident else None,
        "medium": conf["medium"] / len(ident) if ident else None,
        "sticky": conf["sticky"] / len(ident) if ident else None,
        "assigned_eq_top1": share([r["student_id"] == r["candidates"][0]["sid"] for r in ident if r.get("candidates")]),
        "fresh_eq_body_best": share([
            max(r["candidates"], key=lambda c: c.get("body") or 0.0)["sid"] == r["student_id"] for r in fresh]),
        "top3_body_margin_p50": pct(body_margin, 50),
        "top3_color_spread_p50": pct(color_spread, 50),
        "hub_top1_share": hub_n / len(cand) if cand else None,
        "hub_sid": hub_sid,
        "tracks": len(life),
        "tracks_per_min": len(life) / minutes,
        "track_life_p50_s": pct([max(v) - min(v) for v in life.values()], 50),
    }


COMPARE_ROWS = [
    ("records", "记录数（帧×轨迹）", "{:.0f}"),
    ("identified", "有学号的比例", "{:.0%}"),
    ("top1_body_p50", "最像者身体相似度 中位", "{:.2f}"),
    ("top1_body_ge_0.72", "最像者身体 ≥0.72", "{:.0%}"),
    ("top1_face_p90", "最像者人脸相似度 p90", "{:.2f}"),
    ("top1_face_ge_0.45", "最像者人脸 ≥0.45", "{:.1%}"),
    ("near_tie_lt_0.03", "前两名差 <0.03（几乎打平）", "{:.0%}"),
    ("high", "识别中 high", "{:.1%}"),
    ("medium", "识别中 medium", "{:.0%}"),
    ("sticky", "识别中 sticky（沿用）", "{:.0%}"),
    ("assigned_eq_top1", "学号 = 当前最像者", "{:.0%}"),
    ("fresh_eq_body_best", "新判定 = 身体最像者", "{:.0%}"),
    ("top3_body_margin_p50", "前三名身体差距 中位", "{:.3f}"),
    ("top3_color_spread_p50", "前三名颜色差距 中位", "{:.3f}"),
    ("hub_top1_share", "最常被当成最像的学号占比", "{:.0%}"),
    ("hub_sid", "  ↳ 是谁", "{}"),
    ("tracks", "轨迹数", "{:.0f}"),
    ("tracks_per_min", "每分钟新轨迹", "{:.1f}"),
    ("track_life_p50_s", "轨迹寿命 中位（秒）", "{:.1f}"),
]


def compare_table(paths: list[Path], names: list[str]) -> str:
    ms = [tracks_metrics(p) for p in paths]
    lines = ["| 指标 | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for key, label, fmt in COMPARE_ROWS:
        cells = []
        for m in ms:
            v = m.get(key)
            cells.append("-" if v is None else fmt.format(v))
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def cmd_compare(args: argparse.Namespace) -> None:
    paths = [Path(p) for p in args.tracks]
    for p in paths:
        if not p.is_file():
            sys.exit(f"找不到 {p}")
    names = [p.parent.name or p.stem for p in paths]
    table = compare_table(paths, names)
    print(table)
    if args.out:
        Path(args.out).write_text(table + "\n", encoding="utf-8")
        print(f"\n→ {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="从一段录像建当天注册库（不写全局人脸库）")
    b.add_argument("--session", required=True, help="新的测试注册库名，如 t1030_day")
    b.add_argument("--video", required=True, help="注册机位（默认 cam_02）的录像")
    b.add_argument("--start", default=None, help="起点，如 35:00")
    b.add_argument("--duration", type=float, default=300.0, help="处理多少秒（默认 300）")
    b.add_argument("--expected-persons", type=int, default=None)
    b.add_argument("--sample-hz", type=float, default=8.0)
    k = sub.add_parser("link", help="当天注册库 → 第一次课注册库 的人脸关联（只读）")
    k.add_argument("--ref", required=True, help="第一次课的注册库（课程 id）")
    k.add_argument("--day", required=True, help="当天的注册库")
    k.add_argument("--labels", default=None, help="填好 truth 列的 labels.csv")
    k.add_argument("--name", default=None, help="输出目录名（默认 link_<day>_<时间>）")
    c = sub.add_parser("compare", help="并排比较多个 diag tracks.jsonl")
    c.add_argument("tracks", nargs="+")
    c.add_argument("--out", default=None, help="把表格另存为 markdown")
    args = ap.parse_args()
    {"build": cmd_build, "link": cmd_link, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    main()
