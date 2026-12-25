"""Add the teacher to a gallery from person cards of a review page (``review.py add-staff``).

The card's pieces say where the person was (camera, track, time). Their frames are read
back from the recordings at full resolution and enrolled with the same face / body /
clothing-colour embedders as enrollment, into a new ``staff_NN`` entry marked as staff.

The entry is made like a student's: about as many samples, from the enrollment camera,
and only of the teacher. A card is not always one person (the track jumps to someone
next to the teacher), so frames where another person's box covers the teacher are not
used, three times more frames than needed are read, and the share least alike (body
embedding) is dropped before the samples are taken.
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

import src.config as config
from src.review.build import default_name, diag_dir, lesson_info, review_root, sample_even
from src.review.store import read_poses

ENROLL_CAM = "cam_03"  # the enrollment camera: students' samples come from there
MARGIN = 0.3  # crop margin around the person box (share of box size)
CROWD_MAX = 0.05  # a sample frame: at most this share of the person's box under another person's box
READ_PER_SAMPLE = 3  # frames read per sample wanted
KEEP_SHARE = 0.6  # of the frames read, the share most alike that is kept (the rest may be someone else)


def card_pieces(cards_doc: dict[str, Any], card_ids: list[str]) -> list[dict[str, Any]]:
    """The pieces of the given cards (ids as the page shows them: P07, P01-a…), in time order."""
    nodes = cards_doc.get("nodes") or {}
    missing = [c for c in card_ids if c not in nodes]
    if missing:
        raise SystemExit(f"复核页上没有卡片 {', '.join(missing)}（共 {len(nodes)} 张，编号形如 P07、P01-a）")
    rows = cards_doc.get("pieces") or []
    idx = sorted({int(i) for c in card_ids for i in nodes[c].get("pieces") or []})
    return sorted((dict(rows[i], idx=i) for i in idx), key=lambda r: (r["t0"], r["cam"]))


def covered(box: list[float], others: list[list[float]]) -> float:
    """Largest share of ``box`` that one of ``others`` covers."""
    x1, y1, x2, y2 = map(float, box)
    area = max(1e-6, (x2 - x1) * (y2 - y1))
    best = 0.0
    for o in others:
        iw = min(x2, float(o[2])) - max(x1, float(o[0]))
        ih = min(y2, float(o[3])) - max(y1, float(o[1]))
        if iw > 0 and ih > 0:
            best = max(best, iw * ih / area)
    return best


def locate(poses_path: Path, pieces: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """For each piece, the saved pose frame nearest its middle where its track is seen and
    no other person's box covers more than CROWD_MAX of it: {cam, frame, t, bbox,
    keypoints, idx}. Pieces without such a frame are left out."""
    by_cam: dict[str, list[dict[str, Any]]] = {}
    for p in pieces:
        by_cam.setdefault(p["cam"], []).append(p)
    best: dict[int, tuple[float, dict[str, Any]]] = {}
    for fr in read_poses(poses_path, cams=set(by_cam)):
        t = fr["t"]
        for p in by_cam[fr["cam"]]:
            if not p["t0"] - 1e-6 <= t <= p["t1"] + 1e-6:
                continue
            hit = next((q for q in fr["persons"] if q.get("track_id") == p["track_id"] and q.get("bbox")), None)
            if hit is None:
                continue
            others = [q["bbox"] for q in fr["persons"] if q is not hit and q.get("bbox")]
            if covered(hit["bbox"], others) > CROWD_MAX:
                continue
            d = abs(t - (p["t0"] + p["t1"]) / 2.0)
            if p["idx"] not in best or d < best[p["idx"]][0]:
                best[p["idx"]] = (d, {"cam": fr["cam"], "frame": fr["frame"], "t": t, "bbox": hit["bbox"],
                                      "keypoints": hit.get("keypoints"), "idx": p["idx"]})
    return sorted((v for _, v in best.values()), key=lambda s: (s["t"], s["cam"]))


def pick_frames(located: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    """At most n located frames spread over the class: from the enrollment camera, where
    the students were enrolled, and only when it has too few from the other cameras."""
    own = [s for s in located if s["cam"] == ENROLL_CAM]
    other = [s for s in located if s["cam"] != ENROLL_CAM]
    take = lambda items, k: sample_even(items, k) if k > 0 else []  # noqa: E731  (sample_even(x, 0) = all)
    chosen = take(own, n)
    chosen += take(other, n - len(chosen))
    return sorted(chosen, key=lambda s: (s["t"], s["cam"]))


def most_alike(embs: list[np.ndarray], keep: int) -> list[int]:
    """Indices of the ``keep`` embeddings nearest the medoid (the one most like all the
    others), nearest first. The teacher is most of the frames, so the medoid is the teacher."""
    if not embs:
        return []
    m = np.stack([np.asarray(e, np.float64).reshape(-1) for e in embs])
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-8
    sim = m @ m.T
    medoid = int(np.argmax(sim.sum(axis=1)))
    order = sorted(range(len(embs)), key=lambda i: (-sim[medoid, i], i))
    return order[:max(1, min(keep, len(embs)))]


def _crop(frame: np.ndarray, s: dict[str, Any]) -> dict[str, Any]:
    """Person crop with a margin; box and keypoints moved into crop coordinates."""
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = map(float, s["bbox"])
    mx, my = (x2 - x1) * MARGIN, (y2 - y1) * MARGIN
    cx1, cy1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    cx2, cy2 = int(min(w, x2 + mx)), int(min(h, y2 + my))
    kp = s.get("keypoints")
    if kp is not None:
        kp = np.array(kp, dtype=np.float32, copy=True)
        kp[:, 0] -= cx1
        kp[:, 1] -= cy1
    return {**s, "img": frame[cy1:cy2, cx1:cx2].copy(),
            "box": [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1], "kp": kp}


def read_crops(video: str, samples: list[dict[str, Any]], log: Callable[[str], None]) -> list[dict[str, Any]]:
    """Decode one recording from its first frame (as the diagnosis did: frame number =
    frames read, exact even when the file's index is broken) and crop the sampled frames."""
    want: dict[int, list[dict[str, Any]]] = {}
    for s in samples:
        want.setdefault(int(s["frame"]), []).append(s)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"打不开录像 {video}")
    out: list[dict[str, Any]] = []
    j, last = 0, max(want)
    t_note = time.time()
    try:
        while j <= last:
            if j not in want:
                if not cap.grab():
                    break
            else:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                out += [_crop(frame, s) for s in want[j]]
            j += 1
            if time.time() - t_note > 30:
                t_note = time.time()
                log(f"{Path(video).name}：读到第 {j}/{last} 帧")
    finally:
        cap.release()
    if j <= last:
        log(f"{Path(video).name} 只读到第 {j} 帧，后面的样本跳过")
    return out


def _next_staff_id(root: Path) -> str:
    n = 1
    while (root / f"staff_{n:02d}").exists():
        n += 1
    return f"staff_{n:02d}"


def _sheet(crops: list[dict[str, Any]], dropped: list[dict[str, Any]], path: Path,
           cell=(96, 192), cols=10) -> None:
    """The samples on one image, to check that every one of them is the teacher; then,
    framed in red, the frames that were read but dropped as least alike."""
    cw, ch = cell
    cells = [(c, False) for c in crops] + [(c, True) for c in dropped]
    rows = max(1, math.ceil(len(crops) / cols)) + (math.ceil(len(dropped) / cols) if dropped else 0)
    sheet = np.full((rows * (ch + 18), cols * cw, 3), 255, np.uint8)
    n_rows_kept = max(1, math.ceil(len(crops) / cols))
    for i, (c, gone) in enumerate(cells):
        k = i if not gone else n_rows_kept * cols + (i - len(crops))
        img = c["img"]
        scale = min(cw / img.shape[1], ch / img.shape[0])
        small = cv2.resize(img, (max(1, int(img.shape[1] * scale)), max(1, int(img.shape[0] * scale))))
        y, x = (k // cols) * (ch + 18), (k % cols) * cw
        sheet[y:y + small.shape[0], x:x + small.shape[1]] = small
        ink = (40, 40, 220) if gone else (60, 60, 60)
        if gone:
            cv2.rectangle(sheet, (x + 1, y + 1), (x + small.shape[1] - 2, y + small.shape[0] - 2), ink, 2)
        cv2.putText(sheet, f"{'x ' if gone else ''}{c['cam'][-2:]} {int(c['t'] // 60)}:{c['t'] % 60:04.1f}",
                    (x + 2, y + ch + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, ink, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), sheet)


def add_staff_from_cards(run: str, card_ids: list[str], *, name: str | None = None, gallery: str | None = None,
                         samples: int = 8, log: Callable[[str], None] = print) -> str:
    """Enroll the person of ``card_ids`` (review page of diagnosis ``run``) into ``gallery``
    (default: the diagnosis's) as a new staff entry. Returns its id."""
    from src.identity.enrollment import EnrollmentGallery, read_staff_ids, staff_enrollment_doc, write_staff_ids

    ddir = diag_dir(run)
    meta_p = ddir / "run.json"
    if not meta_p.is_file():
        raise SystemExit(f"找不到 {meta_p}")
    run_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    out = review_root() / (name or default_name(lesson_info(run_meta, run)))
    cards_p = out / "cards.json"
    if not cards_p.is_file():
        raise SystemExit(f"找不到 {cards_p}：先用 review.py build --diag {run} 生成复核页")
    try:
        built = json.loads((out / "build.json").read_text(encoding="utf-8")).get("diag")
    except (OSError, ValueError):
        built = None
    if built and built != run:  # the card numbers belong to the run the page was last built from
        raise SystemExit(f"复核页 {out.name} 现在是 {built} 的，卡片编号也是它的：用 --diag {built}")
    poses = ddir / "poses.jsonl.gz"
    if not poses.is_file():
        raise SystemExit(f"找不到 {poses}（诊断时要加 --save-poses）")
    gallery = gallery or run_meta.get("gallery")
    if not gallery:
        raise SystemExit("run.json 里没有注册库，用 --gallery 指定")
    g = EnrollmentGallery(str(gallery))
    if not g.root.is_dir():
        raise SystemExit(f"注册库不存在：{g.root}")
    try:
        staff = read_staff_ids(g.root)
    except ValueError as exc:
        raise SystemExit(f"教师标记文件读不了：{exc}") from exc
    files = run_meta.get("files") or {}

    pieces = [p for p in card_pieces(json.loads(cards_p.read_text(encoding="utf-8")), card_ids) if files.get(p["cam"])]
    if not pieces:
        raise SystemExit("这些卡片没有可用的小段（或 run.json 里没有对应机位的录像）")
    located = locate(poses, pieces)
    if not located:
        raise SystemExit("这些卡片上找不到没被别人挡住的画面，换卡片")
    want = pick_frames(located, samples * READ_PER_SAMPLE)
    by_cam: dict[str, list[dict[str, Any]]] = {}
    for s in want:
        by_cam.setdefault(s["cam"], []).append(s)
    log(f"卡片 {', '.join(card_ids)}：{len(pieces)} 个小段，{len(located)} 个没被挡住，读 {len(want)} 帧（"
        + "，".join(f"{c} {len(v)}" for c, v in sorted(by_cam.items())) + "），从头读录像…")
    with ThreadPoolExecutor(max_workers=max(1, len(by_cam))) as ex:  # decoding runs outside the GIL
        parts = list(ex.map(lambda kv: read_crops(files[kv[0]], kv[1], log), sorted(by_cam.items())))
    read = sorted((c for part in parts for c in part), key=lambda c: c["t"])
    if not read:
        raise SystemExit("一个样本也没读到")

    from src.identity.perception import _estimate_face_bbox

    embs = [g.body_embedder.embed(c["img"], c["box"]) for c in read]
    kept = set(most_alike(embs, math.ceil(KEEP_SHARE * len(read))))
    dropped = [c for i, c in enumerate(read) if i not in kept]
    crops = sample_even([c for i, c in enumerate(read) if i in kept], samples)

    new = _next_staff_id(g.root)
    faces = 0
    for c in crops:  # the embedders run here, on one thread
        faces += bool(g.add_face_sample(new, c["img"], _estimate_face_bbox(c["box"], c["img"].shape)))
        g.add_body_sample(new, c["img"], c["box"])
        g.add_clothing_color_sample(new, c["img"], c["box"], keypoints=c["kp"])
    g.save_meta(new, new, {"enroll_mode": "review_card", "diag": run, "cards": list(card_ids),
                           "lesson_date": lesson_info(run_meta, run)["date"],
                           "n_samples": len(crops), "n_faces": faces, "n_read": len(read),
                           "n_dropped": len(dropped)})
    write_staff_ids(g.root, set(staff) | {new})

    live = config.DATA / "outputs" / "live" / str(gallery)
    best = max(crops, key=lambda c: (c["cam"] == ENROLL_CAM, c["img"].shape[0] * c["img"].shape[1]))
    (live / "enroll_preview").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(live / "enroll_preview" / f"{new}.jpg"), best["img"])
    doc_p = live / "enrollment.json"
    if doc_p.is_file():  # the binding page lists the teacher, marked
        doc = staff_enrollment_doc(json.loads(doc_p.read_text(encoding="utf-8")), g.root, set(staff) | {new})
        doc_p.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    sheet = out / f"{new}_samples.jpg"
    _sheet(crops, dropped, sheet)
    log(f"读到 {len(read)} 帧，最不像的 {len(dropped)} 帧不用（图上红框）")
    log(f"{new} → {g.root / new}：{len(crops)} 个样本，其中 {faces} 个有人脸；已标为教师")
    log(f"请打开 {sheet} 确认红框以外每一张都是教师；有别人时：python gallery_edit.py delete {gallery} {new}，换卡片重来")
    return new
