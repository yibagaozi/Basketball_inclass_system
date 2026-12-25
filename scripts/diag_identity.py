#!/usr/bin/env python3
"""身份诊断：用本地录像逐帧跑与直播相同的检测 / 特征 / 跟踪 / 注册库匹配，看清“谁被认成了谁”。

  python scripts/diag_identity.py --gallery-session <注册库课程id> --name exp_b \
      --cam_01 <录像> --cam_02 <录像> --cam_03 <录像> [--start 40:00] [--duration 300] [--stride 1]

输出在 data/outputs/diag/<name>/：
  report.md          汇总：各机位识别率、每个学号被几条轨迹（几个人）占用过、学号交接、
                     轨迹被换过几个学号、最常互相认混的学号对、从未出现的学生
  sheets/<学号>.jpg  截图墙：第一格是注册缩略图，其余是被认成这个学号的人（机位/轨迹号/时间）。
                     同一张墙里出现不同的人 = 多人被认成了同一个学号
  cam_0X.mp4         带框标注视频：学号、置信度、人脸/身体相似度、第二候选（--no-video 关闭）
  tracks.jsonl       每帧每条轨迹的明细（含前 3 名候选的人脸/身体/衣着相似度）
  poses.jsonl.gz     （--save-poses）每帧的姿态与身份，即直播推进环形缓冲的内容，供离线复现动作识别
  pieces.npz, pieces/（--save-pieces）每条轨迹按 ≤3 秒切段，每段一张截图 + 身体特征，供课后人物绑定

与直播的差别：默认不跑 RTMW 姿态（身份判断不用它；--save-poses 时按 live.yaml 跑，与直播一致），
不推送 edge；--stride N 每 N 帧处理一帧（N>1 时轨迹关联与直播不同，默认 1 与直播一致）。
解码在每个机位各一个线程里提前进行（--no-prefetch 关闭），与显卡推理重叠。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import DATA  # noqa: E402
from src.streaming.clock import CAMS  # noqa: E402

POSE_CAMS = tuple(c for c in CAMS if c != "cam_04")
CROP_W, CROP_H = 96, 192
MAX_CROPS_PER_STUDENT = 40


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


def _color_for(key: str | None) -> tuple[int, int, int]:
    if not key:
        return (150, 150, 150)
    h = zlib.crc32(key.encode()) & 0xFFFFFF
    return (64 + (h & 0xBF), 64 + ((h >> 8) & 0xBF), 64 + ((h >> 16) & 0xBF))


def candidates(tracker: Any, track: Any, k: int = 3) -> list[dict[str, Any]]:
    """Top-k gallery candidates for a track's current features (approximate ranking:
    0.8·body + 0.2·face, then blended 45/55 with clothing colour when available)."""
    try:
        prior = tracker._ensure_color_prior()
        index = tracker._gallery_index(prior)
        stats = index.stats(track.face_emb, track.body_emb, track.color_desc, track.color_desc is not None)
    except Exception:
        return []
    out = []
    for sid, has_f, fs, has_b, bs, cs, _shoe in stats:
        if not has_f and not has_b:
            continue
        app = 0.8 * bs + 0.2 * fs if has_f else bs
        score = 0.45 * app + 0.55 * cs if cs is not None else app
        out.append({"sid": sid, "score": round(float(score), 4), "face": round(float(fs), 3) if has_f else None,
                    "body": round(float(bs), 3) if has_b else None,
                    "color": None if cs is None else round(float(cs), 3)})
    out.sort(key=lambda c: -c["score"])
    return out[:k]


class Diagnosis:
    """Collects per-frame track records, crops, and annotated frames; writes the report."""

    def __init__(self, out_dir: Path, gallery_session: str, names: dict[str, str], *,
                 video_width: int = 1280, fps: float = 15.0, write_video: bool = True):
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "sheets").mkdir(exist_ok=True)
        self.gallery_session = gallery_session
        self.names = names
        self.video_width = int(video_width)
        self.fps = float(fps)
        self.write_video = write_video
        self._writers: dict[str, cv2.VideoWriter] = {}
        self._jsonl = (self.out / "tracks.jsonl").open("w", encoding="utf-8")
        self.frames: Counter = Counter()
        self.persons: Counter = Counter()
        self.conf: dict[str, Counter] = defaultdict(Counter)
        self.sid_frames: Counter = Counter()
        self.sid_tracks: dict[str, set] = defaultdict(set)  # sid -> {(cam, track_id)}
        self.track_sids: dict[tuple, list[str | None]] = defaultdict(list)  # (cam, tid) -> sid per frame
        self.holder: dict[tuple, int] = {}  # (cam, sid) -> track_id last holding it
        self.handoffs: Counter = Counter()  # sid -> times it moved to another visible person
        self.switch_pairs: Counter = Counter()  # (from, to) on the same track
        self.ambiguous = 0
        self.identified = 0
        self.crops: dict[str, dict[tuple, list]] = defaultdict(dict)

    # ---- per frame ----
    def add_frame(self, cam: str, t_sec: float, bgr: np.ndarray, tracks: list[dict[str, Any]]) -> None:
        self.frames[cam] += 1
        self.persons[cam] += len(tracks)
        visible = {r["track_id"] for r in tracks}
        for r in tracks:
            sid, conf = r["student_id"], r["confidence"] if r["student_id"] else "none"
            key = (cam, r["track_id"])
            self.conf[cam][conf] += 1
            hist = self.track_sids[key]
            if hist and hist[-1] and sid and hist[-1] != sid:
                self.switch_pairs[(hist[-1], sid)] += 1
            hist.append(sid)
            if sid:
                self.identified += 1
                self.sid_frames[sid] += 1
                self.sid_tracks[sid].add(key)
                prev = self.holder.get((cam, sid))
                if prev is not None and prev != r["track_id"] and prev in visible:
                    self.handoffs[sid] += 1  # the previous holder is still in view: two people
                self.holder[(cam, sid)] = r["track_id"]
                c = r["candidates"]
                if len(c) >= 2 and c[0]["score"] - c[1]["score"] < 0.03:
                    self.ambiguous += 1
                self._keep_crop(sid, key, t_sec, bgr, r["bbox"])
            self._jsonl.write(json.dumps({"cam": cam, "t": round(t_sec, 2), **r}, ensure_ascii=False) + "\n")
        if self.write_video:
            self._draw(cam, t_sec, bgr, tracks)

    def _keep_crop(self, sid: str, key: tuple, t_sec: float, bgr: np.ndarray, bbox: list[float]) -> None:
        per = self.crops[sid]
        lst = per.get(key)
        if lst is None:
            if sum(len(v) for v in per.values()) >= MAX_CROPS_PER_STUDENT:
                return
            lst = per[key] = []
        # first sighting of this person-track, then one more after ≥5 s
        if lst and (len(lst) >= 2 or t_sec - lst[-1][0] < 5.0):
            return
        h, w = bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        crop = cv2.resize(bgr[y1:y2, x1:x2], (CROP_W, CROP_H))
        lst.append((t_sec, key[0], key[1], crop))

    def _draw(self, cam: str, t_sec: float, bgr: np.ndarray, tracks: list[dict[str, Any]]) -> None:
        h, w = bgr.shape[:2]
        scale = self.video_width / float(w) if w > self.video_width else 1.0
        img = cv2.resize(bgr, (int(w * scale), int(h * scale))) if scale != 1.0 else bgr.copy()
        for r in tracks:
            x1, y1, x2, y2 = [int(v * scale) for v in r["bbox"]]
            col = _color_for(r["student_id"])
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            sid = r["student_id"] or "?"
            l1 = f"{sid} {r['confidence'] or ''} #{r['track_id']}"
            l2 = f"f{r['face_sim']:.2f} b{r['body_sim']:.2f} c{r['cost']:.2f}"
            c = r["candidates"]
            if len(c) >= 2:
                l2 += f" 2nd {c[1]['sid']}"
            for i, text in enumerate((l1, l2)):
                y = max(12, y1 - 6 - 14 * (1 - i))
                cv2.putText(img, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, text, (x1, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)
        cv2.putText(img, f"{cam}  {_mmss(t_sec)}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        wr = self._writers.get(cam)
        if wr is None:
            wr = cv2.VideoWriter(str(self.out / f"{cam}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 self.fps, (img.shape[1], img.shape[0]))
            self._writers[cam] = wr
        wr.write(img)

    # ---- outputs ----
    def _sheet(self, sid: str) -> Path | None:
        items = [c for lst in self.crops.get(sid, {}).values() for c in lst]
        if not items:
            return None
        items.sort(key=lambda c: c[0])
        thumb = DATA / "outputs" / "live" / self.gallery_session / "enroll_preview" / f"{sid}.jpg"
        tiles = []
        enrolled = cv2.imread(str(thumb)) if thumb.exists() else None
        if enrolled is not None:
            tile = cv2.resize(enrolled, (CROP_W, CROP_H))
            cv2.rectangle(tile, (0, 0), (CROP_W - 1, CROP_H - 1), (0, 200, 255), 3)
            tiles.append((tile, "ENROLLED"))
        for t_sec, cam, tid, crop in items:
            tiles.append((crop.copy(), f"{cam[-2:]} #{tid} {_mmss(t_sec)}"))
        cols = 8
        rows = (len(tiles) + cols - 1) // cols
        sheet = np.full((rows * (CROP_H + 16) + 30, cols * CROP_W, 3), 30, np.uint8)
        cv2.putText(sheet, f"{sid}  tracks={len(self.sid_tracks[sid])}  frames={self.sid_frames[sid]}",
                    (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        for i, (tile, label) in enumerate(tiles):
            r, c = divmod(i, cols)
            y, x = 30 + r * (CROP_H + 16), c * CROP_W
            sheet[y:y + CROP_H, x:x + CROP_W] = tile
            cv2.putText(sheet, label, (x + 2, y + CROP_H + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33,
                        (220, 220, 220), 1, cv2.LINE_AA)
        path = self.out / "sheets" / f"{sid}.jpg"
        cv2.imwrite(str(path), sheet)
        return path

    def close(self, gallery_students: list[str], args_summary: dict[str, Any]) -> Path:
        self._jsonl.close()
        for wr in self._writers.values():
            wr.release()
        for sid in self.sid_frames:
            self._sheet(sid)
        n = lambda sid: f"{sid}（{self.names[sid]}）" if self.names.get(sid) else sid  # noqa: E731
        L = [f"# 身份诊断报告：{self.out.name}", ""]
        L += [f"- {k}：{v}" for k, v in args_summary.items()]
        L += ["", "## 各机位", "", "| 机位 | 处理帧数 | 平均人数 | 已识别 | high | medium | low | sticky | 未识别 |",
              "|---|---|---|---|---|---|---|---|---|"]
        for cam in sorted(self.frames):
            tot = max(1, sum(self.conf[cam].values()))
            cc = self.conf[cam]
            ident = 1 - cc["none"] / tot
            L.append(f"| {cam} | {self.frames[cam]} | {self.persons[cam] / max(1, self.frames[cam]):.1f} | "
                     f"{ident:.0%} | " + " | ".join(f"{cc[k] / tot:.0%}" for k in ("high", "medium", "low", "sticky", "none")) + " |")
        total_ident = max(1, self.identified)
        L += ["", f"认出的人次中，前两名候选几乎打平（差 < 0.03）的占 **{self.ambiguous / total_ident:.0%}**"
              "（越高越说明注册库里有人“长得像”）。", ""]
        L += ["## 每个学号被谁占用", "",
              "“轨迹数”= 被几条不同轨迹（通常即几个不同的人，或同一人轨迹断开）占用过；"
              "“交接”= 学号从一个人身上跳到另一个人身上、而前一个人仍在画面里的次数——"
              "这是“多人认成同一人”的直接证据。截图墙见 sheets/。", "",
              "| 学号 | 出现帧数 | 轨迹数 | 交接 | 机位 | 截图墙 |", "|---|---|---|---|---|---|"]
        for sid, fr in self.sid_frames.most_common():
            cams = sorted({c for c, _ in self.sid_tracks[sid]})
            L.append(f"| {n(sid)} | {fr} | {len(self.sid_tracks[sid])} | {self.handoffs[sid]} | "
                     f"{','.join(cams)} | sheets/{sid}.jpg |")
        never = [s for s in gallery_students if s not in self.sid_frames]
        if never:
            L += ["", f"**从未被认出的学生（{len(never)}/{len(gallery_students)}）**：" + "、".join(n(s) for s in never)]
        multi = [(k, [s for s in v if s]) for k, v in self.track_sids.items()]
        multi = [(k, sorted(set(s))) for k, s in multi if len(set(s)) >= 2]
        L += ["", "## 同一条轨迹被换过学号", "",
              f"共 {len(multi)} 条轨迹在跟踪期间被认成过 ≥2 个学号（同一个人的身份来回变）。", ""]
        for (cam, tid), sids in sorted(multi, key=lambda x: -len(x[1]))[:20]:
            L.append(f"- {cam} 轨迹 #{tid}：{' → '.join(sids)}")
        if self.switch_pairs:
            L += ["", "## 最常互相认混的学号对（同一轨迹上 A→B）", ""]
            for (a, b), c in self.switch_pairs.most_common(15):
                L.append(f"- {n(a)} → {n(b)}：{c} 次")
        L += ["", "## 怎么看", "",
              "1. 先看 sheets/：每张墙第一格是注册照，后面是被认成该学号的人。出现不同的人 → 该学号吸走了别人。",
              "2. “交接”多、“轨迹数”远大于该生实际出现次数的学号，是重点问题学号。",
              "3. 打开 cam_0X.mp4 跳到截图墙上的时间，看框上的 f（人脸）/ b（身体）相似度：",
              "   b 高而 f 低或没有 → 主要靠体型衣着认人；2nd 候选与第一名很接近 → 两人难区分。",
              "4. “从未被认出”的学生多 → 注册样本不足或当天换装，与库中样本差异大。"]
        path = self.out / "report.md"
        path.write_text("\n".join(L) + "\n", encoding="utf-8")
        return path


def _track_records(tracker: Any) -> list[dict[str, Any]]:
    out = []
    for t in list(getattr(tracker, "_tracks", [])):
        if t.age != 0:
            continue  # coasting: not seen this frame
        out.append({
            "track_id": int(t.track_id),
            "bbox": [round(float(v), 1) for v in t.bbox],
            "student_id": t.student_id,
            "confidence": t.identity_confidence if t.student_id else None,
            "face_sim": round(float(t.face_sim), 3),
            "body_sim": round(float(t.body_sim), 3),
            "cost": round(float(t.gallery_cost), 3),
            "hits": int(t.hits),
            "candidates": candidates(tracker, t),
        })
    return out


def _rtmw_cameras(arg: list[str] | None, save_poses: bool) -> list[str] | None:
    """--rtmw-cameras: none / all / live / cam list. Default: none, or live when saving poses."""
    if arg is None:
        arg = ["live"] if save_poses else ["none"]
    words = [a.strip() for a in arg if a.strip()]
    if not words or words == ["none"]:
        return []
    if words == ["all"]:
        return None
    if words == ["live"]:
        from src.streaming.live_config import load_live_config

        cams = (load_live_config().get("inference") or {}).get("rtmw_cameras")
        if cams is None:
            return None
        return [cams] if isinstance(cams, str) else [str(c) for c in cams]
    bad = [w for w in words if w not in POSE_CAMS]
    if bad:
        sys.exit(f"--rtmw-cameras 不认识 {bad}（可用 none / all / live / {' '.join(POSE_CAMS)}）")
    return words


def main() -> None:
    from src.identity.enrollment import EnrollmentGallery, recording_date, staff_sample_date
    from src.review.store import DirectReader, FrameReader, PieceCollector, PoseWriter, match_track_ids
    from src.streaming.fast_path import TimestampRingBuffer
    from src.streaming.live_perception import LivePerception

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gallery-session", required=True, help="注册库所在的课程 id")
    ap.add_argument("--name", default=None, help="输出目录名（默认按时间）")
    for cam in POSE_CAMS:
        ap.add_argument(f"--{cam}", default=None)
    ap.add_argument("--start", default=None, help="从录像的这个时间开始，如 40:00")
    ap.add_argument("--duration", type=float, default=300.0, help="处理多少秒（默认 300；0 = 一直到录像结尾）")
    ap.add_argument("--stride", type=int, default=1, help="每 N 帧处理一帧（默认 1，与直播一致）")
    ap.add_argument("--no-video", action="store_true", help="不输出标注视频（更快、更省空间）")
    ap.add_argument("--seek", choices=["decode", "msec"], default="decode",
                    help="定位到 --start 的方式：decode 逐帧跳过（默认，录像索引损坏也准确）；msec 容器定位（快，仅限修复过的录像）")
    ap.add_argument("--video-width", type=int, default=1280)
    ap.add_argument("--save-poses", action="store_true",
                    help="保存每帧姿态与身份（poses.jsonl.gz），供 review.py 离线复现动作识别")
    ap.add_argument("--save-pieces", action="store_true",
                    help="轨迹按 ≤--piece-sec 秒切段，每段存一张截图和身体特征（pieces/），供课后人物绑定")
    ap.add_argument("--piece-sec", type=float, default=3.0)
    ap.add_argument("--rtmw-cameras", nargs="*", default=None,
                    help="哪些机位跑 RTMW-133 姿态：none（默认）/ all / live（按 live.yaml，--save-poses 时的默认）/ 机位列表")
    ap.add_argument("--no-prefetch", action="store_true", help="不用解码线程（逐帧顺序读，排查问题用）")
    args = ap.parse_args()

    files = {c: getattr(args, c) for c in POSE_CAMS if getattr(args, c)}
    if not files:
        sys.exit("至少给一路录像（--cam_01 / --cam_02 / --cam_03）")
    from src.utils.video_io import seek_to

    caps, fps, cam_fps = {}, 0.0, {}
    start = _parse_time(args.start)
    for cam, f in files.items():
        cap = cv2.VideoCapture(f)
        if not cap.isOpened():
            sys.exit(f"打不开 {cam}: {f}")
        cam_fps[cam] = float(cap.get(cv2.CAP_PROP_FPS) or 15.0)
        fps = fps or cam_fps[cam]
        try:
            seek_to(cap, start, cam_fps[cam], args.seek, label=cam)
        except RuntimeError as exc:
            sys.exit(str(exc))
        caps[cam] = cap
    if len({round(v, 2) for v in cam_fps.values()}) > 1:
        print(f"[diag] 注意：各机位帧率不同 {cam_fps}，时间按 {fps:.2f} fps 计", flush=True)
    stride = max(1, int(args.stride))

    gallery = EnrollmentGallery(args.gallery_session)
    students = gallery.list_students()
    if not students:
        sys.exit(f"注册库为空：{DATA / 'enrollment' / args.gallery_session}")
    names = {s: str((gallery.load_student(s).get("meta") or {}).get("display_name") or "") for s in students}
    try:
        staff = gallery.staff_ids()
    except ValueError as exc:
        sys.exit(f"教师标记文件读不了：{exc}")
    for s in staff & set(names):  # the report says who is the teacher
        names[s] = "教师" if names[s] in ("", s) else f"教师 {names[s]}"
    rings = {c: TimestampRingBuffer() for c in CAMS}
    rtmw = _rtmw_cameras(args.rtmw_cameras, args.save_poses)
    lesson_date = next(filter(None, map(recording_date, files.values())), None)
    for s in sorted(staff & set(names)):
        day = staff_sample_date(gallery.root, s)
        if lesson_date and day and day != lesson_date:
            print(f"[diag] {names[s]}（{s}）是 {day} 录的，这堂课是 {lesson_date}：衣着不算数，人脸也像才认成教师", flush=True)
    per = LivePerception(args.gallery_session, rings, gallery=gallery, rtmw_cameras=rtmw, lesson_date=lesson_date)
    print(f"[diag] 加载模型…（注册库 {len(students)} 人；RTMW 姿态："
          f"{'全部机位' if rtmw is None else (','.join(rtmw) or '不跑')}）", flush=True)
    per.preload(ball=False)

    name = args.name or time.strftime("diag_%Y%m%d_%H%M%S")
    out = DATA / "outputs" / "diag" / name
    diag = Diagnosis(out, args.gallery_session, names, video_width=args.video_width,
                     fps=fps / stride, write_video=not args.no_video)
    poses = PoseWriter(out / "poses.jsonl.gz") if args.save_poses else None

    def _embed_crop(crop: np.ndarray):  # the live body-ReID model, on the piece's crop
        body = per._body
        return body.embed(crop, [0.0, 0.0, float(crop.shape[1]), float(crop.shape[0])]) if body else None

    pieces = PieceCollector(out, _embed_crop, piece_sec=args.piece_sec) if args.save_pieces else None
    frame_size: dict[str, list[int]] = {}
    readers = {cam: (DirectReader(cap, stride) if args.no_prefetch else FrameReader(cap, stride))
               for cam, cap in caps.items()}
    first_frame = {cam: int(round(start * cam_fps[cam])) for cam in caps}
    to_end = args.duration <= 0
    if to_end:  # whole recording: stop when every camera runs out; the frame count is only for the ETA
        counts = [c.get(cv2.CAP_PROP_FRAME_COUNT) or 0 for c in caps.values()]
        est = max(counts) / fps - start if max(counts) > 0 else 0.0
        n_steps = 10 ** 9
        print(f"[diag] 处理到录像结尾（估计 {_mmss(max(est, 0.0))}）", flush=True)
    else:
        est = args.duration
        n_steps = int(args.duration * fps / stride)
    est_steps = max(1, int(est * fps / stride))
    t_begin = time.time()
    k = -1
    t_last = start
    for k in range(n_steps):
        t_sec = start + k * stride / fps
        alive = False
        for cam, rd in readers.items():
            ok, bgr = rd.read()
            if not ok or bgr is None:
                continue
            alive = True
            payload = per._pose_payload(cam, bgr, ts_ms=t_sec * 1000.0)
            records = _track_records(per._tracker(cam))
            frame_size.setdefault(cam, [int(bgr.shape[1]), int(bgr.shape[0])])
            if poses is not None:
                persons = payload.get("persons") or []
                poses.write(cam, t_sec, first_frame[cam] + k * stride, persons, match_track_ids(persons, records))
            if pieces is not None:
                pieces.add(cam, t_sec, bgr, records)
            diag.add_frame(cam, t_sec, bgr, records)
        if not alive:
            break
        t_last = t_sec
        if k % max(1, int((60 if to_end else 10) * fps / stride)) == 0:
            done = min(1.0, (k + 1) / est_steps)
            el = time.time() - t_begin
            print(f"[diag] {_mmss(t_sec)}  {done:5.1%}  已用 {el:.0f}s  预计还需 {max(0.0, el / done - el):.0f}s",
                  flush=True)
    for rd in readers.values():
        rd.close()
    for cap in caps.values():
        cap.release()
    if poses is not None:
        poses.close()
    if pieces is not None:
        pieces.close()
    report = diag.close(students, {
        "注册库": f"{args.gallery_session}（{len(students)} 人）",
        "录像": "；".join(f"{c}={Path(f).name}" for c, f in files.items()),
        "时间段": f"{_mmss(start)}–{_mmss(t_last)}（{t_last - start:.0f} 秒），stride={stride}",
    })
    covered = t_last - start + stride / fps if k >= 0 else 0.0
    (out / "run.json").write_text(json.dumps({
        "start": start, "fps": fps, "stride": stride, "end": t_last, "duration": covered, "to_end": to_end,
        "files": files, "cam_fps": cam_fps, "frame_size": frame_size, "gallery": args.gallery_session,
        "rtmw_cameras": rtmw, "poses": bool(args.save_poses), "pieces": bool(args.save_pieces),
        "piece_sec": args.piece_sec, "complete": True}, ensure_ascii=False), encoding="utf-8")
    print(f"[diag] 完成 → {report}", flush=True)


if __name__ == "__main__":
    main()
