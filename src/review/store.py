"""What the diagnosis pass saves for later CPU-only steps, and how to read it back.

- ``FrameReader``: read-ahead decoding thread per camera (OpenCV releases the GIL
  while decoding, so the next frames decode while the GPU works on this one).
- ``PoseWriter`` / ``read_poses``: per-frame live pose payloads (``poses.jsonl.gz``),
  the same persons the live engine pushes into its rings, plus the track id.
- ``PieceCollector`` / ``load_pieces``: every track cut into pieces of at most
  ``piece_sec``; per piece one representative crop (``pieces/*.jpg``) and its
  body-ReID embedding (``pieces.npz``). Person cards are built from these.
"""

from __future__ import annotations

import gzip
import json
import queue
import threading
import zlib
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator

import cv2
import numpy as np

PIECE_W, PIECE_H = 128, 256  # OSNet input aspect (1:2); the embedding is taken on this crop


# ---------------------------------------------------------------- read-ahead


class FrameReader:
    """Decode ``cap`` ahead in a thread: ``read()`` returns (ok, frame) like cv2.

    Every ``stride``-th frame is decoded (``stride - 1`` grabs in between), the
    same frames the sequential loop read before. After the first failed read
    every later ``read()`` returns (False, None).
    """

    def __init__(self, cap: Any, stride: int = 1, depth: int = 6):
        self.cap = cap
        self.stride = max(1, int(stride))
        self._q: queue.Queue = queue.Queue(maxsize=max(1, int(depth)))
        self._stop = threading.Event()
        self._done = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _put(self, item: tuple[bool, Any]) -> bool:
        while not self._stop.is_set():
            try:
                self._q.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                for _ in range(self.stride - 1):
                    self.cap.grab()
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    self._put((False, None))
                    return
                if not self._put((True, frame)):
                    return
        except Exception:  # a broken file must not hang the main loop
            self._put((False, None))

    def read(self) -> tuple[bool, Any]:
        if self._done:
            return False, None
        ok, frame = self._q.get()
        if not ok:
            self._done = True
        return ok, frame

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread.join(timeout=5.0)


class DirectReader:
    """Same interface as FrameReader, no thread (``--no-prefetch``)."""

    def __init__(self, cap: Any, stride: int = 1):
        self.cap = cap
        self.stride = max(1, int(stride))

    def read(self) -> tuple[bool, Any]:
        for _ in range(self.stride - 1):
            self.cap.grab()
        return self.cap.read()

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- poses


def _kp_ints(k: Any) -> tuple[int, list[int]] | None:
    """Keypoints (K, 2|3) → (K, flat [x*10, y*10, score*100, ...]) ints."""
    if k is None:
        return None
    a = np.asarray(k, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 1:
        return None
    if a.shape[1] == 2:
        a = np.concatenate([a, np.ones((a.shape[0], 1))], axis=1)
    a = np.nan_to_num(a[:, :3], nan=0.0, posinf=0.0, neginf=0.0)
    q = np.empty_like(a)
    q[:, :2] = np.round(a[:, :2] * 10.0)
    q[:, 2] = np.round(np.clip(a[:, 2], 0.0, 1.0) * 100.0)
    return int(a.shape[0]), q.astype(np.int64).reshape(-1).tolist()


def kp_from_ints(n: int, flat: list[int]) -> np.ndarray:
    a = np.asarray(flat, dtype=np.float32).reshape(int(n), 3)
    a[:, :2] /= 10.0
    a[:, 2] /= 100.0
    return a


class PoseWriter:
    """``poses.jsonl.gz``: one line per processed camera frame.

    ``{"c": cam, "t": seconds in the recording, "i": frame number in the file,
       "p": [{"id": track id, "s": student id, "g": global id, "q": identity
              confidence, "h": hits, "b": bbox, "n": K, "k": flat ints, "src": pose source}]}``
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self._f = gzip.open(self.path, "wt", encoding="utf-8", compresslevel=3)
        self.lines = 0

    def write(self, cam: str, t_sec: float, frame_no: int, persons: list[dict[str, Any]],
              track_ids: list[int | None]) -> None:
        out = []
        for p, tid in zip(persons, track_ids):
            kp = _kp_ints(p.get("keypoints"))
            out.append({
                "id": tid,
                "s": p.get("student_id"),
                "g": p.get("global_id"),
                "q": p.get("identity_confidence"),
                "h": int(p.get("score") or 0),
                "b": [round(float(v), 1) for v in p.get("bbox") or []],
                "n": kp[0] if kp else 0,
                "k": kp[1] if kp else [],
                "src": p.get("pose_source"),
            })
        self._f.write(json.dumps({"c": cam, "t": round(float(t_sec), 3), "i": int(frame_no), "p": out},
                                 ensure_ascii=False, separators=(",", ":")) + "\n")
        self.lines += 1

    def close(self) -> None:
        self._f.close()


def read_poses(path: Path, cams: set[str] | None = None) -> Iterator[dict[str, Any]]:
    """Yield saved frames in file order (time order per camera); persons as live payload dicts."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        while True:
            try:
                line = f.readline()
            except (EOFError, OSError, zlib.error):  # a run killed mid-write: truncated / damaged tail
                return
            if not line:
                return
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                return  # a run killed mid-write leaves a truncated last line
            if cams is not None and d["c"] not in cams:
                continue
            persons = []
            for p in d["p"]:
                persons.append({
                    "track_id": p.get("id"),
                    "student_id": p.get("s"),
                    "global_id": p.get("g"),
                    "identity_confidence": p.get("q"),
                    "identity_source": "face_gallery" if p.get("g") else "session_gallery",
                    "score": float(p.get("h") or 0),
                    "bbox": p.get("b"),
                    "keypoints": kp_from_ints(p["n"], p["k"]) if p.get("n") else None,
                    "pose_source": p.get("src"),
                })
            yield {"cam": d["c"], "t": float(d["t"]), "frame": int(d["i"]), "persons": persons}


def match_track_ids(persons: list[dict[str, Any]], records: list[dict[str, Any]]) -> list[int | None]:
    """Track id for each payload person.

    The live payload lists the tracker's visible tracks in tracker order, the same
    order diag's records use, so normally it is a zip; the bbox check guards it.
    """
    if len(persons) == len(records) and all(
        [round(float(v), 1) for v in p.get("bbox") or []] == list(r["bbox"]) for p, r in zip(persons, records)
    ):
        return [int(r["track_id"]) for r in records]
    out: list[int | None] = []
    for p in persons:
        pb = [round(float(v), 1) for v in p.get("bbox") or []]
        hit = next((r for r in records if list(r["bbox"]) == pb), None)
        out.append(int(hit["track_id"]) if hit else None)
    return out


# ---------------------------------------------------------------- pieces


def _quality(bbox: list[float], others: list[list[float]], shape: tuple[int, ...]) -> float:
    """Bigger, whole (not cut by the frame edge) and unoccluded boxes first."""
    h_img, w_img = shape[:2]
    x1, y1, x2, y2 = bbox
    h, w = max(0.0, y2 - y1), max(0.0, x2 - x1)
    if h < 8 or w < 4:
        return 0.0
    score = h
    if x1 <= 2 or y1 <= 2 or x2 >= w_img - 2 or y2 >= h_img - 2:
        score *= 0.5
    area = h * w
    worst = 0.0
    for o in others:
        ix = max(0.0, min(x2, o[2]) - max(x1, o[0]))
        iy = max(0.0, min(y2, o[3]) - max(y1, o[1]))
        worst = max(worst, ix * iy / area)
    return score * max(0.0, 1.0 - 2.0 * worst)


def crop_piece(bgr: np.ndarray, bbox: list[float]) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2 - x1 < 4 or y2 - y1 < 8:
        return None
    return cv2.resize(bgr[y1:y2, x1:x2], (PIECE_W, PIECE_H), interpolation=cv2.INTER_AREA)


class PieceCollector:
    """Cut tracks into pieces of at most ``piece_sec`` and keep one crop + embedding each.

    A long track can hold several people in turn (the tracker hands a track over
    when two players cross), so a card is built from pieces, not whole tracks.
    """

    def __init__(self, out_dir: Path, embed: Callable[[np.ndarray], Any] | None,
                 piece_sec: float = 3.0, gap_sec: float = 1.0):
        self.out = Path(out_dir)
        (self.out / "pieces").mkdir(parents=True, exist_ok=True)
        self.embed = embed
        self.piece_sec = float(piece_sec)
        self.gap_sec = float(gap_sec)
        self.open: dict[tuple[str, int], dict[str, Any]] = {}
        self.rows: list[dict[str, Any]] = []
        self.feats: list[np.ndarray | None] = []

    def add(self, cam: str, t_sec: float, bgr: np.ndarray, records: list[dict[str, Any]]) -> None:
        boxes = [list(map(float, r["bbox"])) for r in records]
        seen = set()
        for j, r in enumerate(records):
            key = (cam, int(r["track_id"]))
            seen.add(key)
            cur = self.open.get(key)
            if cur is not None and t_sec - cur["t0"] >= self.piece_sec - 1e-6:
                self._close(key)
                cur = None
            if cur is None:
                cur = self.open[key] = {"cam": cam, "track_id": key[1], "t0": t_sec, "t1": t_sec, "n": 0,
                                        "sids": Counter(), "q": -1.0, "crop": None, "bt": t_sec, "bb": None}
            cur["t1"] = t_sec
            cur["n"] += 1
            cur["sids"][r.get("student_id") or ""] += 1
            q = _quality(boxes[j], boxes[:j] + boxes[j + 1:], bgr.shape)
            if q > cur["q"]:
                c = crop_piece(bgr, boxes[j])
                if c is not None:
                    cur.update(q=q, crop=c, bt=t_sec, bb=boxes[j])
        for key in [k for k, v in self.open.items() if k[0] == cam and k not in seen
                    and t_sec - v["t1"] > self.gap_sec]:
            self._close(key)

    def _close(self, key: tuple[str, int]) -> None:
        p = self.open.pop(key, None)
        if p is None or p["crop"] is None:
            return
        idx = len(self.rows)
        name = f"{p['cam']}_{p['track_id']}_{idx}.jpg"
        cv2.imwrite(str(self.out / "pieces" / name), p["crop"], [cv2.IMWRITE_JPEG_QUALITY, 88])
        feat = None
        if self.embed is not None:
            try:
                e = self.embed(p["crop"])
                if e is not None:
                    e = np.asarray(e, np.float32).reshape(-1)
                    nrm = float(np.linalg.norm(e))
                    feat = e / nrm if np.isfinite(nrm) and nrm > 1e-6 else None
            except Exception:
                feat = None
        sid, _ = p["sids"].most_common(1)[0]
        self.rows.append({"cam": p["cam"], "track_id": p["track_id"], "t0": p["t0"], "t1": p["t1"],
                          "n": p["n"], "best_t": p["bt"], "bbox": p["bb"], "sid": sid, "img": name,
                          "quality": p["q"]})
        self.feats.append(feat)

    def close(self) -> Path:
        for key in list(self.open):
            self._close(key)
        dim = next((len(f) for f in self.feats if f is not None), 0)
        feats = np.zeros((len(self.rows), dim), np.float32)
        has = np.zeros(len(self.rows), bool)
        for i, f in enumerate(self.feats):
            if f is not None and dim:
                feats[i], has[i] = f, True
        path = self.out / "pieces.npz"
        np.savez_compressed(
            path,
            cam=np.array([r["cam"] for r in self.rows], dtype="U8"),
            track_id=np.array([r["track_id"] for r in self.rows], np.int64),
            t0=np.array([r["t0"] for r in self.rows], np.float64),
            t1=np.array([r["t1"] for r in self.rows], np.float64),
            n=np.array([r["n"] for r in self.rows], np.int64),
            best_t=np.array([r["best_t"] for r in self.rows], np.float64),
            bbox=np.array([r["bbox"] for r in self.rows], np.float32).reshape(-1, 4),
            sid=np.array([r["sid"] for r in self.rows], dtype="U64"),
            img=np.array([r["img"] for r in self.rows], dtype="U96"),
            quality=np.array([r["quality"] for r in self.rows], np.float32),
            feat=feats,
            has_feat=has,
        )
        return path


def load_pieces(diag_dir: Path) -> list[dict[str, Any]]:
    """Rows of pieces.npz as dicts (``feat`` None when the embedder gave nothing).

    Every ``z[name]`` of an .npz unpacks that whole array again, so each is read once here. Indexing
    ``z["feat"][i]`` per row kept one full copy of all embeddings per piece: 5 GB for 5 minutes, and
    growing with the square of the length, more than any machine has for a whole class.
    """
    with np.load(Path(diag_dir) / "pieces.npz") as z:
        a = {k: z[k] for k in ("cam", "track_id", "t0", "t1", "n", "best_t", "bbox", "sid", "img", "quality",
                               "feat", "has_feat")}
    feat = np.asarray(a["feat"], np.float32)
    out = []
    for i in range(len(a["cam"])):
        out.append({
            "cam": str(a["cam"][i]), "track_id": int(a["track_id"][i]),
            "t0": float(a["t0"][i]), "t1": float(a["t1"][i]), "n": int(a["n"][i]),
            "best_t": float(a["best_t"][i]), "bbox": [float(v) for v in a["bbox"][i]],
            "sid": str(a["sid"][i]) or None, "img": str(a["img"][i]), "quality": float(a["quality"][i]),
            "feat": feat[i] if bool(a["has_feat"][i]) else None,
        })
    return out
