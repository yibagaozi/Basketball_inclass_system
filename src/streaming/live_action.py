"""Detect actions from live pose/ball ring buffers (no session mp4)."""

from __future__ import annotations

from bisect import bisect_left
from typing import Any, Callable

import numpy as np

from src.action.detect import _shooting_release_candidates, classify_release_action
from src.action.multicam_release import _phases_for_action
from src.action.pose_only import WindowMemo, detect_pose_only_segments
from src.action.registry import (
    POSE_ONLY_ACTION_TYPES,
    SHOOTING_ACTION_TYPES,
    fit_action_type,
    is_shooting_action,
)
from src.streaming.fast_path import (
    RingFrame,
    TimestampRingBuffer,
    is_sorted,
    nearest_index_first,
    ring_items,
)
from src.types import ActionClip, ActionPhase


def _frame_ms_map(seq_meta: list[tuple[int, float]]) -> dict[int, float]:
    return {int(f): float(t) for f, t in seq_meta}


def _ms(frame: int, fmap: dict[int, float], fallback: float | None = None) -> float | None:
    if frame in fmap:
        return fmap[frame]
    if not fmap:
        return fallback
    nearest = min(fmap, key=lambda k: abs(k - frame))
    return fmap[nearest]


def _phases_ms(clip: ActionClip, fmap: dict[int, float]) -> list[dict[str, Any]]:
    out = []
    for ph in clip.phases:
        out.append({
            "name": ph.name,
            "start_ms": _ms(int(ph.start), fmap, clip.start_ms),
            "end_ms": _ms(int(ph.end), fmap, clip.end_ms),
        })
    return out


def sequences_from_pose_ring(
    ring: TimestampRingBuffer | list[RingFrame],
    student_id: str | None = None,
) -> tuple[list[tuple[int, np.ndarray]], list[tuple[int, float]], dict[str, Any]]:
    """Build (frame, kpts133) seq on the ring's camera clock.

    With ``student_id`` only that student's frames are used: frames where the
    student is absent are skipped, never filled with another person's skeleton
    (that mixed people into one sequence and reported actions under whoever
    was chosen last). Without ``student_id`` (empty gallery) the highest-score
    person per frame is used, as before.

    Returns seq, (frame, common_ms) list, and last identity snapshot.
    """
    seq: list[tuple[int, np.ndarray]] = []
    meta: list[tuple[int, float]] = []
    ident: dict[str, Any] = {}
    for i, item in enumerate(ring_items(ring)):
        persons = item.payload.get("persons") or []
        chosen = None
        if student_id:
            for p in persons:
                if p.get("student_id") == student_id:
                    chosen = p
                    break
        elif persons:
            chosen = max(persons, key=lambda p: float(p.get("score") or 0.0))
        if chosen is None:
            continue
        arr = _kpts133(chosen.get("keypoints"))
        if arr is None:
            continue
        fid = int(item.frame_idx if item.frame_idx else i)
        seq.append((fid, arr))
        meta.append((fid, float(item.timestamp_ms)))
        ident = _ident(chosen)
    return seq, meta, ident


def _kpts133(k: Any) -> np.ndarray | None:
    """Keypoints → fresh (133, 3) float32 array, or None when unusable.

    Always a copy: rings hold ndarray keypoints, and the detectors must never
    write into ring data that later passes read again.
    """
    if k is None:
        return None
    arr = np.array(k, dtype=np.float32)
    if arr.ndim != 2:
        return None
    if arr.shape[1] == 2:
        pad = np.zeros((arr.shape[0], 3), dtype=np.float32)
        pad[:, :2] = arr
        pad[:, 2] = 1.0
        arr = pad
    if arr.shape[0] < 17:
        return None
    if arr.shape[0] < 133:
        from src.action.halpe2h36m import coco17_to_wholebody133
        arr = coco17_to_wholebody133(arr[:17])
    return arr


def _ident(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "student_id": p.get("student_id"),
        "global_id": p.get("global_id"),
        "confidence": p.get("identity_confidence"),
        "source": p.get("identity_source") or "live_tracker",
    }


def _usable_raw(k: Any) -> Any:
    """Cheap pre-check equivalent to ``_kpts133(k) is not None``; returns what to
    convert later (ndarrays are only shape-checked, legacy lists are converted)."""
    if k is None:
        return None
    if isinstance(k, np.ndarray):
        return k if (k.ndim == 2 and k.shape[0] >= 17) else None
    return _kpts133(k)


# A student id's frames are one person only while the id stays on that person. When the
# id moves to someone else (identity flicker between look-alikes, or the tracker swapping
# two people), the per-student sequence would glue two skeletons together: the jump reads
# as metres of travel in a fraction of a second and turns walking into layups and drives.
# Such a frame starts a new segment, and detectors never see across it.
HOP_MIN_DX = 0.5        # box-centre shift, in box heights, that a person cannot make in one frame
HOP_SPEED = 7.5         # box heights per second (≈13 m/s): larger gaps allow proportionally more
HOP_OVERLAP_IOU = 0.3   # the previous holder's box overlapping the new one = the same person re-tracked
# A student who leaves the picture and comes back later: the detectors count frames, so
# without a cut the frames before and after the absence read as one continuous movement
# (a walk across the court in "one step" → a layup lasting half a minute).
GAP_MS = 1000.0


def _box(p: dict[str, Any]) -> list[float] | None:
    b = p.get("bbox")
    if b is None or len(b) < 4:
        return None
    try:
        b = [float(v) for v in b[:4]]
    except (TypeError, ValueError):
        return None
    return b if b[3] - b[1] > 1.0 else None


def _iou(a: list[float], b: list[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _is_hop(prev: tuple[float, Any, list[float] | None], ts: float, tid: Any, box: list[float] | None,
            persons: list[dict[str, Any]]) -> bool:
    """True when this frame's person is not the one the id was on in the previous frame."""
    pts, ptid, pbox = prev
    if ptid is not None and tid is not None and tid != ptid:
        for q in persons:  # the previous holder is still in view → the id was handed over
            if q.get("track_id") == ptid:
                qbox = _box(q)
                if qbox is None or box is None or _iou(qbox, box) < HOP_OVERLAP_IOU:
                    return True
                break
    if pbox is not None and box is not None:
        dx = abs((box[0] + box[2]) - (pbox[0] + pbox[2])) / 2.0 / (pbox[3] - pbox[1])
        dt = max(0.0, ts - pts) / 1000.0
        if dx > max(HOP_MIN_DX, HOP_SPEED * dt):
            return True
    return False


def _student_frames(
    ring: TimestampRingBuffer | list[RingFrame],
    student_ids: list[str],
    breaks: dict[str, list[int]] | None = None,
    gaps: dict[str, set[int]] | None = None,
) -> dict[str, tuple[list[tuple[int, Any]], list[tuple[int, float]], dict[str, Any]]]:
    """One pass over the ring → per student (frames, (frame, ms), identity).

    ``breaks`` (optional, filled in): per student, the indices into its frames where the
    sequence must be cut: the id is on a different person than in the previous frame
    (needs ``track_id`` or ``bbox`` on the persons), or the student was away for more
    than ``GAP_MS``. ``gaps`` (optional, filled in): the ones cut for the absence only.
    """
    out: dict[str, tuple[list, list, dict]] = {sid: ([], [], {}) for sid in student_ids if sid}
    last: dict[str, tuple[float, Any, list[float] | None]] = {}
    for i, item in enumerate(ring_items(ring)):
        seen: set[str] = set()
        persons = item.payload.get("persons") or []
        for p in persons:
            sid = p.get("student_id")
            if sid not in out or sid in seen:
                continue
            seen.add(sid)  # first occurrence only, as the per-student scan does
            raw = _usable_raw(p.get("keypoints"))
            if raw is None:
                continue
            fid = int(item.frame_idx if item.frame_idx else i)
            ts = float(item.timestamp_ms)
            seq, meta, _ = out[sid]
            if breaks is not None:
                tid, box = p.get("track_id"), _box(p)
                if seq and sid in last:
                    if _is_hop(last[sid], ts, tid, box, persons):
                        breaks.setdefault(sid, []).append(len(seq))
                    elif ts - last[sid][0] > GAP_MS:
                        breaks.setdefault(sid, []).append(len(seq))
                        if gaps is not None:
                            gaps.setdefault(sid, set()).add(len(seq))
                last[sid] = (ts, tid, box)
            seq.append((fid, raw))
            meta.append((fid, ts))
            out[sid] = (seq, meta, _ident(p))
    return out


def _segments(n: int, start: int, cuts: list[int] | None) -> list[tuple[int, int]]:
    """[start, n) split at ``cuts`` (indices into the full sequence)."""
    bounds = [start] + [c for c in (cuts or []) if start < c < n] + [n]
    return [(a, b) for a, b in zip(bounds, bounds[1:]) if b > a]


def _materialize(seq: list[tuple[int, Any]]) -> list[tuple[int, np.ndarray]]:
    return [(f, _kpts133(k)) for f, k in seq]


def sequences_by_student(
    ring: TimestampRingBuffer | list[RingFrame],
    student_ids: list[str],
) -> dict[str, tuple[list[tuple[int, np.ndarray]], list[tuple[int, float]], dict[str, Any]]]:
    """``sequences_from_pose_ring(ring, sid)`` for every named sid in one pass over
    the ring (was: one full ring scan per student per detection round)."""
    return {sid: (_materialize(seq), meta, ident)
            for sid, (seq, meta, ident) in _student_frames(ring, student_ids).items()}


def list_student_ids(ring: TimestampRingBuffer | list[RingFrame]) -> list[str]:
    found: set[str] = set()
    for item in ring_items(ring):
        for p in item.payload.get("persons") or []:
            sid = p.get("student_id")
            if sid:
                found.add(str(sid))
    return sorted(found)


def ball_by_pose_frame(
    ball_ring: TimestampRingBuffer | list[RingFrame],
    pose_meta: list[tuple[int, float]],
    slop_ms: float = 80.0,
) -> dict[int, dict]:
    if not pose_meta:
        return {}
    ts = [pt for _, pt in pose_meta]
    sorted_ts = is_sorted(ts)
    out: dict[int, dict] = {}
    for item in ring_items(ball_ring):
        ball = item.payload.get("ball")
        if not ball or not ball.get("center"):
            continue
        t = float(item.timestamp_ms)
        if sorted_ts:
            fid, pt = pose_meta[nearest_index_first(ts, t)]
        else:  # clock went backwards: keep the original linear scan
            fid, pt = min(pose_meta, key=lambda x: abs(x[1] - t))
        if abs(pt - t) > slop_ms:
            continue
        out[int(fid)] = {
            "center": list(ball["center"]),
            "bbox": ball.get("bbox"),
            "confidence": float(ball.get("confidence") or 0.0),
        }
    return out


def latest_hoop_xy(ball_ring: TimestampRingBuffer | list[RingFrame]) -> tuple[float, float] | None:
    hoop = None
    for item in reversed(ring_items(ball_ring)):
        h = item.payload.get("hoop")
        if h and h.get("center"):
            hoop = h
            break
    if hoop is None:
        return None
    c = hoop["center"]
    return float(c[0]), float(c[1])


def infer_made(
    ball_ring: TimestampRingBuffer | list[RingFrame],
    release_ms: float | None,
    *,
    window_ms: float = 1800.0,
) -> bool | None:
    if release_ms is None:
        return None
    items = ring_items(ball_ring)
    hoop = None
    for item in items:
        h = item.payload.get("hoop")
        if h and h.get("center"):
            hoop = h
    if hoop is None:
        return None
    hx, hy = float(hoop["center"][0]), float(hoop["center"][1])
    bb = hoop.get("bbox") or [0, 0, 80, 60]
    if len(bb) >= 4 and float(bb[3]) > float(bb[1]) and float(bb[2]) > 20:
        hh = abs(float(bb[3]) - float(bb[1]))
    else:
        hh = float(bb[3] if len(bb) >= 4 else 60.0)
    hoop_bot = hy + 0.55 * max(hh, 20.0)
    near_x = max(40.0, 0.9 * max(hh, 20.0))
    samples = []
    for item in items:
        ball = item.payload.get("ball")
        t = float(item.timestamp_ms)
        if ball and ball.get("center") and release_ms - 200 <= t <= release_ms + window_ms:
            samples.append((t, float(ball["center"][0]), float(ball["center"][1])))
    if len(samples) < 3:
        return None
    above = [s for s in samples if s[2] < hy and abs(s[1] - hx) <= near_x * 1.4]
    below = [s for s in samples if s[2] > hoop_bot and abs(s[1] - hx) <= near_x]
    if above and below:
        return True
    if above and any(abs(s[1] - hx) > near_x * 1.6 for s in samples if s[0] > release_ms):
        return False
    return None


def _clip_to_candidate(
    clip: ActionClip,
    fmap: dict[int, float],
    ident: dict[str, Any],
    made: bool | None,
) -> dict[str, Any]:
    start_ms = _ms(clip.start_frame, fmap)
    end_ms = _ms(clip.end_frame, fmap)
    release_ms = None
    for ph in clip.phases:
        if ph.name == "release":
            release_ms = _ms(int(ph.start), fmap)
            break
    if is_shooting_action(clip.action_type) is False:
        release_ms = None
        made = None
    return {
        "student_id": ident.get("student_id") or clip.student_id,
        "global_id": ident.get("global_id"),
        "identity": ident,
        "action_type": clip.action_type,
        "start_ms": start_ms,
        "end_ms": end_ms,
        "release_ms": release_ms,
        "made": made,
        "confidence": float(clip.confidence),
        "phases": _phases_ms(clip, fmap),
        "shooting_hand": (clip.metadata or {}).get("shooting_hand"),
        "metadata": dict(clip.metadata or {}),
    }


class ActionDetectCache:
    """Per-student memo of the two expensive detectors.

    ``_shooting_release_candidates`` and ``detect_pose_only_segments`` are pure
    functions of (student sequence, ball map). Ring payloads are never modified
    after push, so the sequence is identified by its (frame_idx, timestamp_ms)
    list; a student whose frames and ball samples are unchanged since the last
    round gets the stored result instead of a recomputation.
    """

    def __init__(self) -> None:
        self._memo: dict[Any, tuple[tuple, dict, Any]] = {}
        self._windows: dict[Any, WindowMemo] = {}  # per-student pose-only window memo
        self._anchor: dict[Any, int] = {}  # per-student first frame of the window grid
        self.hits = 0
        self.misses = 0

    def windows(self, sid: Any) -> WindowMemo:
        memo = self._windows.get(sid)
        if memo is None:
            memo = self._windows[sid] = WindowMemo()
        return memo

    def lookup(self, sid: Any, meta: list[tuple[int, float]], ball_map: dict, compute: Callable[[], Any]) -> Any:
        key = tuple(meta)
        hit = self._memo.get(sid)
        if hit is not None and hit[0] == key and hit[1] == ball_map:
            self.hits += 1
            return hit[2]
        self.misses += 1
        val = compute()
        self._memo[sid] = (key, ball_map, val)
        return val

    def retain(self, sids: list[Any]) -> None:
        keep = set(sids)
        for d in (self._memo, self._windows, self._anchor):
            for key in list(d):
                sid = key[0] if isinstance(key, tuple) else key
                if sid not in keep:
                    del d[key]

    def drop_segments_except(self, used: set) -> None:
        """Forget per-segment entries ((sid, first frame) keys) not used in this round."""
        for d in (self._memo, self._windows):
            for key in list(d):
                if isinstance(key, tuple) and key not in used:
                    del d[key]


def _run_detectors(
    seq: list[tuple[int, np.ndarray]], ball_map: dict, memo: WindowMemo | None = None,
    *, release: bool = True, pose: bool = True,
) -> tuple[list, list]:
    peaks: list = []
    pose_clips: list = []
    try:
        if release:
            peaks = _shooting_release_candidates(seq, min_peak_distance=40, ball_by_frame=ball_map)
    except Exception:
        peaks = []
    try:
        if pose:
            pose_clips = detect_pose_only_segments(seq, ball_by_frame=ball_map, window_memo=memo)
    except Exception:
        pose_clips = []
    if memo is not None:
        memo.end_round()
    return peaks, pose_clips


_POSE_ONLY_STEP = 8  # detect_pose_only_segments default step


def _tail_start(
    meta: list[tuple[int, float]],
    window_ms: float,
    min_items: int,
    anchor_fid: int | None,
) -> int:
    """Start index of a student's detection window.

    Time-based (last ``window_ms``, at least ``min_items`` samples), but moved
    only forward in whole pose-only steps from the previous start, so the
    sliding-window grid stays on the same frames from round to round (windows
    are reused via WindowMemo and results do not jitter as old frames drop out).
    """
    n = len(meta)
    last = meta[-1][1]
    want = 0
    while want < n and meta[want][1] < last - window_ms:
        want += 1
    want = min(want, max(0, n - int(min_items)))
    if anchor_fid is None:
        return want
    fids = [f for f, _ in meta]
    a = bisect_left(fids, anchor_fid)
    if a >= n or fids[a] != anchor_fid:
        return want  # anchor dropped out of the ring: re-anchor
    if a < want:
        a += _POSE_ONLY_STEP * -(-(want - a) // _POSE_ONLY_STEP)
        if a >= n:
            return want
    return a


def detect_live_actions(
    pose_ring: TimestampRingBuffer | list[RingFrame],
    ball_ring: TimestampRingBuffer | list[RingFrame],
    *,
    student_ids: list[str] | None = None,
    min_seq: int = 28,
    cache: ActionDetectCache | None = None,
    window_ms: float | None = None,
    min_items: int = 150,
    pre_ms: float | None = None,
    post_ms: float | None = None,
    allowed_types: frozenset[str] | None = None,
    split_hops: bool = True,
    stats: dict[str, Any] | None = None,
    exclude_ids: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """cam_03 pose + cam_04 ball → action candidates (not yet WS-emitted).

    Rings are snapshotted once so every student sees the same consistent data
    while inference threads keep pushing. Sequences for all students are built
    in one pass over the ring; pass a ``cache`` (the live engine keeps one) to
    skip re-running the detectors for students whose data did not change.

    ``window_ms``: only each student's most recent ``window_ms`` (at least
    ``min_items`` samples) is searched — actions older than that were reported
    in earlier rounds. None / 0 searches the whole ring (2.2.0 behaviour).
    Requires monotonic frame_idx (live capture) when used with a cache.

    ``pre_ms`` / ``post_ms`` (opt-in): release-based action spans release-pre_ms ..
    release+post_ms in time instead of 40 / 25 samples, whose duration depends on
    how many frames inference managed to process.

    ``allowed_types``: the types this class practises (``parse_action_types``); None =
    all. Detectors whose types are all outside it do not run; a release classified
    outside it is reported as its free_throw / jump_shot twin or dropped
    (``fit_action_type``).

    ``split_hops``: a student's frames are cut where the id lands on a different person
    (``_is_hop``) or the student was away for more than ``GAP_MS``, and each piece is
    searched on its own, so one action never mixes two people's skeletons or two visits.
    ``stats`` (optional): ``stats["hops"]`` collects (student, first frame after the cut)
    for every change of person, ``stats["gaps"]`` for every absence.

    ``exclude_ids``: enrolled people who are not students (the teacher: the gallery's
    ``staff.json``). They are never searched, and never replaced by the unidentified
    fallback either.
    """
    pose_ring = ring_items(pose_ring)
    ball_ring = ring_items(ball_ring)
    ids = student_ids or list_student_ids(pose_ring)
    if not ids:
        ids = [None]  # type: ignore[list-item]
    if exclude_ids:  # after the fallback: a ring with only the teacher identified gives nothing
        ids = [sid for sid in ids if sid not in exclude_ids]
    breaks: dict[str, list[int]] | None = {} if split_hops else None
    gaps: dict[str, set[int]] = {}
    named = _student_frames(pose_ring, [sid for sid in ids if sid], breaks, gaps)  # keypoints converted after the window cut
    if cache is not None:
        cache.retain(ids)
    run_release = allowed_types is None or bool(allowed_types & SHOOTING_ACTION_TYPES)
    run_pose = allowed_types is None or bool(allowed_types & POSE_ONLY_ACTION_TYPES)
    hoop_xy = latest_hoop_xy(ball_ring)
    out: list[dict[str, Any]] = []
    used_keys: set = set()
    for sid in ids:
        seq, meta, ident = named[sid] if sid else sequences_from_pose_ring(pose_ring, sid)
        a = 0
        if window_ms and seq:
            a = _tail_start(meta, float(window_ms), min_items,
                            cache._anchor.get(sid) if cache is not None else None)
            if cache is not None and a < len(seq):
                cache._anchor[sid] = seq[a][0]
        cuts = (breaks or {}).get(sid) if sid else None
        pieces = _segments(len(seq), a, cuts)
        if stats is not None and len(pieces) > 1:
            for s0, _ in pieces[1:]:
                stats.setdefault("gaps" if s0 in gaps.get(sid, ()) else "hops", set()).add((sid, seq[s0][0]))
        if sid and pieces:
            seq_all, meta_all = _materialize(seq[a:]), meta[a:]
        else:
            seq_all, meta_all = seq[a:], meta[a:]
        who = ident if ident.get("student_id") else {**ident, "student_id": sid}
        for s0, s1 in pieces:
            pseq, pmeta = seq_all[s0 - a:s1 - a], meta_all[s0 - a:s1 - a]
            if len(pseq) < min_seq:
                continue
            # one piece (the usual case) keeps the per-student cache entry it always had
            key = sid if len(pieces) == 1 else (sid, pseq[0][0])
            used_keys.add(key)
            out += _detect_piece(pseq, pmeta, who, sid, key, ball_ring, hoop_xy, cache,
                                 pre_ms=pre_ms, post_ms=post_ms, allowed_types=allowed_types,
                                 run_release=run_release, run_pose=run_pose)
    if cache is not None:
        cache.drop_segments_except(used_keys)
    return out


def _detect_piece(
    seq: list[tuple[int, np.ndarray]],
    meta: list[tuple[int, float]],
    who: dict[str, Any],
    sid: Any,
    key: Any,
    ball_ring: list[RingFrame],
    hoop_xy: tuple[float, float] | None,
    cache: ActionDetectCache | None,
    *,
    pre_ms: float | None,
    post_ms: float | None,
    allowed_types: frozenset[str] | None,
    run_release: bool,
    run_pose: bool,
) -> list[dict[str, Any]]:
    """Both detectors on one person's frames → candidates."""
    out: list[dict[str, Any]] = []
    fmap = _frame_ms_map(meta)
    ball_map = ball_by_pose_frame(ball_ring, meta)
    if cache is not None:
        memo = cache.windows(key)
        peaks, pose_clips = cache.lookup(
            key, meta, ball_map,
            lambda: _run_detectors(seq, ball_map, memo, release=run_release, pose=run_pose))
    else:
        peaks, pose_clips = _run_detectors(seq, ball_map, release=run_release, pose=run_pose)
    frames = [f for f, _ in seq]
    used_spans: list[tuple[int, int]] = []
    for peak_idx, conf, shooting_hand, hand_meta in peaks:
        release = frames[peak_idx]
        try:
            atype, cls_meta = classify_release_action(seq, release, hoop_xy=hoop_xy)
        except Exception:
            atype, cls_meta = "free_throw", {}
        if not is_shooting_action(atype):
            atype = "free_throw"
        if pre_ms is not None and post_ms is not None:
            t_rel = meta[peak_idx][1]
            i0 = peak_idx
            while i0 > 0 and meta[i0 - 1][1] >= t_rel - pre_ms:
                i0 -= 1
            i1 = peak_idx
            while i1 < len(frames) - 1 and meta[i1 + 1][1] <= t_rel + post_ms:
                i1 += 1
            start, end = frames[i0], frames[i1]
        else:
            start = frames[max(0, peak_idx - 40)]
            end = frames[min(len(frames) - 1, peak_idx + 25)]
        used_spans.append((start, end))  # a dropped release still owns its frames
        fitted = fit_action_type(atype, allowed_types)
        if fitted is None:
            continue
        if fitted != atype:
            cls_meta = {**cls_meta, "classified_as": atype}
            atype = fitted
        phases = _phases_for_action(atype, start, release, end)
        clip = ActionClip(
            action_type=atype,
            start_frame=start,
            end_frame=end,
            phases=phases,
            confidence=float(conf),
            student_id=sid,
            metadata={
                "shooting_hand": shooting_hand,
                "shooting_hand_meta": hand_meta,
                "action_classify": cls_meta,
                "detector": "live_release",
            },
        )
        made = infer_made(ball_ring, _ms(release, fmap))
        out.append(_clip_to_candidate(clip, fmap, who, made))

    for clip in pose_clips:
        if allowed_types is not None and clip.action_type not in allowed_types:
            continue
        overlap = False
        for a, b in used_spans:
            inter = min(clip.end_frame, b) - max(clip.start_frame, a)
            if inter > 8:
                overlap = True
                break
        if overlap:
            continue
        out.append(_clip_to_candidate(clip, fmap, who, None))
    return out


def is_new_action(
    cand: dict[str, Any],
    emitted: list[dict[str, Any]],
    *,
    min_gap_ms: float = 1600.0,
) -> bool:
    """False when this candidate was already reported.

    One release is one action: a shot found again in a later round, when fewer of its
    frames are left in the ring, can be classified differently (a layup, then a free
    throw), so releases are compared across types; anything else within its own type.
    """
    key_t = cand.get("release_ms")
    if key_t is None:
        key_t = cand.get("start_ms")
    if key_t is None:
        return True
    sid = cand.get("student_id")
    atype = cand.get("action_type")
    has_release = cand.get("release_ms") is not None
    for prev in emitted:
        if prev.get("student_id") != sid:
            continue
        if prev.get("action_type") != atype and not (has_release and prev.get("release_ms") is not None):
            continue
        pt = prev.get("release_ms")
        if pt is None:
            pt = prev.get("start_ms")
        if pt is None:
            continue
        if abs(float(key_t) - float(pt)) < min_gap_ms:
            return False
    return True
