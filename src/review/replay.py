"""Re-run the live action path offline on poses saved by diag_identity --save-poses.

Same code as ``LiveEngine._finalize_loop``: the saved frames are pushed, in time
order, into ``TimestampRingBuffer`` rings of the live capacity; every ``round_ms``
of recording time one finalize round runs on snapshots of the rings:
``detect_live_actions`` (cam_03 poses, cam_04 ball ring — empty for recordings
without cam_04, so the shooting ball gate is skipped as live does without ball
data), the post-delay wait, ``is_new_action``, ``angles_for_window`` (all pose
cameras, this class's calibration) and ``build_action_event``.

Differences from live, all deliberate:
- rounds come every ``round_ms`` of recording time (live: after each round's own
  run time, ≥ 0.35 s of wall time) — results are the same except at round edges;
- frames are those diag processed (every ``stride``-th frame of every camera), not
  whatever the live GPU kept up with;
- no ball: a recording without cam_04 gives made = null and no ball gate.

Same settings as live: ``actions.allowed_types`` / ``split_hops`` from live.yaml, or the
class's ``action_types`` (live: ``run --action-types``).
"""

from __future__ import annotations

import json
import time
from bisect import bisect_left
from pathlib import Path
from typing import Any, Callable

from src.action.registry import parse_action_types
from src.review.store import read_poses
from src.streaming.clock import CAMS, normalize_offsets
from src.streaming.events import build_action_event
from src.streaming.fast_path import TimestampRingBuffer
from src.streaming.live_action import ActionDetectCache, detect_live_actions, is_new_action
from src.streaming.live_angles import angles_for_window


def finalize_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """The live engine's finalize / ring settings, read the way LiveEngine reads them."""
    fin = cfg.get("finalize") or {}
    win = fin.get("detect_window_ms")
    out = {
        "post_delay_ms": float(fin.get("post_delay_ms") or 400.0),
        "min_repeat_gap_ms": float(fin.get("min_repeat_gap_ms") or 1600.0),
        "detect_window_ms": 15_000.0 if win is None else float(win),
        "detect_min_items": int(fin.get("detect_min_items") or 150),
        "pre_ms": None, "post_ms": None,
        "capacity_ms": float((cfg.get("ring") or {}).get("capacity_ms") or 60_000.0),
    }
    if fin.get("window_by_ms"):
        out["pre_ms"] = float(fin.get("pose_pre_ms") or 1800.0)
        out["post_ms"] = float(fin.get("pose_post_ms") or 900.0)
    act = cfg.get("actions") or {}
    allowed = parse_action_types(act.get("allowed_types"))
    out["action_types"] = sorted(allowed) if allowed is not None else None
    out["split_hops"] = bool(act.get("split_hops", True))
    return out


DETECT_CODE = ("src/streaming/live_action.py", "src/action/detect.py", "src/action/pose_only.py",
               "src/action/registry.py", "src/action/shooting_hand.py", "src/action/multicam_release.py",
               "src/streaming/live_angles.py", "src/streaming/events.py", "src/review/replay.py")


def code_key() -> str:
    """Changes whenever the code the replay runs changes (so a cached replay is redone)."""
    import hashlib

    root = Path(__file__).resolve().parents[2]
    h = hashlib.sha1()
    for rel in DETECT_CODE:
        p = root / rel
        h.update(rel.encode())
        h.update(p.read_bytes() if p.is_file() else b"-")
    return h.hexdigest()[:12]


def replay_actions(
    poses_path: Path,
    *,
    session_id: str,
    calib_dir: Path | None,
    offsets_ms: dict[str, float] | None = None,
    cfg: dict[str, Any] | None = None,
    round_ms: float = 600.0,
    action_types: Any = None,
    staff_ids: Any = None,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Returns {events: [action events], boxes: {cam_03 frame boxes by time}, settings}.

    Each event is the live ``action_finalized`` message plus ``replay`` metadata
    (emit time, track ids of the actor on cam_03 during the action).

    ``staff_ids``: the gallery's staff (``staff.json``), skipped as live skips them.
    """
    if cfg is None:
        from src.streaming.live_config import load_live_config

        cfg = load_live_config()
    st = finalize_settings(cfg)
    if action_types is not None:  # this class's drill, as live's --action-types
        allowed = parse_action_types(action_types)
        st["action_types"] = sorted(allowed) if allowed is not None else None
    allowed_types = frozenset(st["action_types"]) if st["action_types"] is not None else None
    staff = frozenset(str(x) for x in staff_ids or ())
    st["staff_ids"] = sorted(staff)
    split: dict[str, Any] = {}
    offs = normalize_offsets(offsets_ms or {})
    rings = {c: TimestampRingBuffer(capacity_ms=st["capacity_ms"]) for c in CAMS}
    pose_ring, ball_ring = rings["cam_03"], rings["cam_04"]
    cache = ActionDetectCache()
    emitted: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    # cam_03 actor boxes for the clips: t → [(student_id, track_id, bbox)]
    boxes: list[tuple[float, list[tuple[str | None, int | None, list[float]]]]] = []
    next_round = None
    rounds = 0
    t_wall = time.time()
    last_note = t_wall

    def run_round() -> None:
        nonlocal rounds
        rounds += 1
        if len(pose_ring) < 20:
            return
        pose_items = pose_ring.snapshot()
        ball_items = ball_ring.snapshot()
        try:
            cands = detect_live_actions(
                pose_items, ball_items, cache=cache, window_ms=st["detect_window_ms"] or None,
                min_items=st["detect_min_items"], pre_ms=st["pre_ms"], post_ms=st["post_ms"],
                allowed_types=allowed_types, split_hops=st["split_hops"], stats=split,
                exclude_ids=staff,
            )
        except Exception as exc:  # live logs and carries on
            if progress:
                progress(f"detect: {type(exc).__name__}: {exc}")
            return
        now_ms = pose_items[-1].timestamp_ms if pose_items else None
        for cand in cands:
            end_ms = cand.get("end_ms")
            if now_ms is not None and end_ms is not None and now_ms < float(end_ms) + st["post_delay_ms"]:
                continue
            if not is_new_action(cand, emitted, min_gap_ms=st["min_repeat_gap_ms"]):
                continue
            start, end = cand.get("start_ms"), cand.get("end_ms")
            angles: list[dict[str, Any]] = []
            if start is not None and end is not None:
                try:
                    angles = angles_for_window(rings, float(start), float(end), student_id=cand.get("student_id"),
                                               calib_dir=calib_dir, shooting_hand=cand.get("shooting_hand"))
                except Exception as exc:
                    if progress:
                        progress(f"angles: {type(exc).__name__}: {exc}")
                    angles = []
            seq = len(events) + 1
            msg = build_action_event(
                session_id=session_id, student_id=cand.get("student_id"), action_type=cand.get("action_type"),
                start_ms=start, end_ms=end, release_ms=cand.get("release_ms"), made=cand.get("made"),
                phases=cand.get("phases"), angles=angles, identity=cand.get("identity"),
                global_id=cand.get("global_id"), confidence=cand.get("confidence"),
                extra={"source": "review_replay"}, action_id=f"{session_id[:8]}-{seq:05d}",
            )
            msg["replay"] = {
                "emit_ms": now_ms,
                "detector": (cand.get("metadata") or {}).get("detector"),
                "shooting_hand": cand.get("shooting_hand"),
                "classify": _small((cand.get("metadata") or {}).get("action_classify")),
            }
            emitted.append(cand)
            events.append(msg)

    for fr in read_poses(Path(poses_path)):
        cam = fr["cam"]
        if cam not in rings:
            continue
        t_ms = fr["t"] * 1000.0 - offs.get(cam, 0.0)  # local → common (anchor cam_03) clock
        persons = fr["persons"]
        rings[cam].push(t_ms, fr["frame"], {"camera_id": cam, "persons": persons})
        if cam != "cam_03":
            continue
        boxes.append((t_ms, [(p.get("student_id"), p.get("track_id"), p.get("bbox")) for p in persons]))
        if next_round is None:
            next_round = t_ms + round_ms
        elif t_ms >= next_round:
            run_round()
            next_round = t_ms + round_ms
        if progress and time.time() - last_note > 30:
            last_note = time.time()
            progress(f"复现到 {t_ms / 60000.0:.1f} 分钟，已出 {len(events)} 个动作")
    return {"events": events, "boxes": boxes, "settings": {**st, "round_ms": round_ms, "rounds": rounds,
                                                            "hops": len(split.get("hops") or ()),
                                                            "gaps": len(split.get("gaps") or ()),
                                                            "offsets_ms": offs,
                                                            "calib_dir": str(calib_dir) if calib_dir else None,
                                                            "seconds": round(time.time() - t_wall, 1)}}


def _small(meta: Any) -> Any:
    """Classifier metadata without large arrays (it goes into actions.jsonl)."""
    if not isinstance(meta, dict):
        return None
    out = {}
    for k, v in meta.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            out[k] = v
    return out


def actor_track(boxes: list[tuple[float, list]], student_id: str | None, t0_ms: float, t1_ms: float,
                times: list[float] | None = None) -> list[dict[str, Any]]:
    """The actor's cam_03 boxes in [t0, t1]: by student id, as live attributes the action.

    ``times`` = [t for t, _ in boxes] (pass it when calling many times)."""
    times = times if times is not None else [t for t, _ in boxes]
    out = []
    for i in range(bisect_left(times, t0_ms), len(boxes)):
        t, persons = boxes[i]
        if t > t1_ms:
            break
        hit = next((p for p in persons if student_id and p[0] == student_id), None)
        if hit is not None and hit[2]:
            out.append({"t": t, "track": hit[1], "bbox": hit[2]})
    return out


def track_boxes(boxes: list[tuple[float, list]], track_id: int, t0_ms: float, t1_ms: float,
                times: list[float] | None = None) -> list[dict[str, Any]]:
    """One cam_03 track's boxes in [t0, t1], whatever student id it carries at each moment."""
    times = times if times is not None else [t for t, _ in boxes]
    out = []
    for i in range(bisect_left(times, t0_ms), len(boxes)):
        t, persons = boxes[i]
        if t > t1_ms:
            break
        hit = next((p for p in persons if p[1] == track_id), None)
        if hit is not None and hit[2]:
            out.append({"t": t, "track": track_id, "bbox": hit[2]})
    return out


def main_track(boxes: list[tuple[float, list]], student_id: str | None, t0_ms: float, t1_ms: float,
               times: list[float] | None = None, at_ms: float | None = None) -> tuple[int | None, dict[int, int]]:
    """The person (cam_03 track) the action is about, and how many frames each track carried the id.

    Live groups poses by student id, so when the id hops between people during the action, its skeleton
    sequence mixes them. For showing one person: the track that carried the id longest in the action
    window; on a tie the one carrying it nearest ``at_ms`` (the release)."""
    seen = actor_track(boxes, student_id, t0_ms, t1_ms, times)
    counts: dict[int, int] = {}
    for b in seen:
        if b["track"] is not None:
            counts[b["track"]] = counts.get(b["track"], 0) + 1
    if not counts:
        return None, counts
    best = max(counts.values())
    tied = [k for k, v in counts.items() if v == best]
    if len(tied) > 1 and at_ms is not None:
        near = min((b for b in seen if b["track"] in tied), key=lambda b: abs(b["t"] - at_ms))
        return near["track"], counts
    return tied[0], counts


def write_events(path: Path, events: list[dict[str, Any]]) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
