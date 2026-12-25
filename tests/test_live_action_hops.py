"""A student id that jumps to another person must not glue two skeletons into one action;
a class's action types limit what is reported."""

from __future__ import annotations

import numpy as np
import pytest

from src.action.registry import fit_action_type, parse_action_types
from src.streaming.fast_path import TimestampRingBuffer
from src.streaming.live_action import ActionDetectCache, _is_hop, detect_live_actions, is_new_action

H = 500.0  # person box height (px)


def _kpts(x: float, peak: bool, i: int) -> np.ndarray:
    k = np.zeros((133, 3), np.float64)
    k[:, 0] = x
    k[:, 2] = 0.9
    k[0, 1], k[5, 1], k[6, 1], k[9, 1] = 220.0, 250.0, 250.0, 300.0
    k[10, 1] = 280.0 - (80.0 if peak else 0.0) - i * 0.05  # a slope gives the peak a strict minimum
    return k


def _person(sid, tid, x, i, peak=False):
    return {"student_id": sid, "track_id": tid, "score": 9.0, "keypoints": _kpts(x, peak, i),
            "bbox": [x - 50.0, 200.0, x + 50.0, 200.0 + H]}


def _hop_ring(hop_at=200, n=320, a_peak=100, b_peak=230):
    """stu_01 is on A (track 1, x=300) until ``hop_at``, then on B (track 2, x=1500) while A
    stays in view without an id. Each of them raises the shooting wrist once."""
    ring, ball = TimestampRingBuffer(capacity_ms=60_000), TimestampRingBuffer(capacity_ms=60_000)
    for i in range(n):
        on_a = i < hop_at
        a = _person("stu_01" if on_a else None, 1, 300.0, i, peak=(a_peak <= i <= a_peak + 6))
        b = _person(None if on_a else "stu_01", 2, 1500.0, i, peak=(b_peak <= i <= b_peak + 6))
        ring.push(i * 66.7, i + 1, {"persons": [a, b]})
    return ring, ball


def test_hop_rules():
    prev = (1000.0, 1, [250.0, 200.0, 350.0, 700.0])
    a_still = {"track_id": 1, "bbox": [250.0, 200.0, 350.0, 700.0]}
    # handed to track 2 far away while track 1 is still detected → hop
    assert _is_hop(prev, 1066.7, 2, [1450.0, 200.0, 1550.0, 700.0], [a_still])
    # handed to track 2 right next to it (no big jump) while track 1 is still there → still a hop
    assert _is_hop(prev, 1066.7, 2, [330.0, 200.0, 430.0, 700.0], [a_still])
    # track 1 gone, track 2 picks the person up where they were → the same person re-tracked
    assert not _is_hop(prev, 1066.7, 2, [255.0, 200.0, 355.0, 700.0], [])
    # two tracks on one person (boxes overlap) → not a hop
    assert not _is_hop(prev, 1066.7, 2, [260.0, 200.0, 360.0, 700.0], [a_still])
    # same track jumps 2.4 box heights in one frame (tracker swapped people) → hop
    assert _is_hop(prev, 1066.7, 1, [1450.0, 200.0, 1550.0, 700.0], [])
    # running: 0.3 box heights per frame → not a hop
    assert not _is_hop(prev, 1066.7, 1, [400.0, 200.0, 500.0, 700.0], [])
    # 2 s without the id, then 1 box height away → a walk, not a hop
    assert not _is_hop(prev, 3000.0, 1, [750.0, 200.0, 850.0, 700.0], [])
    # no track ids, no boxes (old rings) → never split
    assert not _is_hop((1000.0, None, None), 1066.7, None, None, [])


def test_hop_splits_the_sequence_and_stops_a_fake_layup():
    ring, ball = _hop_ring()
    glued = detect_live_actions(ring, ball, student_ids=["stu_01"], split_hops=False)
    # without the split, B's shot right after the hop "travelled" 1200 px → a layup
    assert any(c["action_type"] == "layup" for c in glued)
    stats: dict = {}
    split = detect_live_actions(ring, ball, student_ids=["stu_01"], stats=stats)
    assert stats["hops"] == {("stu_01", 201)}
    assert split and all(c["action_type"] == "free_throw" for c in split)
    rel = sorted(round(c["release_ms"]) for c in split)
    assert len(rel) == 2 and rel[0] < 200 * 66.7 < rel[1]
    for c in split:  # no action spans the hop
        assert c["end_ms"] < 200 * 66.7 or c["start_ms"] >= 200 * 66.7


def _away_ring(away_ms):
    """stu_01 (track 1) stands at x=300, is out of the picture for ``away_ms``, comes back at
    x=1500 as track 2 and shoots there. Nobody else is ever seen, so it is no change of person."""
    ring, ball = TimestampRingBuffer(capacity_ms=60_000), TimestampRingBuffer(capacity_ms=60_000)
    for i in range(320):
        back = i >= 200
        p = _person("stu_01", 2 if back else 1, 1500.0 if back else 300.0, i, peak=230 <= i <= 236)
        ring.push(i * 66.7 + (away_ms if back else 0.0), i + 1, {"persons": [p]})
    return ring, ball


def test_an_absence_splits_the_sequence():
    ring, ball = _away_ring(20_000.0)
    glued = detect_live_actions(ring, ball, student_ids=["stu_01"], split_hops=False)
    # without the cut: one "layup" from before the absence to the shot after it
    assert any(c["action_type"] == "layup" and c["end_ms"] - c["start_ms"] > 20_000 for c in glued)
    stats: dict = {}
    split = detect_live_actions(ring, ball, student_ids=["stu_01"], stats=stats)
    assert stats == {"gaps": {("stu_01", 201)}}
    shots = [c for c in split if c["release_ms"] is not None]
    assert [c["action_type"] for c in shots] == ["free_throw"]
    assert shots[0]["start_ms"] >= 200 * 66.7 + 20_000.0
    # a few frames without a match (0.5 s) are not an absence
    ring, ball = _away_ring(0.0)
    items = [it for it in ring.snapshot() if not 100 <= it.frame_idx < 107]
    stats = {}
    detect_live_actions([it for it in items if it.frame_idx <= 200], ball, student_ids=["stu_01"], stats=stats)
    assert stats == {}


def test_one_release_is_reported_once():
    layup = {"student_id": "stu_01", "action_type": "layup", "release_ms": 10_000.0, "start_ms": 7_000.0}
    again = {"student_id": "stu_01", "action_type": "free_throw", "release_ms": 10_066.0, "start_ms": 9_000.0}
    assert not is_new_action(again, [layup])  # the same shot, classified again with fewer frames
    assert is_new_action({**again, "student_id": "stu_02"}, [layup])
    assert is_new_action({**again, "release_ms": 11_700.0}, [layup])
    # a breakthrough has no release: only its own type counts
    drive = {"student_id": "stu_01", "action_type": "triple_threat", "release_ms": None, "start_ms": 10_000.0}
    assert is_new_action(drive, [layup]) and is_new_action(layup, [drive])
    assert not is_new_action({**drive, "start_ms": 10_500.0}, [drive])


def test_split_with_cache_and_window_matches_without_cache():
    ring, ball = _hop_ring()
    cache = ActionDetectCache()
    for _ in range(3):
        a = detect_live_actions(ring, ball, student_ids=["stu_01"], cache=cache, window_ms=15_000)
        b = detect_live_actions(ring, ball, student_ids=["stu_01"], window_ms=15_000)
        assert a == b
    assert all(isinstance(k, tuple) for k in cache._memo)  # two pieces → per-piece entries
    # once the ring holds one person only again, per-piece entries are dropped
    one, _ = _hop_ring(hop_at=1000)
    detect_live_actions(one, ball, student_ids=["stu_01"], cache=cache, window_ms=15_000)
    assert list(cache._memo) == ["stu_01"]


def test_parse_action_types():
    assert parse_action_types(None) is None
    assert parse_action_types("") is None
    assert parse_action_types("all") is None
    assert parse_action_types([]) is None
    assert parse_action_types("free_throw") == {"free_throw"}
    assert parse_action_types("shot, layup") == {"free_throw", "jump_shot", "layup"}
    assert parse_action_types(["罚篮", "突破"]) == {"free_throw", "triple_threat"}
    assert parse_action_types("投篮，传球") == {"free_throw", "jump_shot", "pass"}
    with pytest.raises(ValueError):
        parse_action_types("freethrow")


def test_fit_action_type():
    ft = frozenset({"free_throw"})
    assert fit_action_type("layup", None) == "layup"
    assert fit_action_type("free_throw", ft) == "free_throw"
    assert fit_action_type("jump_shot", ft) == "free_throw"
    assert fit_action_type("free_throw", frozenset({"jump_shot"})) == "jump_shot"
    assert fit_action_type("layup", ft) is None
    assert fit_action_type("triple_threat", ft) is None
    assert fit_action_type("jump_shot", frozenset({"layup"})) is None


def test_allowed_types_filter_and_skip_detectors():
    ring, ball = _hop_ring()
    glued = detect_live_actions(ring, ball, student_ids=["stu_01"], split_hops=False,
                                allowed_types=frozenset({"free_throw"}))
    assert glued and all(c["action_type"] == "free_throw" for c in glued)  # the fake layup is dropped
    assert not detect_live_actions(ring, ball, student_ids=["stu_01"],
                                   allowed_types=frozenset({"triple_threat", "pass"})) or all(
        c["action_type"] in ("triple_threat", "pass")
        for c in detect_live_actions(ring, ball, student_ids=["stu_01"],
                                     allowed_types=frozenset({"triple_threat", "pass"})))


def test_allowed_types_on_a_busy_ring():
    from tests.test_live_action_equivalence import _rings

    pose, ball, _ = _rings(1, 240, as_list=False)
    every = detect_live_actions(pose, ball)
    assert every and {c["action_type"] for c in every} <= {"free_throw", "jump_shot"}
    assert detect_live_actions(pose, ball, allowed_types=parse_action_types("shot")) == every
    assert detect_live_actions(pose, ball, allowed_types=frozenset({"pass"})) == []  # no release search at all
