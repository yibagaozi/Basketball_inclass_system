"""Track association: a track never takes a detection far from where its person can be."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

import src.identity.tracker as trk
from src.identity.association import GateParams, assign, covered_share, new_velocity, predict
from src.identity.enrollment import EnrollmentGallery


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def tracker(monkeypatch):
    def make(mode: str = "gated", **gate):
        monkeypatch.setattr("src.config.DATA", Path(tempfile.mkdtemp()))
        cfg = {**trk._identity_cfg(), "track_association": mode, "track_gate": gate}
        monkeypatch.setattr(trk, "_identity_cfg", lambda: cfg)
        return trk.FaceBodyTracker(gallery=EnrollmentGallery("none"))
    return make


def _box(cx, cy=500.0, h=300.0, w=110.0):
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


# two people 1300 px apart whose body features are about as alike as two students' (cos 0.45)
A_EMB = _unit([1.0, 0.0, 0.0])
B_EMB = _unit([0.45, np.sqrt(1 - 0.45 ** 2), 0.0])


def _det(cx, emb):
    return {"bbox": _box(cx), "body_emb": emb, "alpha": 0.0}


def _owner(tracks, det):
    return next(t.track_id for t in tracks if t.bbox is det["bbox"])


@pytest.mark.parametrize("mode", ["legacy", "gated"])
def test_one_missed_detection_does_not_hand_a_track_to_someone_far_away(tracker, mode):
    t = tracker(mode)
    for _ in range(5):
        tracks = t.update([_det(100, A_EMB), _det(1400, B_EMB)])
    a_id, b_id = (tr.track_id for tr in sorted(tracks, key=lambda x: x.bbox[0]))
    b = _det(1400, B_EMB)
    tracks = t.update([b])  # A not detected for one frame
    if mode == "legacy":  # 2.2.0: A's track (created first) takes B, 1300 px away
        assert _owner(tracks, b) == a_id
    else:
        assert _owner(tracks, b) == b_id
        a = _det(103, A_EMB)
        tracks = t.update([a, _det(1400, B_EMB)])
        assert _owner(tracks, a) == a_id  # A back: its own track again


def test_two_people_crossing_keep_their_tracks(tracker):
    """A walks right, B walks left; at the crossing the detector sees one box for 3 frames."""
    t = tracker()
    xa, xb, v = 300.0, 900.0, 20.0  # 0.07 body heights per frame
    ids = None
    for f in range(30):
        pa, pb = xa + v * f, xb - v * f
        if abs(pa - pb) < 60:
            dets = [{"bbox": _box((pa + pb) / 2), "alpha": 0.0}]
        else:
            dets = [{"bbox": _box(pa), "alpha": 0.0}, {"bbox": _box(pb), "alpha": 0.0}]
        tracks = t.update(dets)
        live = {tr.track_id: tr.bbox for tr in tracks if tr.age == 0}
        if f == 0:
            ids = {"A": min(live, key=lambda k: live[k][0]), "B": max(live, key=lambda k: live[k][0])}
    assert set(live) == set(ids.values())  # nobody got a new track
    assert live[ids["A"]][0] > live[ids["B"]][0]  # and they came out on the far sides


def test_occluded_detection_is_not_averaged_into_the_track(tracker):
    t = tracker()
    t.update([{"bbox": _box(500), "body_emb": A_EMB, "alpha": 0.0}])
    other = _unit([0.0, 0.0, 1.0])
    # someone stands in front: the crop shows mostly them
    tracks = t.update([{"bbox": _box(505), "body_emb": other, "alpha": 0.0},
                       {"bbox": _box(540, cy=520), "body_emb": other, "alpha": 0.0}])
    me = next(tr for tr in tracks if tr.track_id == 1)
    assert me.age == 0 and np.allclose(me.body_emb, A_EMB)


def test_lost_track_is_not_relinked_to_someone_who_looks_different(tracker):
    t = tracker()
    for _ in range(3):
        t.update([_det(500, A_EMB)])
    for _ in range(3):
        t.update([])  # A gone for 3 frames
    stranger = _det(560, _unit([0.0, 0.2, 1.0]))  # cos 0 with A, inside the gate
    tracks = t.update([stranger])
    assert _owner(tracks, stranger) != 1
    t2 = tracker()
    for _ in range(3):
        t2.update([_det(500, A_EMB)])
    for _ in range(3):
        t2.update([])
    a = _det(560, A_EMB)
    assert _owner(t2.update([a]), a) == 1


def test_skipped_frames_widen_the_gate(tracker):
    """Live inference falling behind: with timestamps, 4 frames' motion is allowed."""
    for ts, same in ((True, True), (False, False)):
        t = tracker()
        for f in range(4):  # moving 0.2 body heights per frame, seen every frame
            t.update([{"bbox": _box(500 + 60 * f), "alpha": 0.0}], ts_ms=f * 66.7 if ts else None)
        far = {"bbox": _box(500 + 60 * 3 + 4 * 60 + 200), "alpha": 0.0}  # 4 frames later, a bit off the prediction
        tracks = t.update([far], ts_ms=7 * 66.7 if ts else None)
        assert (_owner(tracks, far) == 1) is same


def test_association_helpers():
    p = GateParams.from_cfg({"track_gate": {"base": 0.4}})
    assert p.base == 0.4 and p.max == GateParams().max
    assert p.gate(1) == 0.4 and p.gate(100) == p.max
    assert covered_share([[0, 0, 10, 10], [5, 0, 20, 10]]) == [0.5, pytest.approx(1 / 3)]
    vx, vy = new_velocity(_box(0), _box(1000), (0.0, 0.0), 1, first=True)  # capped at sprint speed
    assert np.hypot(vx, vy) == pytest.approx(0.35 * 300)
    assert predict(_box(100), (10.0, 0.0), 3)[0] == pytest.approx(130)
    assert predict(_box(100), (10.0, 0.0), 50)[0] == pytest.approx(180)  # extrapolated 8 frames at most
    cost = np.array([[1.0, 0.2], [0.1, np.inf]])
    assert sorted(assign(cost)) == [(0, 1), (1, 0)]
    assert assign(np.full((2, 2), np.inf)) == []
