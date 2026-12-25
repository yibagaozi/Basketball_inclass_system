"""The teacher is enrolled with the class and marked as staff: matched like everyone else
(so they are not taken for a student) but never given actions."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.identity.enrollment import STAFF_FILE, read_staff_ids, write_staff_ids
from src.streaming.live_action import ActionDetectCache, detect_live_actions
from src.streaming.live_engine import LiveEngine
from tests.test_live_action_hops import _hop_ring

ROOT = Path(__file__).resolve().parents[1]


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_staff_file_roundtrip(tmp_path):
    assert read_staff_ids(tmp_path) == frozenset()
    p = write_staff_ids(tmp_path, ["stu_05", "stu_02", "stu_05", ""])
    assert p.name == STAFF_FILE and json.loads(p.read_text(encoding="ascii")) == {"staff_ids": ["stu_02", "stu_05"]}
    assert read_staff_ids(tmp_path) == {"stu_02", "stu_05"}
    p.write_bytes('\ufeff{"staff_ids": ["stu_07"]}'.encode("utf-8"))  # written by another program, with a BOM
    assert read_staff_ids(tmp_path) == {"stu_07"}
    p.write_text('["stu_08"]', encoding="utf-8")
    assert read_staff_ids(tmp_path) == {"stu_08"}
    for bad in ('{"staff_ids": "stu_01"}', "{oops"):
        p.write_text(bad, encoding="utf-8")
        with pytest.raises(ValueError):
            read_staff_ids(tmp_path)
    write_staff_ids(tmp_path, [])
    assert not p.exists() and read_staff_ids(tmp_path) == frozenset()


def test_detection_skips_staff_and_does_not_fall_back_to_others():
    # stu_01 stays on A and shoots at frame 100; B (no id) shoots at frame 230
    ring, ball = _hop_ring(hop_at=10_000)
    plain = detect_live_actions(ring, ball)
    assert plain and {c["student_id"] for c in plain} == {"stu_01"}
    # the only identified person is the teacher → nothing, not B's shot as an unidentified action
    assert detect_live_actions(ring, ball, exclude_ids=frozenset({"stu_01"})) == []
    cache = ActionDetectCache()
    assert detect_live_actions(ring, ball, cache=cache, window_ms=15_000, exclude_ids=frozenset({"stu_01"})) == []
    # unmarked while running: the cache does not hide the student's actions
    again = detect_live_actions(ring, ball, cache=cache, window_ms=15_000)
    assert [c["release_ms"] for c in again] == [c["release_ms"] for c in plain]
    # someone else marked → the student is unaffected
    other = detect_live_actions(ring, ball, exclude_ids=frozenset({"stu_09"}))
    assert [c["release_ms"] for c in other] == [c["release_ms"] for c in plain]


def test_live_engine_picks_up_staff_changes(tmp_path):
    events, errors = [], []
    eng = SimpleNamespace(
        _staff_path=tmp_path / STAFF_FILE, _staff_stamp=None, _staff_checked=0.0, staff_ids=frozenset(),
        metrics=SimpleNamespace(event=lambda kind, **kw: events.append((kind, kw))),
        _log_error=lambda kind, exc, **kw: errors.append(kind),
    )
    refresh = lambda force=False: LiveEngine._refresh_staff(eng, force=force)  # noqa: E731
    refresh(force=True)
    assert eng.staff_ids == frozenset() and not events
    write_staff_ids(tmp_path, ["stu_03"])
    refresh()  # checked at most every 2 s
    assert eng.staff_ids == frozenset()
    eng._staff_checked = 0.0
    refresh()
    assert eng.staff_ids == {"stu_03"} and events == [("staff_changed", {"force": True, "staff_ids": ["stu_03"]})]
    eng._staff_checked = 0.0
    refresh()  # unchanged file → not re-read, no event
    assert len(events) == 1
    (tmp_path / STAFF_FILE).write_text("{broken", encoding="utf-8")
    eng._staff_checked = 0.0
    refresh()  # a broken file keeps the last good list
    assert eng.staff_ids == {"stu_03"} and errors == ["staff_error"]
    (tmp_path / STAFF_FILE).unlink()
    eng._staff_checked = 0.0
    refresh()
    assert eng.staff_ids == frozenset() and events[-1] == ("staff_changed", {"force": True, "staff_ids": []})


def _gallery(data: Path, lesson: str, ids, *, preview=True) -> Path:
    g = data / "enrollment" / lesson
    for sid in ids:
        (g / sid).mkdir(parents=True)
        np.save(g / sid / "face_000.npy", np.ones(4, np.float32))
        np.save(g / sid / "body_000.npy", np.ones(4, np.float32))
        (g / sid / "meta.json").write_text(json.dumps({"display_name": sid, "global_id": f"g_{sid}"}, indent=2))
        if preview:
            (data / "outputs" / "live" / lesson / "enroll_preview").mkdir(parents=True, exist_ok=True)
            (data / "outputs" / "live" / lesson / "enroll_preview" / f"{sid}.jpg").write_bytes(b"jpg")
    live = data / "outputs" / "live" / lesson
    live.mkdir(parents=True, exist_ok=True)
    (live / "enrollment.json").write_text(json.dumps({"session_id": lesson, "student_ids": list(ids),
                                                      "enroll_camera": "cam_03"}), encoding="utf-8")
    return g


def test_run_live_ws_staff_command_and_reenroll(tmp_path, monkeypatch, capsys):
    rl = _load("run_live_ws_t", ROOT / "scripts" / "run_live_ws.py")
    monkeypatch.setattr(rl, "SRC_ROOT", tmp_path)
    data = tmp_path / "data"
    g = _gallery(data, "L1", ["stu_00", "stu_01", "stu_02"])
    doc_p = data / "outputs" / "live" / "L1" / "enrollment.json"
    ns = lambda *ids, remove=False, clear=False: argparse.Namespace(  # noqa: E731
        session="L1", ids=list(ids), remove=remove, clear=clear)

    rl.cmd_staff(ns("stu_02"))
    assert read_staff_ids(g) == {"stu_02"}
    doc = json.loads(doc_p.read_text(encoding="utf-8"))
    assert doc["staff_ids"] == ["stu_02"] and doc["student_ids"] == ["stu_00", "stu_01", "stu_02"]
    assert doc["enroll_camera"] == "cam_03"  # the rest of the file is kept
    with pytest.raises(SystemExit):
        rl.cmd_staff(ns("stu_09"))
    rl.cmd_staff(ns())  # show only
    assert "stu_02" in capsys.readouterr().out
    rl.cmd_staff(ns("stu_02", remove=True))
    assert read_staff_ids(g) == frozenset() and not (g / STAFF_FILE).exists()
    assert json.loads(doc_p.read_text(encoding="utf-8"))["staff_ids"] == []

    # a teacher added as staff_01 survives a re-enrollment; re-enrolled ids lose their mark
    (g / "staff_01").mkdir()
    write_staff_ids(g, ["stu_01", "staff_01"])
    left = rl._staff_after_enroll("L1", ["stu_00", "stu_01"])
    assert left == {"staff_01"} and read_staff_ids(g) == {"staff_01"}
    assert "stu_01" in capsys.readouterr().out
    meta = rl._write_enrollment_doc("L1", {"session_id": "L1", "student_ids": ["stu_00", "stu_01"]}, left)
    doc = json.loads(meta.read_text(encoding="utf-8"))
    assert doc["student_ids"] == ["stu_00", "stu_01", "staff_01"] and doc["staff_ids"] == ["staff_01"]

    (g / STAFF_FILE).write_text("{broken", encoding="utf-8")
    with pytest.raises(SystemExit):
        rl.cmd_staff(ns("stu_00"))
    rl.cmd_staff(ns(clear=True))
    assert not (g / STAFF_FILE).exists()


def test_gallery_edit_staff_commands(tmp_path, monkeypatch, capsys):
    ge = _load("gallery_edit_t", ROOT / "gallery_edit.py")
    monkeypatch.chdir(tmp_path)
    data = Path("data")
    g = _gallery(data, "L1", ["stu_00", "stu_01", "stu_02"])
    doc_p = data / "outputs" / "live" / "L1" / "enrollment.json"

    ge.cmd_staff("L1", ["stu_02"], True)
    assert read_staff_ids(g) == {"stu_02"}
    assert json.loads(doc_p.read_text(encoding="utf-8"))["staff_ids"] == ["stu_02"]
    ge.cmd_list("L1")
    out = capsys.readouterr().out
    assert "其中教师 1" in out and any(line.startswith("stu_02") and "教师" in line for line in out.splitlines())
    with pytest.raises(SystemExit):  # a teacher and a student are never merged
        ge.cmd_merge("L1", "stu_01", ["stu_02"])
    with pytest.raises(SystemExit):
        ge.cmd_staff("L1", ["stu_09"], True)

    # the teacher was enrolled alone (session T, one person) → copied in as staff_01
    t = _gallery(data, "T", ["stu_00"])
    (t / "stu_00" / "meta.json").write_bytes(b'{\n  "display_name": "stu_00",\n  "source": "C:\\\\\xd2\\\\a.mkv"\n}')
    ge.cmd_add_staff("L1", "T", None)
    assert (g / "staff_01" / "face_000.npy").is_file()
    assert b'"display_name": "staff_01"' in (g / "staff_01" / "meta.json").read_bytes()  # other bytes untouched
    assert b"\xd2" in (g / "staff_01" / "meta.json").read_bytes()
    assert (data / "outputs" / "live" / "L1" / "enroll_preview" / "staff_01.jpg").is_file()
    assert read_staff_ids(g) == {"stu_02", "staff_01"}
    doc = json.loads(doc_p.read_text(encoding="utf-8"))
    assert doc["student_ids"][-1] == "staff_01" and doc["staff_ids"] == ["staff_01", "stu_02"]
    ge.cmd_add_staff("L1", "T", "stu_00")
    assert (g / "staff_02").is_dir()

    ge.cmd_delete("L1", ["stu_02"])  # deleting a teacher drops the mark too
    assert read_staff_ids(g) == {"staff_01", "staff_02"}
    ge.cmd_merge("L1", "staff_01", ["staff_02"])  # two copies of the teacher
    assert read_staff_ids(g) == {"staff_01"} and not (g / "staff_02").exists()
    ge.cmd_staff("L1", ["staff_01"], False)
    assert not (g / STAFF_FILE).exists()
    backups = list((data / "enrollment_backup").iterdir())
    assert backups and all((b / "enrollment").is_dir() for b in backups)


def _teacher_entry(root: Path, rng, body, color, n=8) -> None:
    from tests.test_tracker_equivalence import _color, _unit

    d = root / "staff_01"
    d.mkdir(parents=True)
    for k in range(n):
        np.save(d / f"body_{k:03d}.npy", _unit(rng, base=body, noise=0.04))
        np.save(d / f"color_{k:03d}.npy", _color(rng, color))
    write_staff_ids(root, ["staff_01"])


def test_the_teacher_changes_no_student_decision(tmp_path, monkeypatch):
    """Enrolling the teacher only ever turns a match into the teacher, and only a clear one."""
    import src.identity.tracker as trk
    from src.identity.enrollment import EnrollmentGallery
    from tests.test_tracker_equivalence import _color, _make_gallery, _query, _unit

    rng = np.random.default_rng(11)
    g, protos = _make_gallery(tmp_path, monkeypatch, rng, n=12, name="lesson")
    queries = [_query(rng, protos) for _ in range(400)]
    before = [trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"))._match_gallery(*q) for q in queries]

    tb, tc = _unit(rng), _color(rng)
    _teacher_entry(g.root, rng, tb, tc)
    t = trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"))
    assert "staff_01" not in t._ensure_color_prior().prototypes  # clothing weights: students only
    after = [t._match_gallery(*q) for q in queries]
    assert all(a == b or a[0] == "staff_01" for a, b in zip(after, before))
    teacher_q = [(None, _unit(rng, base=tb, noise=0.07), 0.0, _color(rng, tc)) for _ in range(100)]
    got = [t._match_gallery(*q) for q in teacher_q]
    assert sum(r[0] == "staff_01" for r in got) >= 80
    assert all(r[4] <= 0.45 and r[3] in ("high", "medium") for r in got + after if r[0] == "staff_01")

    cfg = {**trk._identity_cfg(), "staff_margin": 2.0}  # a teacher never clear enough: nothing changes
    monkeypatch.setattr(trk, "_identity_cfg", lambda: cfg)
    t2 = trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"))
    assert [t2._match_gallery(*q) for q in queries] == before
    assert not any(t2._match_gallery(*q)[0] == "staff_01" for q in teacher_q)


def test_a_teacher_entry_like_a_student_takes_nobody_from_them(tmp_path, monkeypatch):
    """A teacher entry that looks like stu_03 (wrong samples) must not take stu_03's place."""
    import src.identity.tracker as trk
    from src.identity.enrollment import EnrollmentGallery
    from tests.test_tracker_equivalence import _make_gallery, _query

    rng = np.random.default_rng(5)
    g, protos = _make_gallery(tmp_path, monkeypatch, rng, n=10, name="lesson")
    fb, bb, cb = protos["stu_03"]
    queries = [_query(rng, {"stu_03": protos["stu_03"]}) for _ in range(150)]
    before = [trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"))._match_gallery(*q) for q in queries]
    _teacher_entry(g.root, rng, bb, cb)
    after = [trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"))._match_gallery(*q) for q in queries]
    assert sum(a[0] == "stu_03" for a in after) >= sum(b[0] == "stu_03" for b in before) - 5
    assert all(a == b or a[0] == "staff_01" for a, b in zip(after, before))


def test_staff_sample_date(tmp_path, monkeypatch):
    from src import config
    from src.identity.enrollment import recording_date, staff_sample_date

    assert recording_date(r"data\sessions\909104f8\20261009083705_cam_03.mkv") == "2026-10-09"
    assert recording_date("/x/20261120130200_cam_01_fixed.mkv") == "2026-11-20"
    assert recording_date("rtsp://10.0.0.1/cam_01") is None and recording_date(None) is None
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    d = tmp_path / "g" / "staff_01"
    d.mkdir(parents=True)
    assert staff_sample_date(tmp_path / "g", "staff_01") is None  # no samples, no meta
    np.save(d / "body_000.npy", np.zeros(4))
    os.utime(d / "body_000.npy", (1_795_000_000, 1_795_000_000))
    assert staff_sample_date(tmp_path / "g", "staff_01") == time.strftime("%Y-%m-%d", time.localtime(1_795_000_000))
    # an entry made by add-staff before it stored the day: through its diagnosis
    (d / "meta.json").write_text(json.dumps({"diag": "rvtest2"}), encoding="utf-8")
    run = tmp_path / "data" / "outputs" / "diag" / "rvtest2"
    run.mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"files": {"cam_03": "s/20261009083705_cam_03.mkv"}}), encoding="utf-8")
    assert staff_sample_date(tmp_path / "g", "staff_01") == "2026-10-09"
    (d / "meta.json").write_text(json.dumps({"source": "s/20260918080300_cam_01.mkv"}), encoding="utf-8")
    assert staff_sample_date(tmp_path / "g", "staff_01") == "2026-09-18"
    (d / "meta.json").write_text(json.dumps({"diag": "rvtest2", "lesson_date": "2026-11-06"}), encoding="utf-8")
    assert staff_sample_date(tmp_path / "g", "staff_01") == "2026-11-06"


def test_on_another_day_the_teacher_needs_the_face(tmp_path, monkeypatch):
    """The teacher's clothes of one day must not take students of another day."""
    import src.identity.tracker as trk
    from src.identity.enrollment import EnrollmentGallery
    from tests.test_tracker_equivalence import _color, _make_gallery, _query, _unit

    rng = np.random.default_rng(23)
    g, protos = _make_gallery(tmp_path, monkeypatch, rng, n=12, name="lesson")
    tb, tc, tf = _unit(rng), _color(rng), _unit(rng)
    dressed_alike = [(None, _unit(rng, base=tb, noise=0.07), 0.0, _color(rng, tc)) for _ in range(60)]
    queries = [_query(rng, protos) for _ in range(150)] + dressed_alike
    before = [trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"))._match_gallery(*q) for q in queries]
    _teacher_entry(g.root, rng, tb, tc)
    d = g.root / "staff_01"
    for k in range(3):
        np.save(d / f"face_{k:03d}.npy", _unit(rng, base=tf, noise=0.03))
    (d / "meta.json").write_text(json.dumps({"lesson_date": "2026-10-09"}), encoding="utf-8")

    def match(day, qs):
        t = trk.FaceBodyTracker(gallery=EnrollmentGallery("lesson"), lesson_date=day)
        return [t._match_gallery(*q) for q in qs]

    assert sum(r[0] == "staff_01" for r in match("2026-10-09", dressed_alike)) >= 50  # the same day: as before
    assert match(None, queries) == match("2026-10-09", queries)  # day unknown: as before
    # another day, no face: as if the teacher were not enrolled (up to float32 rounding)
    other = match("2026-11-20", queries)
    assert [(r[0], r[3]) for r in other] == [(r[0], r[3]) for r in before]
    assert np.allclose([(r[1], r[2], r[4]) for r in other], [(r[1], r[2], r[4]) for r in before], atol=1e-5)
    with_face = [(_unit(rng, base=tf, noise=0.03), q[1], 0.2, q[3]) for q in dressed_alike]
    assert sum(r[0] == "staff_01" for r in match("2026-11-20", with_face)) >= 50
    other_face = [(_unit(rng), q[1], 0.2, q[3]) for q in dressed_alike]
    assert not any(r[0] == "staff_01" for r in match("2026-11-20", other_face))
