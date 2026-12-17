"""scripts/verify_day_enroll.py: decision rule, read-only cross-class link, labels scoring, compare, build loop."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.config as config
import src.identity.global_registry as gr

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(7)


def _load():
    spec = importlib.util.spec_from_file_location("verify_day_enroll", ROOT / "scripts" / "verify_day_enroll.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def _person(base_face, base_body, n=4, noise=0.15):
    return {
        "face": [_unit(base_face + noise * RNG.standard_normal(512)) for _ in range(n)] if base_face is not None else [],
        "body": [_unit(base_body + noise * RNG.standard_normal(512)) for _ in range(n)],
        "color": [],
        "meta": {},
    }


CFG = {"face_match_threshold": 0.52, "ambiguity_margin": 0.05, "centroid_weight": 0.6}


def test_decide_mirrors_registry_rule():
    m = _load()
    assert m.decide([], 0.52, 0.05)[0] == "no_face"
    assert m.decide([("a", 0.70), ("b", 0.40)], 0.52, 0.05)[:2] == ("match", "a")
    assert m.decide([("a", 0.70), ("b", 0.68)], 0.52, 0.05)[0] == "ambiguous"
    assert m.decide([("a", 0.45), ("b", 0.10)], 0.52, 0.05)[0] == "new"
    assert m.decide([("a", 0.60)], 0.52, 0.05)[0] == "match"  # single student: second = 0


def test_link_rows_match_new_conflict_and_cross_day_body():
    m = _load()
    faces = {k: RNG.standard_normal(512) for k in "ABC"}
    bodies = {k: RNG.standard_normal(512) for k in "ABC"}
    ref = {f"stu_{k}": _person(faces[k], bodies[k]) for k in "ABC"}
    day = {
        "d0": _person(faces["A"], RNG.standard_normal(512)),  # same face, other clothes
        "d1": _person(RNG.standard_normal(512), bodies["C"]),  # stranger dressed like C
        "d2": _person(None, bodies["B"]),
        "d3": _person(faces["B"], bodies["B"]),
        "d4": _person(faces["B"], RNG.standard_normal(512)),
    }
    rows = {r["day"]: r for r in m.link_rows(day, ref, CFG)}
    assert rows["d0"]["decision"] == "match" and rows["d0"]["pred"] == "stu_A"
    assert rows["d0"]["body_to_pred"] < 0.3  # changed clothes → body does not carry over
    assert rows["d1"]["decision"] == "new" and rows["d1"]["body_best"] == "stu_C"
    assert rows["d2"]["decision"] == "no_face" and rows["d2"]["pred"] is None
    assert rows["d3"]["pred"] == rows["d4"]["pred"] == "stu_B"
    assert rows["d3"]["conflict"] and rows["d4"]["conflict"] and not rows["d0"]["conflict"]
    # identical to what GlobalFaceRegistry would score
    want = gr.face_match_score(day["d0"]["face"], ref["stu_A"]["face"], centroid_weight=0.6)
    assert rows["d0"]["score"] == pytest.approx(want, abs=1e-4)


def test_score_labels():
    m = _load()
    rows = [
        {"day": "a", "decision": "match", "pred": "s1", "top3": [("s1", .7)]},
        {"day": "b", "decision": "match", "pred": "s1", "top3": [("s1", .7)]},
        {"day": "c", "decision": "new", "pred": "s3", "top3": [("s3", .4), ("s4", .3)]},
        {"day": "d", "decision": "ambiguous", "pred": "s5", "top3": [("s5", .6), ("s6", .58)]},
        {"day": "e", "decision": "new", "pred": "s7", "top3": [("s7", .3)]},
        {"day": "f", "decision": "match", "pred": "s8", "top3": [("s8", .6)]},
        {"day": "g", "decision": "match", "pred": "s9", "top3": [("s9", .6)]},
    ]
    labels = {"a": "s1", "b": "s2", "c": "s4", "d": "s5", "e": "none", "f": "none", "g": "bad"}
    c = m.score_labels(rows, labels)["counts"]
    assert c == {"correct": 1, "wrong_link": 2, "missed_in_top3": 1, "missed_in_top1": 1,
                 "correct_new": 1, "skipped": 1}


def test_person_crop_uses_green_box(tmp_path):
    m = _load()
    img = np.full((720, 1280, 3), 90, np.uint8)
    cv2.putText(img, "stu_00", (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 2)
    cv2.rectangle(img, (600, 200), (700, 500), (0, 255, 0), 3)
    p = tmp_path / "stu_00.jpg"
    cv2.imwrite(str(p), img)
    crop = m._person_crop(p)
    assert 300 <= crop.shape[0] <= 380 and 100 <= crop.shape[1] <= 150
    assert m._person_crop(tmp_path / "missing.jpg") is None


def _tracks(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _cand(*items):
    return [{"sid": s, "score": sc, "face": f, "body": b, "color": c} for s, sc, f, b, c in items]


def test_tracks_metrics_and_compare(tmp_path):
    m = _load()
    rows = [
        {"cam": "cam_01", "t": 0.0, "track_id": 1, "student_id": "s1", "confidence": "high",
         "candidates": _cand(("s1", .9, .5, .8, .8), ("s2", .5, .1, .3, .7))},
        {"cam": "cam_01", "t": 60.0, "track_id": 1, "student_id": "s1", "confidence": "sticky",
         "candidates": _cand(("s2", .7, .2, .6, .8), ("s1", .69, .3, .5, .8))},
        {"cam": "cam_02", "t": 30.0, "track_id": 2, "student_id": None, "confidence": None,
         "candidates": _cand(("s2", .6, None, .7, .6), ("s1", .58, None, .6, .6))},
    ]
    p = tmp_path / "a" / "tracks.jsonl"
    _tracks(p, rows)
    x = m.tracks_metrics(p)
    assert x["records"] == 3 and x["tracks"] == 2
    assert x["identified"] == pytest.approx(2 / 3)
    assert x["near_tie_lt_0.03"] == pytest.approx(2 / 3)
    assert x["sticky"] == 0.5 and x["high"] == 0.5
    assert x["assigned_eq_top1"] == 0.5 and x["fresh_eq_body_best"] == 1.0
    assert x["hub_sid"] == "s2" and x["hub_top1_share"] == pytest.approx(2 / 3)
    assert x["tracks_per_min"] == pytest.approx(2.0)
    table = m.compare_table([p, p], ["a", "b"])
    assert "| 识别中 sticky（沿用） | 50% | 50% |" in table


def _write_gallery(root: Path, session: str, people: dict):
    for sid, d in people.items():
        sd = root / "enrollment" / session / sid
        sd.mkdir(parents=True)
        for kind in ("face", "body"):
            for i, e in enumerate(d[kind]):
                np.save(sd / f"{kind}_{i:03d}.npy", e)
        prev = root / "outputs" / "live" / session / "enroll_preview"
        prev.mkdir(parents=True, exist_ok=True)
        img = np.full((360, 640, 3), 80, np.uint8)
        cv2.rectangle(img, (280, 60), (360, 330), (0, 255, 0), 3)
        cv2.imwrite(str(prev / f"{sid}.jpg"), img)


def test_cmd_link_end_to_end_with_labels(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.setattr(m, "DATA", tmp_path)
    faces = {k: RNG.standard_normal(512) for k in "AB"}
    _write_gallery(tmp_path, "ref", {f"stu_{k}": _person(faces[k], RNG.standard_normal(512)) for k in "AB"})
    _write_gallery(tmp_path, "day", {
        "stu_00": _person(faces["B"], RNG.standard_normal(512)),
        "stu_01": _person(RNG.standard_normal(512), RNG.standard_normal(512)),
    })
    ns = argparse.Namespace(ref="ref", day="day", labels=None, name="lk")
    m.cmd_link(ns)
    out = tmp_path / "outputs" / "diag" / "lk"
    assert (out / "link_sheets" / "stu_00.jpg").is_file() and (out / "link_sheets" / "stu_01.jpg").is_file()
    report = (out / "link_report.md").read_text(encoding="utf-8")
    assert "| stu_00 | 4 | match | stu_B |" in report and "下一步：人工标注" in report
    with (out / "labels.csv").open(encoding="utf-8-sig") as f:
        recs = list(csv.DictReader(f))
    assert [r["predicted"] for r in recs] == ["stu_B", recs[1]["predicted"]] and recs[1]["decision"] == "new"
    recs[0]["truth"], recs[1]["truth"] = "stu_B", "none"
    with (out / "labels.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)
    m.cmd_link(argparse.Namespace(ref="ref", day="day", labels=str(out / "labels.csv"), name="lk"))
    report = (out / "link_report.md").read_text(encoding="utf-8")
    assert "正确关联 1，**错误关联 0**" in report and "正确判为新人 1" in report
    # the read-only link never touched the global registry
    assert not (tmp_path / "identity").exists()


def test_disable_global_link(monkeypatch):
    m = _load()
    monkeypatch.setattr(gr, "get_global_registry_config", gr.get_global_registry_config)
    m._disable_global_link()
    assert gr.get_global_registry_config()["enabled"] is False
    assert gr.link_session_enrollment_to_global("whatever", []) == {
        "enabled": False, "session_id": "whatever", "mappings": []}


def test_cmd_build_window_and_no_global_link(tmp_path, monkeypatch):
    m = _load()
    import src.identity.sequential_enroll as se
    import src.streaming.live_identity as li

    monkeypatch.setattr(m, "DATA", tmp_path)
    monkeypatch.setattr(gr, "get_global_registry_config", gr.get_global_registry_config)
    video = tmp_path / "cam_02.avi"
    w = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for i in range(100):  # 10 s; frame i shows value i
        w.write(np.full((120, 160, 3), i, np.uint8))
    w.release()

    seen = []

    class FakeScan:
        def __init__(self, **kw):
            self.submitted = 0

        def submit(self, i, t, frame):
            self.submitted += 1
            seen.append((i, round(t, 2), int(frame[60, 80, 0])))

    def fake_finish(scan, session, expected, preview):
        assert gr.get_global_registry_config()["enabled"] is False
        assert session == "t_day" and expected == 3
        return ["stu_00", "stu_01"]

    monkeypatch.setattr(se, "StreamingFrontalScan", FakeScan)
    monkeypatch.setattr(li, "_finish_enrollment", fake_finish)
    m.cmd_build(argparse.Namespace(session="t_day", video=str(video), start="0:04", duration=3.0,
                                   expected_persons=3, sample_hz=2.0))
    assert len(seen) == 6  # 3 s at 2 Hz
    assert abs(seen[0][2] - 40) <= 3  # started at 4 s
    doc = json.loads((tmp_path / "outputs" / "live" / "t_day" / "enrollment.json").read_text(encoding="utf-8"))
    assert doc["student_ids"] == ["stu_00", "stu_01"] and doc["start_s"] == 4.0

    (tmp_path / "enrollment" / "t_day").mkdir(parents=True)
    (tmp_path / "enrollment" / "t_day" / "stu_00").mkdir()
    with pytest.raises(SystemExit):
        m.cmd_build(argparse.Namespace(session="t_day", video=str(video), start=None, duration=1.0,
                                       expected_persons=None, sample_hz=2.0))
