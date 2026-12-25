"""Post-class review: saved poses / pieces, offline action replay, cue rules port, cards, roster, server, build."""

from __future__ import annotations

import io
import json
import math
import shutil
import sys
import threading
import tracemalloc
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest

import src.config as config
from src.review import cards as C
from src.review import cues as Q
from src.review.roster import parse_roster, read_csv, read_rows, read_xlsx
from src.review.store import (
    DirectReader,
    FrameReader,
    PieceCollector,
    PoseWriter,
    load_pieces,
    match_track_ids,
    read_poses,
)

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ cue rules (port of the edge engine)


def _event(atype, phases, rows, conf=0.8):
    return {"action_type": atype, "confidence": conf,
            "phases": [{"name": n, "start_ms": a, "end_ms": b} for n, a, b in phases], "angles": rows}


def _row(t, **kw):
    base = {k: None for k in ("right_elbow", "left_elbow", "right_knee", "left_knee", "right_wrist",
                              "shooting_elbow", "shooting_wrist")}
    return {"t_ms": t, **base, **kw}


def test_bundled_checkpoints_match_edge_validity_rules():
    cat = Q.load_checkpoints()
    ids = {r["id"] for r in cat["rules"]}
    assert len(cat["rules"]) == 15 and cat["min_confidence"] == 0.35
    assert {"ft.load.knee", "safety.layup_landing_knee", "safety.trunk_lean"} <= ids
    assert Q.has_rules(cat, "free_throw") and Q.has_rules(cat, "layup")
    assert not Q.has_rules(cat, "pass")  # only the "*" rule matches: type-only judging


def test_load_from_edge_jar(tmp_path):
    jar = tmp_path / "edge.jar"
    with zipfile.ZipFile(jar, "w") as z:
        z.writestr(Q.JAR_ENTRY, "hoopshake:\n  edge:\n    rules:\n      minConfidence: 0.5\n      checkpoints:\n"
                                "        - id: x\n          action-type: jump_shot\n          phase: release\n"
                                "          metric: elbow_angle\n          min: 160\n          cue-low: 伸直\n"
                                "        - id: bad\n          action-type: jump_shot\n          phase: release\n"
                                "          metric: elbow_angle\n          min: 170\n          max: 100\n")
    cat = Q.load_checkpoints(jar)
    assert [r["id"] for r in cat["rules"]] == ["x"] and cat["min_confidence"] == 0.5


def test_evaluate_like_the_edge_engine():
    cat = Q.load_checkpoints()
    rows = [
        _row(100, right_knee=150.0, left_knee=120.0),  # load: knee = min = 120 → in band, cue-ok
        _row(150),  # load midpoint, but no angle at all: skipped, not chosen
        _row(300, shooting_elbow=80.0, right_elbow=10.0),  # set: shooting_elbow first → 80 in band, no cue-ok
        _row(500, right_elbow=150.0, shooting_wrist=170.0),  # release: elbow 150 < 160 → low; wrist ok
        _row(700, left_elbow=175.0),  # follow: in band, no cue-ok → nothing
    ]
    ev = _event("free_throw", [("load", 0, 200), ("set", 200, 400), ("release", 400, 600),
                               ("follow_through", 600, 800)], rows)
    got = Q.evaluate(cat, ev)
    by = {c["checkpoint"]: c for c in got["cues"]}
    assert set(by) == {"ft.load.knee", "ft.release.elbow", "ft.release.wrist"}
    assert by["ft.load.knee"]["kind"] == "praise" and by["ft.load.knee"]["value"] == 120.0
    assert by["ft.release.elbow"]["band"] == "low" and by["ft.release.elbow"]["kind"] == "correct"
    assert by["ft.release.elbow"]["text"].startswith("出手时肘没伸直")
    assert got["phasesWithAngles"] == 4
    # action confidence below min-confidence: nothing
    assert Q.evaluate(cat, {**ev, "confidence": 0.2})["cues"] == []
    # safety rule (layup finish knee < 100) is a safety cue
    lay = _event("layup", [("finish", 0, 100)], [_row(50, right_knee=90.0, right_elbow=170.0)])
    kinds = {c["checkpoint"]: c["kind"] for c in Q.evaluate(cat, lay)["cues"]}
    assert kinds == {"safety.layup_landing_knee": "safety", "lu.finish.elbow": "praise"} or \
        kinds == {"safety.layup_landing_knee": "safety"}


def test_representative_row_prefers_rows_with_angles_nearest_mid():
    rows = [_row(0, right_knee=1.0), _row(40, right_knee=2.0), _row(50), _row(60, right_knee=3.0)]
    assert Q.representative_row(rows, {"start_ms": 0, "end_ms": 100})["right_knee"] == 2.0  # 40 before 60 (tie)
    assert Q.representative_row(rows, {"start_ms": 200, "end_ms": 300}) is None


# ------------------------------------------------------------------ saved poses, read-ahead, pieces


def _skel(x, wrist_raise=0.0):
    k = np.zeros((133, 3), np.float32)
    k[:, 0] = x
    k[:, 2] = 0.9
    k[0, 1] = 220.0
    k[5, 1] = k[6, 1] = 250.0
    k[9, 1] = 300.0
    k[10, 1] = 280.0 - wrist_raise
    return k


def test_pose_roundtrip_and_track_ids(tmp_path):
    w = PoseWriter(tmp_path / "p.jsonl.gz")
    k = _skel(123.456)
    persons = [{"student_id": "stu_01", "global_id": None, "identity_confidence": "high", "score": 7.0,
                "bbox": [1.04, 2.0, 30.0, 90.0], "keypoints": k, "pose_source": "rtmw"},
               {"student_id": None, "score": 1.0, "bbox": [50.0, 2.0, 80.0, 90.0], "keypoints": None}]
    recs = [{"track_id": 4, "bbox": [1.0, 2.0, 30.0, 90.0]}, {"track_id": 9, "bbox": [50.0, 2.0, 80.0, 90.0]}]
    assert match_track_ids(persons, recs) == [4, 9]
    assert match_track_ids(persons[::-1], recs) == [9, 4]  # order differs: matched by box
    w.write("cam_03", 1.2345, 18, persons, [4, 9])
    w.close()
    raw = (tmp_path / "p.jsonl.gz").read_bytes()
    (tmp_path / "cut.jsonl.gz").write_bytes(raw[:-6])  # a killed run: truncated stream
    (tmp_path / "junk.jsonl.gz").write_bytes(raw + b"\x1f\x8b broken tail")
    assert len(list(read_poses(tmp_path / "junk.jsonl.gz"))) == 1
    assert len(list(read_poses(tmp_path / "cut.jsonl.gz"))) <= 1
    fr = list(read_poses(tmp_path / "p.jsonl.gz"))
    assert len(fr) == 1 and fr[0]["frame"] == 18 and fr[0]["t"] == pytest.approx(1.2345, abs=1e-3)
    p0, p1 = fr[0]["persons"]
    assert p0["track_id"] == 4 and p0["student_id"] == "stu_01" and p0["keypoints"].shape == (133, 3)
    assert np.allclose(p0["keypoints"][:, :2], k[:, :2], atol=0.05) and p1["keypoints"] is None


def _video(path, n=30, fps=15.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (64, 48))
    for i in range(n):
        w.write(np.full((48, 64, 3), i * 8 % 255, np.uint8))
    w.release()


def test_read_ahead_reads_the_same_frames(tmp_path):
    _video(tmp_path / "v.avi")
    for stride in (1, 3):
        a, b = DirectReader(cv2.VideoCapture(str(tmp_path / "v.avi")), stride), \
            FrameReader(cv2.VideoCapture(str(tmp_path / "v.avi")), stride, depth=2)
        got_a, got_b = [], []
        while True:
            ok, f = a.read()
            if not ok:
                break
            got_a.append(int(f[0, 0, 0]))
        while True:
            ok, f = b.read()
            if not ok:
                break
            got_b.append(int(f[0, 0, 0]))
        assert got_a == got_b and len(got_a) == (30 + stride - 1) // stride
        assert b.read() == (False, None)
        b.close()
    early = FrameReader(cv2.VideoCapture(str(tmp_path / "v.avi")), 1, depth=1)
    early.read()
    early.close()  # stopping before the end must not hang


def test_pieces_cut_tracks_and_pick_unoccluded_crop(tmp_path):
    pc = PieceCollector(tmp_path, lambda crop: crop.reshape(-1, 3).mean(0), piece_sec=3.0)
    img = np.full((360, 640, 3), 70, np.uint8)
    for i in range(75):  # 5 s of track 1; track 2 overlaps it in the first second only, ends at 2 s
        t = i / 15.0
        recs = [{"track_id": 1, "bbox": [100.0, 50.0, 160.0, 250.0], "student_id": "stu_01"}]
        if t < 2.0:
            recs.append({"track_id": 2, "bbox": [110.0 if t < 1.0 else 400.0, 60.0, 170.0, 260.0],
                         "student_id": None})
        pc.add("cam_03", t, img, recs)
    pc.close()
    rows = load_pieces(tmp_path)
    t1 = [r for r in rows if r["track_id"] == 1]
    assert [(round(r["t0"], 2), r["n"]) for r in t1] == [(0.0, 45), (3.0, 30)]
    assert t1[0]["best_t"] >= 1.0  # the frames where track 2 covered it are not the representative
    t2 = [r for r in rows if r["track_id"] == 2]
    assert len(t2) == 1 and t2[0]["sid"] is None and (tmp_path / "pieces" / t2[0]["img"]).is_file()
    assert all(r["feat"] is not None and abs(np.linalg.norm(r["feat"]) - 1) < 1e-4 for r in rows)


def test_load_pieces_holds_the_embeddings_once(tmp_path):
    """A whole class has tens of thousands of pieces: one copy of all embeddings per piece ran out of memory."""
    n, dim = 400, 128
    feat = np.random.default_rng(0).normal(size=(n, dim)).astype(np.float32)
    has = np.arange(n) % 7 != 0
    np.savez_compressed(
        tmp_path / "pieces.npz", cam=np.array(["cam_03"] * n, "U8"), track_id=np.arange(n), t0=np.arange(n) * 1.0,
        t1=np.arange(n) + 0.9, n=np.full(n, 14), best_t=np.arange(n) + 0.5, bbox=np.ones((n, 4), np.float32),
        sid=np.array(["stu_01", ""] * (n // 2), "U64"), img=np.array([f"{i}.jpg" for i in range(n)], "U96"),
        quality=np.ones(n, np.float32), feat=feat, has_feat=has)
    tracemalloc.start()
    rows = load_pieces(tmp_path)
    held, _peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert held < 10 * feat.nbytes  # was n * feat.nbytes
    assert [r["feat"] is not None for r in rows] == has.tolist()
    assert all(np.array_equal(r["feat"], feat[i]) for i, r in enumerate(rows) if has[i])
    assert (rows[3]["cam"], rows[3]["track_id"], rows[3]["sid"], rows[2]["sid"]) == ("cam_03", 3, None, "stu_01")


# ------------------------------------------------------------------ cards


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def test_cluster_cannot_link_and_average_linkage():
    a, b = _unit([1, 0, 0, 0]), _unit([0.9, 0.44, 0, 0])  # two similar-looking people (cos ≈ 0.9)
    feats = np.stack([a, a, b, b, _unit([0, 0, 1, 0])])
    cams = ["cam_01", "cam_01", "cam_01", "cam_02", "cam_01"]
    spans = [(0, 3), (10, 13), (1, 4), (20, 23), (30, 33)]  # piece 0 and 2: same camera, same time
    groups = sorted(C.cluster_pieces(feats, cams, spans, thr=0.8))
    assert [0, 1] in groups or [0, 1, 3] in groups  # a's pieces together
    assert not any(0 in g and 2 in g for g in groups)  # never the two people seen together
    assert [4] in groups
    assert C.cluster_pieces(np.zeros((0, 4)), [], [], thr=0.8) == []


def test_build_cards_filters_short_and_precomputes_split():
    rng = np.random.default_rng(0)
    people = [_unit(rng.standard_normal(16)) for _ in range(3)]
    pieces = []
    for p, (person, n) in enumerate(zip(people, (8, 6, 1))):
        for i in range(n):
            pieces.append({"cam": "cam_03", "track_id": 10 * p + i, "t0": 100.0 * p + 3 * i, "t1": 100.0 * p + 3 * i + 2.9,
                           "n": 44, "best_t": 100.0 * p + 3 * i + 1, "bbox": [0, 0, 50, 200], "sid": None,
                           "img": f"x{p}_{i}.jpg", "quality": float(i), "feat": _unit(person + 0.05 * rng.standard_normal(16))})
    res = C.build_cards(pieces, frame_s=1 / 15, thr=0.7, min_card_s=10.0)
    assert len(res["cards"]) == 2  # the 1-piece person (3 s) is not shown
    top = [res["nodes"][c] for c in res["cards"]]
    assert sorted(len(n["pieces"]) for n in top) == [6, 8]
    big = max(top, key=lambda n: len(n["pieces"]))
    assert big["img"].endswith("_7.jpg")  # best quality piece
    assert big["kids"] and sum(len(res["nodes"][k]["pieces"]) for k in big["kids"]) == 8
    assert big["durS"] == pytest.approx(8 * 3.0 - 0.1 + 1 / 15 - (7 * 0.0), abs=0.6)


def test_track_chain_keeps_one_person_in_one_card():
    """Front and back of one person (cos 0.6 < thr) on one track → one card; a track whose id
    swaps to someone else (appearance jump) is cut there."""
    front, back = _unit([1, 0, 0, 0]), _unit([0.6, 0.8, 0, 0])
    other, someone = _unit([0, 0, 1, 0]), _unit([0, 0, 0.3, 0.95])  # cos(other, someone) ≈ 0.3
    pieces = []

    def add(cam, tid, t, feat):
        pieces.append({"cam": cam, "track_id": tid, "t0": t, "t1": t + 2.9, "n": 44, "best_t": t + 1,
                       "bbox": [0, 0, 50, 200], "sid": None, "img": f"{cam}_{tid}_{t:.0f}.jpg",
                       "quality": 1.0, "feat": feat})
    for k in range(6):  # one track, turning around every 3 s
        add("cam_03", 1, 3.0 * k, front if k % 2 == 0 else back)
    for k in range(6):  # track 2: one person for 9 s, then the tracker swaps to someone else
        add("cam_01", 2, 3.0 * k, someone if k < 3 else other)
    plain = C.build_cards(pieces, frame_s=1 / 15, thr=0.7, min_card_s=5.0, link_thr=None)
    chained = C.build_cards(pieces, frame_s=1 / 15, thr=0.7, min_card_s=5.0, link_thr=0.5)
    sets = lambda r: sorted(sorted(r["nodes"][c]["pieces"]) for c in r["cards"])  # noqa: E731
    assert len(plain["cards"]) > len(chained["cards"])
    assert sets(chained) == [[0, 1, 2, 3, 4, 5], [6, 7, 8], [9, 10, 11]]  # turning person: one card; cut at the swap
    assert chained["stats"]["links"] == 5 + 4  # track 2: 2 + 2, none across the swap


# ------------------------------------------------------------------ roster


def _xlsx(rows):
    """Minimal workbook: shared strings for text, numbers as numbers, a title row above the header."""
    strings, xml_rows = [], []
    for r, row in enumerate(rows, 1):
        cells = []
        for c, v in enumerate(row):
            ref = f"{chr(65 + c)}{r}"
            if isinstance(v, (int, float)):
                cells.append(f'<c r="{ref}"><v>{v}</v></c>')
            else:
                strings.append(v)
                cells.append(f'<c r="{ref}" t="s"><v>{len(strings) - 1}</v></c>')
        xml_rows.append(f'<row r="{r}">{"".join(cells)}</row>')
    ns = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook {ns} xmlns:r="http://schemas.openxmlformats.org/officeDocument/'
                   f'2006/relationships"><sheets><sheet name="名单" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/'
                   '2006/relationships"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml", f'<sst {ns}>' + "".join(f"<si><t>{s}</t></si>" for s in strings) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet {ns}><sheetData>{"".join(xml_rows)}</sheetData></worksheet>')
    return buf.getvalue()


def test_roster_xlsx_and_csv():
    data = _xlsx([["2026 秋 篮球 1 班"], ["序号", "学号", "姓名", "性别"], [1, 2024210301, "王浩然", "男"],
                  [2, 2024210302.0, "李子轩", "男"], [3, 123, "坏行", "女"], [4, 2024210301, "重复", "男"]])
    res = parse_roster(read_xlsx(data))
    assert res["students"] == [{"no": "2024210301", "name": "王浩然"}, {"no": "2024210302", "name": "李子轩"}]
    assert res["skipped"] == 1 and res["duplicates"] == 1
    gbk = "2024210305,张雨涵\n2024210306，刘一鸣\n".encode("gbk")  # no header, Chinese comma
    res = parse_roster(read_csv(gbk))
    assert [s["name"] for s in res["students"]] == ["张雨涵", "刘一鸣"]
    with pytest.raises(ValueError):
        read_rows(b"", "old.xls")


# ------------------------------------------------------------------ replay + build + server + collect


def _diag_dir(data: Path, run: str, video: Path, seconds: float = 40.0, fps: float = 15.0) -> Path:
    """A diag run with poses (a shot every 10 s by stu_01, stu_00 standing) and pieces."""
    dd = data / "outputs" / "diag" / run
    dd.mkdir(parents=True)
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), fps, (320, 180))
    pw = PoseWriter(dd / "poses.jsonl.gz")
    pc = PieceCollector(dd, lambda crop: np.concatenate([crop.reshape(-1, 3).mean(0), [1.0]]))
    for i in range(int(seconds * fps)):
        t = i / fps
        img = np.full((180, 320, 3), 90, np.uint8)
        cv2.rectangle(img, (50, 40), (85, 150), (40, 40, 220), -1)
        cv2.rectangle(img, (200, 40), (235, 150), (220, 60, 40), -1)
        vw.write(img)
        raise_px = 80.0 if 70 <= i % 150 <= 80 else 0.0
        persons = [{"student_id": "stu_01", "score": 50.0, "bbox": [50.0, 40.0, 85.0, 150.0],
                    "keypoints": _skel(70, raise_px + (i % 150) * 0.2), "pose_source": "rtmw"},
                   {"student_id": "stu_00", "score": 5.0, "bbox": [200.0, 40.0, 235.0, 150.0],
                    "keypoints": _skel(220), "pose_source": "rtmw"}]
        pw.write("cam_03", t, i, persons, [1, 2])
        pc.add("cam_03", t, img, [{"track_id": 1, "bbox": [50.0, 40.0, 85.0, 150.0], "student_id": "stu_01"},
                                  {"track_id": 2, "bbox": [200.0, 40.0, 235.0, 150.0], "student_id": "stu_00"}])
    vw.release()
    pw.close()
    pc.close()
    (dd / "run.json").write_text(json.dumps({"start": 0.0, "fps": fps, "stride": 1, "duration": seconds,
                                             "files": {"cam_03": str(video)}, "frame_size": {"cam_03": [320, 180]},
                                             "poses": True, "pieces": True}), encoding="utf-8")
    return dd


def test_replay_reports_each_shot_once(tmp_path):
    from src.review.replay import actor_track, replay_actions

    dd = _diag_dir(tmp_path, "r1", tmp_path / "v.avi")
    res = replay_actions(dd / "poses.jsonl.gz", session_id="lesson-xyz", calib_dir=None, round_ms=600.0)
    ev = res["events"]
    assert len(ev) == 4 and {e["student_id"] for e in ev} == {"stu_01"}
    releases = [e["release_ms"] for e in ev]
    assert all(abs(r - 1000.0 * (10 * k + 75 / 15.0)) < 800 for k, r in enumerate(releases))
    assert ev[0]["action_id"] == "lesson-x-00001" and ev[0]["metadata"] == {"source": "review_replay"}
    assert all(e["angles"] and all(v is None for r in e["angles"] for k, v in r.items() if k != "t_ms") for e in ev)
    assert res["settings"]["detect_window_ms"] == 15000.0 and res["settings"]["rounds"] > 50
    track = actor_track(res["boxes"], "stu_01", ev[0]["start_ms"], ev[0]["end_ms"])
    assert track and {b["track"] for b in track} == {1}


def test_box_follows_one_person_when_the_id_hops():
    from src.review.replay import main_track, track_boxes

    # stu_01 is on track 5 for most of the action, hops to track 9 for 0.4 s; track 5 keeps going as stu_07
    boxes = []
    for k in range(40):
        t = 1000.0 + 100.0 * k
        a = ("stu_01", 5, [10, 10, 50, 120]) if not 20 <= k < 24 else ("stu_07", 5, [10, 10, 50, 120])
        b = ("stu_01", 9, [300, 10, 340, 120]) if 20 <= k < 24 else ("stu_03", 9, [300, 10, 340, 120])
        boxes.append((t, [a, b]))
    main, carried = main_track(boxes, "stu_01", 1500.0, 4500.0, at_ms=3000.0)
    assert main == 5 and carried == {5: 27, 9: 4}
    tb = track_boxes(boxes, main, 1000.0, 4900.0)
    assert len(tb) == 40 and {b["bbox"][0] for b in tb} == {10}
    assert main_track(boxes, "stu_99", 1500.0, 4500.0) == (None, {})
    tie = [(1000.0, [("s", 1, [0, 0, 1, 1])]), (1100.0, [("s", 2, [0, 0, 1, 1])])]
    assert main_track(tie, "s", 0.0, 2000.0, at_ms=1090.0)[0] == 2


@pytest.fixture()
def review_data(tmp_path, monkeypatch):
    import src.review.build as B

    data = tmp_path / "data"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(B, "DATA", data)
    sess = tmp_path / "sessions" / "909104f8-9082-42d7-bcf6-77be0559ba53"
    sess.mkdir(parents=True)
    _diag_dir(data, "s1_909104f8", sess / "20261009083719_cam_03.mkv")
    return data, B


def test_build_page_serve_and_collect(review_data):
    data, B = review_data
    from src.review.clips import find_ffmpeg

    ff = find_ffmpeg()
    out = B.build("s1_909104f8", calib="none", min_card_s=5.0, per_type=3, log=lambda m: None)
    assert out.name == "2026-10-09_909104f8"
    acts = json.loads((out / "actions.json").read_text(encoding="utf-8"))
    assert acts["counts"] == {"free_throw": 4} and len(acts["actions"]) == 3  # sampled down to --per-type
    a = acts["actions"][0]
    assert a["rules"] is True and a["cues"] == [] and a["anglePhases"] == 0 and a["box"]
    assert a["mainTrack"] == 1 and a["tracks"] == [1]
    assert all(0 <= v <= 1 for b in a["box"] for v in b[1:])
    if ff:
        assert a["clip"] == "clips/A0001.mp4" and (out / a["clip"]).stat().st_size > 0
        assert a["clipT0"] == pytest.approx(max(0.0, a["startS"] - 1.5), abs=0.07)
    js = (out / "data.js").read_text(encoding="utf-8")
    assert js.startswith("window.REVIEW = ") and '"P01"' in js
    assert (out / "index.html").is_file() and (data / "outputs" / "review" / "index.html").is_file()
    assert "2026-10-09_909104f8" in (data / "outputs" / "review" / "index.html").read_text(encoding="utf-8")
    cards = json.loads((out / "cards.json").read_text(encoding="utf-8"))
    assert len(cards["cards"]) == 2 and all((out / "img" / cards["nodes"][c]["img"]).is_file() for c in cards["cards"])

    from src.review.server import make_handler
    from http.server import ThreadingHTTPServer

    root = data / "outputs" / "review"
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(root))
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def post(path, body, raw=False):
        req = urllib.request.Request(base + path, data=body if raw else json.dumps(body).encode(), method="POST")
        with urllib.request.urlopen(req) as r:
            return json.loads(r.read())

    built = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert built["cardsKey"] in js and built["actionsKey"] in js
    try:
        p1 = cards["cards"][0]
        doc = {"lesson": {"id": "x"}, "key": built["cardsKey"], "state": {"binds": {p1: {"no": "2024210301"}}},
               "bindings": [{"cardId": p1, "durS": 40, "studentNo": "2024210301", "name": "王浩然", "status": "bound"},
                            {"cardId": cards["cards"][1], "durS": 40, "studentNo": None, "name": None,
                             "status": "not_student"}]}
        assert post(f"/api/save/{out.name}/bindings", doc)["ok"]
        rat = {"lesson": {"id": "x"}, "key": built["actionsKey"], "ratings": [
            {"actionId": "A0001", "algoType": "free_throw", "verdict": "ok", "needCue": "yes", "cues": []},
            {"actionId": "A0002", "algoType": "free_throw", "verdict": "jump_shot", "needCue": None, "cues": []},
            {"actionId": "A0003", "algoType": "free_throw", "verdict": "ok", "needCue": None,
             "cues": [{"checkpoint": "ft.load.knee", "text": "t", "ok": 0, "why": ["说法不清"]}]},
            {"actionId": "A0009", "algoType": "free_throw", "verdict": "staff", "needCue": None, "cues": []}]}
        assert post(f"/api/save/{out.name}/ratings", rat)["ok"]
        with urllib.request.urlopen(f"{base}/api/state/{out.name}") as r:
            st = json.loads(r.read())
        assert st["bindings"]["state"]["binds"][p1]["no"] == "2024210301" and len(st["ratings"]["ratings"]) == 4
        parsed = post("/api/roster/parse?name=a.xlsx", _xlsx([["学号", "姓名"], [2024210301, "王浩然"]]), raw=True)
        assert parsed["students"] == [{"no": "2024210301", "name": "王浩然"}]
        post("/api/roster", {"students": parsed["students"] + [{"no": "12", "name": "坏"}], "source": "a.xlsx"})
        assert json.loads((root / "roster.json").read_text(encoding="utf-8"))["students"] == parsed["students"]
        assert "REVIEW_ROSTER" in (root / "roster.js").read_text(encoding="utf-8")
        with urllib.request.urlopen(f"{base}/api/progress") as r:
            assert json.loads(r.read())[out.name] == {"bound": 2, "rated": 4}
        if ff:
            req = urllib.request.Request(f"{base}/{out.name}/clips/A0001.mp4", headers={"Range": "bytes=0-9"})
            with urllib.request.urlopen(req) as r:
                assert r.status == 206 and len(r.read()) == 10
        for bad in ("..", "%2e%2e"):
            with pytest.raises(urllib.error.HTTPError):
                urllib.request.urlopen(f"{base}/api/state/{bad}")
    finally:
        httpd.shutdown()

    from src.review.collect import collect

    s = collect(root)
    assert s["types"]["free_throw"] == {"judged": 4, "type_ok": 2, "other_type": 1, "not_student": 1}
    assert s["confusion"] == {"free_throw": {"jump_shot": 1}}
    assert s["checkpoints"]["ft.load.knee"] == {"judged": 1, "ok": 0, "reasons": {"说法不清": 1}}
    assert s["no_cue_answers"] == {"free_throw:yes": 1}
    assert s["identity_in_action"] == {"single": {"judged": 3, "type_ok": 2}}
    truth = (root / "_summary" / "identity_truth.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(truth) - 1 == len(cards["nodes"][p1]["pieces"]) and "2024210301" in truth[1]


def test_build_with_the_class_action_types(review_data):
    data, B = review_data
    quiet = lambda m: None
    out = B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet, action_types="layup")
    built = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert built["params"]["actionTypes"] == "layup" and built["result"]["actionTypes"] == ["layup"]
    assert built["result"]["events"] == 0  # four planted shots, none of them a layup
    rep = json.loads((out / "replay.json").read_text(encoding="utf-8"))
    assert rep["action_types"] == ["layup"] and rep["hops"] == 0
    # another drill → the cached replay is redone; a jump-shot class reports the same shots as jump shots
    B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet, action_types="跳投")
    acts = json.loads((out / "actions.json").read_text(encoding="utf-8"))
    assert acts["counts"] == {"jump_shot": 4}
    B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet)
    assert json.loads((out / "actions.json").read_text(encoding="utf-8"))["counts"] == {"free_throw": 4}


def test_build_skips_the_teacher(review_data):
    from src.identity.enrollment import write_staff_ids

    data, B = review_data
    quiet = lambda m: None
    run_p = data / "outputs" / "diag" / "s1_909104f8" / "run.json"
    run = json.loads(run_p.read_text(encoding="utf-8"))
    run_p.write_text(json.dumps({**run, "gallery": "lesson1"}), encoding="utf-8")
    out = B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet)
    assert json.loads((out / "actions.json").read_text(encoding="utf-8"))["counts"] == {"free_throw": 4}
    # stu_01 (the one shooting) is marked as the teacher in the diagnosis's gallery → replay redone, no actions
    write_staff_ids(data / "enrollment" / "lesson1", ["stu_01"])
    B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet)
    built = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert built["result"]["events"] == 0 and built["result"]["staff"] == ["stu_01"]
    assert json.loads((out / "replay.json").read_text(encoding="utf-8"))["staff_ids"] == ["stu_01"]
    write_staff_ids(data / "enrollment" / "lesson1", [])
    B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet)
    assert json.loads((out / "actions.json").read_text(encoding="utf-8"))["counts"] == {"free_throw": 4}
    (data / "enrollment" / "lesson1" / "staff.json").write_text("{oops", encoding="utf-8")
    with pytest.raises(SystemExit):
        B.build("s1_909104f8", calib="none", per_type=3, skip_cards=True, log=quiet)


def test_pick_frames_takes_the_enrollment_camera_first():
    from src.review.staff import pick_frames

    own = [{"cam": "cam_03", "t": float(i)} for i in range(3)]
    other = [{"cam": "cam_01", "t": i + 0.5} for i in range(10)]
    got = pick_frames(own + other, 4)
    assert len(got) == 4 and sum(p["cam"] == "cam_03" for p in got) == 3
    assert [p["cam"] for p in pick_frames(own + other, 2)] == ["cam_03", "cam_03"]
    assert len(pick_frames(other, 3)) == 3 and len(pick_frames(own + other, 20)) == 13
    assert got == sorted(got, key=lambda r: (r["t"], r["cam"]))


def test_teacher_frames_skip_crowds_and_people_unlike_the_rest(tmp_path):
    import gzip

    from src.review.staff import covered, locate, most_alike

    assert covered([0, 0, 10, 10], []) == 0.0
    assert covered([0, 0, 10, 10], [[5, 0, 20, 10], [8, 8, 9, 9]]) == pytest.approx(0.5)
    # track 1 (the teacher) at frames 0..3; someone stands in front of it at 1 and 2
    frames = []
    for i in range(4):
        persons = [{"id": 1, "b": [100, 100, 200, 400]}]
        if i in (1, 2):
            persons.append({"id": 2, "b": [150, 120, 260, 420]})
        frames.append({"c": "cam_03", "t": 10.0 + i, "i": 150 + i, "p": persons})
    poses = tmp_path / "poses.jsonl.gz"
    with gzip.open(poses, "wt", encoding="utf-8") as f:
        f.write("".join(json.dumps(fr) + "\n" for fr in frames))
    piece = {"cam": "cam_03", "track_id": 1, "t0": 10.0, "t1": 13.0, "idx": 0}
    assert [s["frame"] for s in locate(poses, [piece])] == [150]  # nearest the middle that nobody covers
    assert locate(poses, [dict(piece, t0=11.0, t1=12.0)]) == []  # covered all along: left out

    rng = np.random.default_rng(3)
    teacher, student = rng.standard_normal(64), rng.standard_normal(64)
    embs = [teacher + 0.3 * rng.standard_normal(64) for _ in range(7)]
    embs[2] = student + 0.3 * rng.standard_normal(64)
    embs[5] = student + 0.3 * rng.standard_normal(64)
    keep = most_alike(embs, 5)
    assert len(keep) == 5 and not {2, 5} & set(keep)
    assert most_alike([], 3) == [] and most_alike(embs, 0) == [keep[0]] and len(most_alike(embs, 99)) == 7


def test_add_staff_from_a_card(review_data, monkeypatch):
    import tests.test_diag_identity as T
    import src.identity.enrollment as E
    from src.identity.enrollment import read_staff_ids
    from src.review.staff import add_staff_from_cards

    data, B = review_data
    monkeypatch.setattr(E, "create_face_embedder", lambda *a, **k: T._NoFace())
    monkeypatch.setattr(E, "create_body_embedder", lambda *a, **k: T._ColorBody())
    quiet = lambda m: None
    out = B.build("s1_909104f8", calib="none", skip_actions=True, log=quiet)
    cards = json.loads((out / "cards.json").read_text(encoding="utf-8"))
    blue = next(c for c in cards["cards"]
                if {cards["pieces"][i]["sid"] for i in cards["nodes"][c]["pieces"]} == {"stu_00"})
    g = data / "enrollment" / "lesson1"
    for sid in ("stu_00", "stu_01"):
        (g / sid).mkdir(parents=True)
    live = data / "outputs" / "live" / "lesson1"
    live.mkdir(parents=True)
    (live / "enrollment.json").write_text(json.dumps({"student_ids": ["stu_00", "stu_01"]}), encoding="utf-8")
    with pytest.raises(SystemExit):  # run.json names no gallery
        add_staff_from_cards("s1_909104f8", [blue], log=quiet)
    with pytest.raises(SystemExit):
        add_staff_from_cards("s1_909104f8", ["P99"], gallery="lesson1", log=quiet)

    new = add_staff_from_cards("s1_909104f8", [blue], gallery="lesson1", samples=6, log=quiet)
    assert new == "staff_01" and read_staff_ids(g) == {"staff_01"}
    bodies = [np.load(f) for f in sorted((g / new).glob("body_*.npy"))]
    assert len(bodies) == 6 and len(list((g / new).glob("color_*.npy"))) == 6
    assert not list((g / new).glob("face_*.npy"))
    assert all(b[0] > 2 * b[2] for b in bodies)  # every crop is the blue person, read at the right frame
    meta = json.loads((g / new / "meta.json").read_text())
    assert meta["enroll_mode"] == "review_card" and meta["cards"] == [blue] and meta["n_samples"] == 6
    assert meta["n_read"] >= 6 and meta["n_dropped"] == meta["n_read"] - math.ceil(0.6 * meta["n_read"])
    assert (live / "enroll_preview" / "staff_01.jpg").is_file() and (out / "staff_01_samples.jpg").is_file()
    doc = json.loads((live / "enrollment.json").read_text(encoding="utf-8"))
    assert doc["student_ids"] == ["stu_00", "stu_01", "staff_01"] and doc["staff_ids"] == ["staff_01"]
    assert add_staff_from_cards("s1_909104f8", [blue], gallery="lesson1", samples=2, log=quiet) == "staff_02"
    assert read_staff_ids(g) == {"staff_01", "staff_02"}
    build = json.loads((out / "build.json").read_text(encoding="utf-8"))
    (out / "build.json").write_text(json.dumps({**build, "diag": "s2_909104f8"}), encoding="utf-8")
    with pytest.raises(SystemExit, match="s2_909104f8"):  # the page now shows another run's cards
        add_staff_from_cards("s1_909104f8", [blue], gallery="lesson1", log=quiet)


def test_review_cli_roster_and_rebuild_keeps_clips(review_data, tmp_path, monkeypatch, capsys):
    data, B = review_data
    import importlib.util

    spec = importlib.util.spec_from_file_location("review_cli", ROOT / "scripts" / "review.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    csv_p = tmp_path / "名单.csv"
    csv_p.write_text("学号,姓名\n2024210301,王浩然\n", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["review", "build", "--diag", "s1_909104f8", "--calib-dir", "none",
                                      "--min-card-s", "5", "--roster", str(csv_p)])
    cli.main()
    out = data / "outputs" / "review" / "2026-10-09_909104f8"
    assert json.loads((data / "outputs" / "review" / "roster.json").read_text(encoding="utf-8"))["students"]
    clips = sorted((out / "clips").glob("*.mp4")) if (out / "clips").is_dir() else []
    stamps = [p.stat().st_mtime_ns for p in clips]
    cli.main()  # second build: replay and clips reused
    assert [p.stat().st_mtime_ns for p in clips] == stamps
    assert "完成" in capsys.readouterr().out


def test_rebuild_sets_aside_results_of_other_cards_and_actions(review_data):
    data, B = review_data
    from src.review.clips import find_ffmpeg
    from src.review.collect import pick_doc

    quiet = lambda m: None  # noqa: E731
    out = B.build("s1_909104f8", calib="none", min_card_s=5.0, per_type=3, log=quiet)
    k1 = json.loads((out / "build.json").read_text(encoding="utf-8"))
    save = lambda name, doc: (out / name).write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")  # noqa: E731
    save("bindings.json", {"key": k1["cardsKey"], "savedAt": "2026-12-20T01:00:00Z", "bindings": [{"cardId": "P01"}]})
    save("ratings.json", {"key": k1["actionsKey"], "savedAt": "2026-12-20T01:00:00Z", "ratings": []})
    # exported from a page opened from disk: newer wins; one made on other cards is ignored
    save("bindings_909104f8.json", {"key": k1["cardsKey"], "savedAt": "2026-12-20T02:00:00Z",
                                    "bindings": [{"cardId": "P02"}]})
    save("bindings_909104f8 (1).json", {"key": "other", "savedAt": "2026-12-20T03:00:00Z", "bindings": []})
    assert pick_doc(out, "bindings")["bindings"] == [{"cardId": "P02"}]

    B.build("s1_909104f8", calib="none", min_card_s=5.0, per_type=3, log=quiet)  # same cards and actions
    k2 = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert (k2["cardsKey"], k2["actionsKey"]) == (k1["cardsKey"], k1["actionsKey"]) and not k2["retired"]
    assert (out / "bindings.json").is_file() and (out / "ratings.json").is_file()

    B.build("s1_909104f8", calib="none", min_card_s=5.0, per_type=40, log=quiet)  # other actions sampled
    k3 = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert k3["cardsKey"] == k1["cardsKey"] and k3["actionsKey"] != k1["actionsKey"]
    assert not (out / "ratings.json").exists() and (out / "bindings.json").is_file()
    assert [n for n in k3["retired"] if n.startswith("ratings.old-")]
    if find_ffmpeg():  # A0002 is another action now: its clip must be cut again, not reused
        acts = json.loads((out / "actions.json").read_text(encoding="utf-8"))["actions"]
        meta = json.loads((out / "clips.json").read_text(encoding="utf-8"))
        assert all(meta[a["id"]]["want"] == a["clipWant"] and a["clip"] for a in acts)

    B.build("s1_909104f8", calib="none", min_card_s=1000.0, per_type=40, log=quiet)  # no cards left
    k4 = json.loads((out / "build.json").read_text(encoding="utf-8"))
    assert k4["cardsKey"] != k1["cardsKey"] and not (out / "bindings.json").exists()
    assert pick_doc(out, "bindings") is None and not list((out / "img").iterdir())


def test_diag_saves_poses_and_pieces(tmp_path, monkeypatch):
    import tests.test_diag_identity as T
    import src.streaming.live_perception as lp
    from src.identity.enrollment import EnrollmentGallery, write_staff_ids

    monkeypatch.setattr(config, "DATA", tmp_path)
    diag = T._load()
    monkeypatch.setattr(diag, "DATA", tmp_path)
    monkeypatch.setattr(lp, "_detect_persons", T._detect)
    monkeypatch.setattr(lp, "create_face_embedder", lambda *a, **k: T._NoFace())
    monkeypatch.setattr(lp, "create_body_embedder", lambda *a, **k: T._ColorBody())
    monkeypatch.setattr(lp.LivePerception, "preload", lambda self, ball=True: [])
    seen = {}
    real_init = lp.LivePerception.__init__

    def spy(self, *a, **k):
        seen["rtmw"] = k.get("rtmw_cameras", "unset")
        real_init(self, *a, **k)

    monkeypatch.setattr(lp.LivePerception, "__init__", spy)
    g = EnrollmentGallery("lesson1", face_embedder=T._NoFace(), body_embedder=T._ColorBody())
    img = np.full((360, 640, 3), 90, np.uint8)
    for sid, (name, bgr), x in zip(("stu_00", "stu_01"), T.COLORS.items(), (100, 300)):
        cv2.rectangle(img, (x, 80), (x + 70, 300), bgr, -1)
        g.add_body_sample(sid, img, [x, 80, x + 70, 300])
        g.save_meta(sid, name)
    write_staff_ids(g.root, ["stu_01"])
    vids = {}
    for cam in ("cam_01", "cam_03"):
        vids[cam] = tmp_path / f"{cam}.avi"
        T._video(vids[cam], n=60)
    monkeypatch.setattr(sys, "argv", ["diag", "--gallery-session", "lesson1", "--name", "p1", "--no-video",
                                      "--cam_01", str(vids["cam_01"]), "--cam_03", str(vids["cam_03"]),
                                      "--duration", "0", "--stride", "2", "--save-poses", "--save-pieces",
                                      "--rtmw-cameras", "cam_03"])
    diag.main()
    out = tmp_path / "outputs" / "diag" / "p1"
    assert seen["rtmw"] == ["cam_03"]
    frames = list(read_poses(out / "poses.jsonl.gz"))
    assert {f["cam"] for f in frames} == {"cam_01", "cam_03"} and len(frames) == 2 * 30
    assert [f["frame"] for f in frames if f["cam"] == "cam_03"][:3] == [0, 2, 4]
    tids = {p["track_id"] for f in frames for p in f["persons"]}
    assert tids and None not in tids
    rows = load_pieces(out)
    assert rows and all(r["t1"] - r["t0"] < 3.0 for r in rows) and all(r["feat"] is not None for r in rows)
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["poses"] and meta["pieces"] and meta["frame_size"]["cam_03"] == [640, 360]
    assert meta["files"]["cam_03"] == str(vids["cam_03"]) and meta["rtmw_cameras"] == ["cam_03"]
    assert "stu_01（教师 " in (out / "report.md").read_text(encoding="utf-8")
    shutil.rmtree(out)
    monkeypatch.setattr(sys, "argv", ["diag", "--gallery-session", "lesson1", "--name", "p2", "--no-video",
                                      "--cam_03", str(vids["cam_03"]), "--duration", "1", "--save-poses"])
    diag.main()
    assert seen["rtmw"] is None or isinstance(seen["rtmw"], list)  # live.yaml decides (None = all cameras)
