"""scripts/eval_suite.py: label-free tracking / ReID / cross-class evaluation and report."""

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

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("eval_suite", ROOT / "scripts" / "eval_suite.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(v):
    return v / np.linalg.norm(v)


def test_discover_prefers_fixed_and_biggest_recording(tmp_path):
    m = _load()
    d = tmp_path / "6cb8f2bb-6be2-4684"
    d.mkdir()
    for name, size in [("20261030073119_cam_01.mkv", 100), ("20261030073119_cam_01_fixed.mkv", 100),
                       ("20261030073119_cam_02.mkv", 100), ("20261030073119_cam_03.mkv", 100),
                       ("20261030070000_cam_01.mkv", 10), ("20261030073119_cam_01.mkv.bak", 999)]:
        (d / name).write_bytes(b"x" * size)
    s = m.discover(tmp_path, "6cb8")
    assert s["ts"] == "20261030073119" and s["date"] == "2026-10-30" and s["short"] == "6cb8f2bb"
    assert s["files"]["cam_01"].endswith("_fixed.mkv") and set(s["files"]) == {"cam_01", "cam_02", "cam_03"}
    assert s["other_recordings"] == ["20261030070000"]
    with pytest.raises(SystemExit):
        m.discover(tmp_path, "zzz")


def test_pick_window_busiest():
    m = _load()
    curve = [(t, 3) for t in range(0, 100, 5)] + [(t, 12) for t in range(100, 200, 5)] + \
            [(t, 2) for t in range(200, 400, 5)]
    start, mean = m.pick_window(curve, 100)
    assert start == 100 and mean == 12
    assert m.pick_window([(0.0, 4)], 300) == (0.0, 4.0)


def _tl(cam, t0, t1, x):
    obs = [(round(t, 2), [x, 100, x + 50, 300]) for t in np.arange(t0, t1 + 1e-6, 0.5)]
    return {"cam": cam, "obs": obs, "t0": obs[0][0], "t1": obs[-1][0]}


def test_fragment_and_cooccur_pairs():
    m = _load()
    tl = {"cam_01#1": _tl("cam_01", 0, 10, 100), "cam_01#2": _tl("cam_01", 11, 20, 110),  # fragment
          "cam_01#3": _tl("cam_01", 0, 20, 900),  # co-occurs with both, far away
          "cam_02#1": _tl("cam_02", 11, 20, 100)}  # other camera: not a fragment
    assert m.fragment_pairs(tl) == [("cam_01#1", "cam_01#2")]
    assert sorted(m.cooccur_pairs(tl)) == [("cam_01#1", "cam_01#3"), ("cam_01#2", "cam_01#3")]


def test_id_switches_ignores_unassigned():
    m = _load()
    rec = [{"cam": "cam_01", "track_id": 1, "t": t, "student_id": s}
           for t, s in [(0, "a"), (1, None), (2, "a"), (3, "b"), (4, "a")]]
    rec += [{"cam": "cam_01", "track_id": 2, "t": t, "student_id": "c"} for t in range(3)]
    assert m.id_switches(rec) == (2, 1)


def test_cycle_consistency():
    m = _load()
    ident = {g: (g, 0.9, 0.1, True) for g in "abc"}
    best = {(x, y): ident for x in "XYZ" for y in "XYZ" if x != y}
    ok, rnd, n = m.cycle_consistency(best)
    assert ok == 1.0 and rnd == pytest.approx(1 / 3) and n == 18
    best[("X", "Z")] = {"a": ("b", 0.5, 0, False), "b": ("a", 0.5, 0, False), "c": ("c", 0.9, 0.1, True)}
    ok, _rnd, _n = m.cycle_consistency(best)
    assert ok < 1.0


# ------------------------------------------------------------------ end to end on synthetic data

PEOPLE = 4
BASE = [_unit(np.random.default_rng(i).standard_normal(64)) for i in range(PEOPLE)]
DATES = {"aaaa1111": "20261023073000", "bbbb2222": "20261030073000", "cccc3333": "20261106073000"}
GALLERY = "gggg0000-gallery"


def _session(data: Path, root: Path, sid: str, ts: str, drift: int, run: str):
    folder = root / f"{sid}-0000"
    folder.mkdir(parents=True)
    for cam in ("cam_01", "cam_02", "cam_03"):
        (folder / f"{ts}_{cam}.mkv").write_bytes(b"x")
    rng = np.random.default_rng(drift)
    records, keys, feats, tracks, obs = [], [], [], [], {}
    tid = 0
    for p in range(PEOPLE):
        x = 100 + 300 * p
        # each person: two fragments on cam_01 (gap 1 s, same place), one track on cam_02
        for cam, t0, t1 in (("cam_01", 0.0, 10.0), ("cam_01", 11.0, 20.0), ("cam_02", 0.0, 20.0)):
            tid += 1
            k = f"{cam}#{tid}"
            f = _unit(BASE[p] + 0.05 * rng.standard_normal(64))
            keys.append(k)
            feats.append(f)
            tracks.append([k, f"g_{p:03d}", cam, tid, "", "", 0, ""])
            obs[k] = []
            for t in np.arange(t0, t1 + 1e-6, 0.5):
                t = round(float(t), 2)
                sid_ = f"stu_{p:02d}" if (p != 3 or t < 15) else "stu_00"  # person 3 switches late
                cand = [{"sid": f"stu_{q:02d}", "score": 0.8 - 0.1 * abs(q - p), "body": 0.8 - 0.1 * abs(q - p),
                         "face": None, "color": 0.5} for q in range(PEOPLE)]
                cand.sort(key=lambda c: -c["score"])
                records.append({"cam": cam, "track_id": tid, "t": t, "bbox": [x, 100, x + 60, 340],
                                "student_id": sid_, "confidence": "high" if t < 2 else "sticky",
                                "candidates": cand})
                obs[k].append([t, [x, 100, x + 60, 340]])
    diag = data / "outputs" / "diag" / run
    diag.mkdir(parents=True)
    (diag / "tracks.jsonl").write_text("\n".join(json.dumps(r) for r in records), encoding="utf-8")
    (diag / "report.md").write_text("# diag", encoding="utf-8")
    lab = data / "outputs" / "label" / run
    (lab / "crops").mkdir(parents=True)
    s_keys, s_t, s_f = [], [], []
    for k, f in zip(keys, feats):
        for t in [obs[k][i][0] for i in np.linspace(0, len(obs[k]) - 1, 6).round().astype(int)]:
            s_keys.append(k)
            s_t.append(t)
            s_f.append(_unit(f + 0.03 * rng.standard_normal(64)))
    np.savez(lab / "features.npz", keys=np.array(keys), feats=np.stack(feats), s_keys=np.array(s_keys),
             s_t=np.array(s_t), s_h=np.full(len(s_t), 240.0), s_feats=np.stack(s_f))
    (lab / "tracklets.json").write_text(json.dumps({"tracklets": obs}), encoding="utf-8")
    with (lab / "tracks.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["track", "group", "cam", "track_id", "from", "to", "frames", "truth"])
        w.writerows(tracks)
    for k in keys:
        img = np.full((192, 96, 3), 40 * (int(k.split("#")[1]) % 6), np.uint8)
        cv2.imwrite(str(lab / "crops" / f"{k.replace('#', '_')}_0_1.00.jpg"), img)


def test_run_and_report_end_to_end(tmp_path, monkeypatch):
    m = _load()
    data, root = tmp_path / "data", tmp_path / "sessions"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(m, "DATA", data)
    for i, (sid, ts) in enumerate(DATES.items()):
        _session(data, root, sid, ts, i, f"t1_{sid}")
    g = root / f"{GALLERY}"
    g.mkdir()
    (g / "20260918080335_cam_01.mkv").write_bytes(b"x")
    for p in range(PEOPLE):
        d = data / "enrollment" / GALLERY / f"stu_{p:02d}"
        d.mkdir(parents=True)
        np.save(d / "body_000.npy", BASE[p].astype(np.float32))

    calls = []
    monkeypatch.setattr(m, "_run", lambda cmd: calls.append(cmd))
    args = argparse.Namespace(name="t1", gallery=GALLERY, sessions=list(DATES), root=str(root), duration=20.0,
                              start=[f"{s}=0:00" for s in DATES], scan_cam="cam_03", class_size=4,
                              min_group_frames=5, anchor=None, video=False, redo=None, func=None)
    m.cmd_run(args)
    assert calls == []  # outputs already there: diag and label steps are skipped

    suite = data / "outputs" / "eval_suite" / "t1"
    summ = json.loads((suite / "summary.json").read_text(encoding="utf-8"))
    ps = summ["per_session"]["aaaa1111"]
    assert ps["frag_pairs"] == PEOPLE and ps["reid"]["auc"] > 0.95
    assert ps["frame"]["n_pos"] == 3 * PEOPLE and ps["frame"]["auc"] > 0.95
    assert ps["switches"] == 2 and ps["tracks_with_switch"] == 2  # cam_01 and cam_02 tracks
    assert ps["group_counts"]["0.60"] == PEOPLE
    assert ps["agreement"]["groups_multi_sid"] == 1  # person 3's group carries two ids
    X = summ["cross_class"]
    assert X["anchor"] == "cccc3333" and X["cycle"] == 1.0
    assert all(v["mutual"] == 1.0 for v in X["pairs"].values())
    assert X["vs_gallery"]["aaaa1111"]["days"] == 35 and X["vs_gallery"]["aaaa1111"]["distinct"] == PEOPLE
    assert len(X["timeline"]) == PEOPLE and (suite / "timeline" / X["timeline"][0]).is_file()
    html = (suite / "report.html").read_text(encoding="utf-8")
    assert "结论摘要" in html and "<svg" in html and "跨课次识别" in html
    assert (suite / "report.md").is_file()

    # manual judgement: same group index across classes is the same person here
    jp = suite / "cross_class_judge.csv"
    with jp.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == PEOPLE * 2
    for r in rows:
        r["判断"] = "对" if r["基准组"] == r["匹配组"] else "错"
    rows[0]["判断"] = "错"
    with jp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    m.cmd_report(argparse.Namespace(name="t1"))
    summ = json.loads((suite / "summary.json").read_text(encoding="utf-8"))
    assert summ["judge"]["total"] == PEOPLE * 2 and summ["judge"]["accuracy"] == pytest.approx(7 / 8)
    with jp.open(encoding="utf-8-sig") as f:  # filled judgements are never overwritten
        assert sum(1 for r in csv.DictReader(f) if r["判断"]) == PEOPLE * 2
    assert "人工判断" in (suite / "report.md").read_text(encoding="utf-8")


def test_sanity_flags_window_mismatch():
    m = _load()
    recs = [{"cam": "cam_03", "t": round(i / 15, 2)} for j in range(0, 4500, 50) for i in (j, j + 1)]  # sparse
    args = argparse.Namespace(scan_cam="cam_03")
    bad = m.sanity(recs, {"duration": 300.0, "window_mean_persons": 8.0}, args)
    assert bad["issues"] and bad["ratio"] < 0.05
    ok = m.sanity([{"cam": "cam_03", "t": round(i / 15, 2)} for i in range(4500) for _ in range(5)],
                  {"duration": 300.0, "window_mean_persons": 8.0}, args)
    assert ok["fps"] == pytest.approx(15, rel=0.05) and not ok["issues"]
    assert not m.sanity(recs, {"duration": 300.0, "window_mean_persons": None}, args)["issues"]


def test_seek_decode_lands_on_frame_index(tmp_path):
    from src.utils.video_io import seek_to

    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (32, 32))
    for i in range(60):
        w.write(np.full((32, 32, 3), i * 4, np.uint8))
    w.release()
    cap = cv2.VideoCapture(str(path))
    assert seek_to(cap, 2.5, 10.0) == 25
    ok, frame = cap.read()
    assert ok and abs(int(frame.mean()) - 100) <= 3
    with pytest.raises(RuntimeError):
        seek_to(cv2.VideoCapture(str(path)), 9.0, 10.0)
    assert seek_to(cap, 0.0, 10.0) == 0


def test_flagged_session_is_excluded_and_redo_deletes(tmp_path, monkeypatch):
    m = _load()
    data, root = tmp_path / "data", tmp_path / "sessions"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(m, "DATA", data)
    for i, (sid, ts) in enumerate(DATES.items()):
        _session(data, root, sid, ts, i, f"t2_{sid}")
    suite = data / "outputs" / "eval_suite" / "t2"
    act = suite / "sessions" / "cccc3333"
    act.mkdir(parents=True)
    win = {"start": 0.0, "window_mean_persons": 40.0, "window_source": "auto(cam_03)"}
    (act / "activity.json").write_text(json.dumps({"cam": "cam_03", "curve": [[0, 40]], "window": win}))
    calls = []
    monkeypatch.setattr(m, "_run", lambda cmd: calls.append(cmd))
    args = argparse.Namespace(name="t2", gallery=GALLERY, sessions=list(DATES), root=str(root), duration=20.0,
                              start=["aaaa=0", "bbbb=0"], scan_cam="cam_02", class_size=4, min_group_frames=5,
                              anchor=None, video=False, redo=None, func=None)
    m.cmd_run(args)
    summ = json.loads((suite / "summary.json").read_text(encoding="utf-8"))
    assert summ["per_session"]["cccc3333"]["ok"] is False and summ["per_session"]["aaaa1111"]["ok"] is True
    assert set(summ["cross_class"]["groups"]) == {"aaaa1111", "bbbb2222"}
    assert summ["reid_weights"]["status"] in ("ok", "mismatch", "missing", "error")
    assert "数据检查未通过" in (suite / "report.md").read_text(encoding="utf-8")
    assert "redo" not in json.loads((suite / "suite.json").read_text(encoding="utf-8"))["config"]

    import shutil

    backup = tmp_path / "backup"
    for kind in ("diag", "label"):
        shutil.copytree(data / "outputs" / kind / "t2_cccc3333", backup / kind)
    deleted = []

    def rerun(cmd):  # the real tools would write these again; prove they were gone first
        kind = "diag" if "diag_identity.py" in cmd[1] else "label"
        out = data / "outputs" / kind / "t2_cccc3333"
        deleted.append(not out.exists())
        shutil.copytree(backup / kind, out)
        calls.append(cmd)

    monkeypatch.setattr(m, "_run", rerun)
    args.redo = ["cccc"]
    m.cmd_run(args)
    assert deleted == [True, True]
    assert len(calls) == 2 and "diag_identity.py" in calls[0][1] and "label_tracks.py" in calls[1][1]
    assert (data / "outputs" / "diag" / "t2_aaaa1111" / "tracks.jsonl").is_file()  # others untouched


def test_frame_pairs_interior_and_non_overlapping():
    m = _load()
    e = [_unit(np.eye(4)[i] + 0.01) for i in range(4)]
    bad = _unit(np.ones(4))  # an occluded boundary crop: looks like everybody
    samples = {"cam_01#1": [(t, 200.0, f) for t, f in [(0, bad), (2, e[0]), (4, e[0]), (6, e[0]), (8, bad)]],
               "cam_01#2": [(t, 200.0, e[1]) for t in (0, 2, 4, 6, 8)],
               "cam_01#3": [(t, 200.0, e[0]) for t in (0, 4, 8)]}  # stands on top of #1
    boxes = {"cam_01#1": {t: [100, 0, 150, 200] for t in (0, 2, 4, 6, 8)},
             "cam_01#2": {t: [400, 0, 450, 200] for t in (0, 2, 4, 6, 8)},
             "cam_01#3": {t: [120, 0, 170, 200] for t in (0, 4, 8)}}
    edge, mid, neg = m.frame_pairs(samples, [("cam_01#1", "cam_01#2"), ("cam_01#1", "cam_01#3")], boxes)
    assert [p[0] for p in mid] == ["cam_01#1", "cam_01#2"] and min(p[4] for p in mid) > 0.99
    assert {p[0] for p in edge} == {"cam_01#1", "cam_01#2", "cam_01#3"}  # #3 has too few samples for "mid"
    assert len(neg) == 1 and neg[0][2] == "cam_01#2"  # the overlapping pair is not a "different people" sample


def test_frame_pairs_skip_hand_overs():
    """Track #1 ends at t=4.0 as #2 starts on the same person at t=4.5 (one shared frame at 4.0, apart because the
    person moved): samples at 3.6 / 4.5 are not two people. #3 is on screen with #1 at both times: a real pair."""
    m = _load()
    f = _unit(np.ones(4))
    samples = {"cam_01#1": [(3.6, 200.0, f)], "cam_01#2": [(4.5, 200.0, f)], "cam_01#3": [(3.6, 200.0, f)]}
    boxes = {"cam_01#1": {3.6: [100, 0, 150, 200], 4.0: [130, 0, 180, 200]},
             "cam_01#2": {4.0: [300, 0, 350, 200], 4.5: [200, 0, 250, 200]},
             "cam_01#3": {3.6: [500, 0, 550, 200]}}
    _, _, neg = m.frame_pairs(samples, [("cam_01#1", "cam_01#2"), ("cam_01#1", "cam_01#3")], boxes)
    assert [(p[0], p[2]) for p in neg] == [("cam_01#1", "cam_01#3")]


def test_full_mode_reads_whole_class_without_scan(tmp_path, monkeypatch):
    m = _load()
    data, root = tmp_path / "data", tmp_path / "sessions"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(m, "DATA", data)
    for i, (sid, ts) in enumerate(DATES.items()):
        _session(data, root, sid, ts, i, f"t3_{sid}")
        (data / "outputs" / "diag" / f"t3_{sid}" / "run.json").write_text(json.dumps({"duration": 20.5}))
    (root / GALLERY).mkdir()
    for p in range(PEOPLE):
        d = data / "enrollment" / GALLERY / f"stu_{p:02d}"
        d.mkdir(parents=True)
        np.save(d / "body_000.npy", BASE[p].astype(np.float32))
    monkeypatch.setattr(m, "scan_activity", lambda *a, **k: (_ for _ in ()).throw(AssertionError("scanned")))
    # aaaa: diag not done yet -> it is run to the end of the recording, from 0 (bbbb: cut at 0:15)
    import shutil

    diag_a = data / "outputs" / "diag" / "t3_aaaa1111"
    keep = tmp_path / "keep"
    shutil.copytree(diag_a, keep)
    shutil.rmtree(diag_a)
    calls = []

    def run(cmd):
        calls.append(cmd)
        shutil.copytree(keep, diag_a)

    monkeypatch.setattr(m, "_run", run)
    args = argparse.Namespace(name="t3", gallery=GALLERY, sessions=list(DATES), root=str(root), duration=300.0,
                              start=None, end=["bbbb=0:15"], full=True, segment=5.0, scan_cam="cam_03",
                              class_size=4, min_group_frames=5, anchor=None, video=False, redo=None, func=None)
    m.cmd_run(args)
    assert len(calls) == 1 and "diag_identity.py" in calls[0][1]
    cmd = calls[0]
    assert cmd[cmd.index("--start") + 1] == "0.0" and cmd[cmd.index("--duration") + 1] == "0.0"
    suite = data / "outputs" / "eval_suite" / "t3"
    ss = {s["short"]: s for s in json.loads((suite / "suite.json").read_text(encoding="utf-8"))["sessions"]}
    assert {s["window_source"] for s in ss.values()} == {"full"}
    assert all(s["duration"] == 20.5 for s in ss.values())  # the span the diagnosis actually covered
    summ = json.loads((suite / "summary.json").read_text(encoding="utf-8"))
    seg = summ["per_session"]["aaaa1111"]["segments"]
    assert [r["t0"] for r in seg] == [0.0, 5.0, 10.0, 15.0]  # the 0.5 s tail is dropped
    assert all(r["persons_per_frame"] > 0 for r in seg) and seg[0]["high"] > 0 and seg[-1]["high"] == 0
    rep = (suite / "report.md").read_text(encoding="utf-8")
    assert "整堂课" in rep and "2b. 单堂课：随时间变化" in rep and "**随时间变化**" in rep


def test_segments_counts_new_tracks_and_switches():
    m = _load()
    recs = []
    for t in np.arange(0, 20, 0.5):
        recs.append({"cam": "cam_01", "track_id": 1, "t": float(t), "student_id": "a" if t < 12 else "b",
                     "confidence": "sticky", "candidates": [{"score": 0.5}, {"score": 0.49}]})
    for t in np.arange(11, 20, 0.5):
        recs.append({"cam": "cam_01", "track_id": 2, "t": float(t), "student_id": None, "confidence": None,
                     "candidates": []})
    seg = m.segments(recs, 0.0, 20.0, 2.0, 10.0)
    assert len(seg) == 2
    assert seg[0]["new_tracks_per_min"] == 6.0 and seg[1]["new_tracks_per_min"] == 6.0
    assert seg[0]["switches_per_min"] == 0 and seg[1]["switches_per_min"] == 6.0
    assert seg[0]["persons_per_frame"] == 1.0 and seg[1]["persons_per_frame"] == 38 / 20
    assert seg[0]["near_tie"] == 1.0 and seg[1]["identified"] == 20 / 38


def test_parallel_pipeline_with_review(tmp_path, monkeypatch, capsys):
    """--jobs 2 --review bbbb: review classes first, poses / pieces saved only for them, a finished diagnosis
    without them is redone (and its grouping after it), review.py build chained, output prefixed per class."""
    m = _load()
    data, root = tmp_path / "data", tmp_path / "sessions"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(m, "DATA", data)
    for i, (sid, ts) in enumerate(DATES.items()):
        _session(data, root, sid, ts, i, f"t4_{sid}")
    (root / GALLERY).mkdir()
    for p in range(PEOPLE):
        d = data / "enrollment" / GALLERY / f"stu_{p:02d}"
        d.mkdir(parents=True)
        np.save(d / "body_000.npy", BASE[p].astype(np.float32))
    calls = []
    import os
    import time as _time

    def run(cmd):
        calls.append(cmd)
        m._say("tool output line")
        if "diag_identity.py" in cmd[1]:
            out = data / "outputs" / "diag" / cmd[cmd.index("--name") + 1]
            assert "--save-poses" in cmd and "--save-pieces" in cmd
            assert cmd[cmd.index("--rtmw-cameras") + 1] == "cam_03"
            (out / "poses.jsonl.gz").write_bytes(b"")
            (out / "pieces.npz").write_bytes(b"")
            later = _time.time() + 5
            os.utime(out / "tracks.jsonl", (later, later))  # the diagnosis wrote new tracks
        elif "review.py" in cmd[1]:
            assert cmd[cmd.index("--diag") + 1] == "t4_bbbb2222" and "--force" in cmd
            assert cmd[cmd.index("--calib-dir") + 1] == "auto" and cmd[cmd.index("--per-type") + 1] == "10"

    monkeypatch.setattr(m, "_run", run)
    args = argparse.Namespace(name="t4", gallery=GALLERY, sessions=list(DATES), root=str(root), duration=20.0,
                              start=[f"{s}=0:00" for s in DATES], scan_cam="cam_03", class_size=4,
                              min_group_frames=5, anchor=None, video=False, redo=None, func=None, jobs=2,
                              cpu_jobs=None, review=["bbbb"], rtmw_cameras=["cam_03"], calib_dir="auto",
                              per_type=10, checkpoints=None, ffmpeg=None, sync_json=None)
    m.cmd_run(args)
    tools = [Path(c[1]).name for c in calls]
    assert tools == ["diag_identity.py", "label_tracks.py", "review.py"]  # only the review class had work
    out = capsys.readouterr().out
    assert "[bbbb2222] tool output line" in out
    log = data / "outputs" / "eval_suite" / "t4" / "sessions" / "bbbb2222" / "run.log"
    assert "tool output line" in log.read_text(encoding="utf-8")
    assert (data / "outputs" / "eval_suite" / "t4" / "summary.json").is_file()
    assert m._work_order([m.discover(root, t) for t in DATES], args)[0]["short"] == "bbbb2222"


def test_pipeline_reports_failed_class_and_skips_analysis(tmp_path, monkeypatch):
    m = _load()
    data, root = tmp_path / "data", tmp_path / "sessions"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(m, "DATA", data)
    for i, (sid, ts) in enumerate(DATES.items()):
        _session(data, root, sid, ts, i, f"t5_{sid}")
    import shutil

    shutil.rmtree(data / "outputs" / "diag" / "t5_aaaa1111")

    def run(cmd):
        raise m.subprocess.CalledProcessError(3, cmd)

    monkeypatch.setattr(m, "_run", run)
    args = argparse.Namespace(name="t5", gallery=GALLERY, sessions=list(DATES), root=str(root), duration=20.0,
                              start=[f"{s}=0:00" for s in DATES], scan_cam="cam_03", class_size=4,
                              min_group_frames=5, anchor=None, video=False, redo=None, func=None, jobs=3)
    with pytest.raises(SystemExit):
        m.cmd_run(args)
    assert not (data / "outputs" / "eval_suite" / "t5" / "summary.json").exists()
    assert json.loads((data / "outputs" / "eval_suite" / "t5" / "suite.json").read_text(encoding="utf-8"))["sessions"]


def test_action_types_per_class():
    m = _load()
    s = {"id": "909104f8-9082-42d7", "short": "909104f8"}
    other = {"id": "52c66983-aaaa", "short": "52c66983"}
    ns = argparse.Namespace(action_types=["shot", "909104f8=free_throw"])
    assert m.action_types_for(s, ns) == "free_throw" and m.action_types_for(other, ns) == "shot"
    assert m.action_types_for(s, argparse.Namespace(action_types=None)) is None
    assert m.action_types_for(other, argparse.Namespace(action_types=["909104f8=layup"])) is None
    with pytest.raises(SystemExit):
        m.cmd_run(argparse.Namespace(action_types=["909104f8=freethrow"]))
