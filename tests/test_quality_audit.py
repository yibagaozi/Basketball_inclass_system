"""scripts/quality_audit.py: face / body / tracking quality measures without labels."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import src.config as config

ROOT = Path(__file__).resolve().parents[1]


def _load():
    spec = importlib.util.spec_from_file_location("quality_audit", ROOT / "scripts" / "quality_audit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _unit(v):
    v = np.asarray(v, np.float32)
    return v / np.linalg.norm(v)


def test_geometry_primitives():
    m = _load()
    iod, yaw = m.face_geometry([[10, 10], [30, 10], [20, 20], [12, 30], [28, 30]])
    assert iod == 20 and yaw == 0
    assert m.face_geometry([[10, 10], [30, 10], [28, 20], [12, 30], [28, 30]])[1] == pytest.approx(0.4)
    box = [0, 0, 10, 20]
    front = [5, 0, 15, 30]   # lower bottom → in front
    behind = [5, 0, 15, 10]
    assert m.occlusion(box, [front]) == (0.5, 0.5)
    assert m.occlusion(box, [behind]) == (0.0, 0.25)
    assert m.truncated([0, 5, 10, 10], (100, 100)) and not m.truncated([5, 5, 10, 10], (100, 100))
    assert m.iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(1 / 3)


def test_sample_grid_one_frame_per_second():
    m = _load()
    recs = [{"cam": "cam_01", "t": round(i / 10, 2), "track_id": 1} for i in range(35)]
    recs += [{"cam": "cam_01", "t": 0.0, "track_id": 2}]
    g = m.sample_grid(recs, 1.0)
    assert sorted(g["cam_01"]) == [0.0, 1.0, 2.0, 3.0] and len(g["cam_01"][0.0]) == 2


def _s(key, t, body, face=None, iod=None, occ=0.0, cam="cam_01", x=0, sid=None):
    return {"key": key, "cam": cam, "t": t, "bbox": [x, 0, x + 50, 200], "h": 200.0, "occ": occ, "occ_any": occ,
            "trunc": False, "body": _unit(body), "face": None if face is None else _unit(face), "f_iod": iod,
            "f_yaw": 0.0 if face is not None else None, "f_det": 0.9 if face is not None else None,
            "f_inside": True if face is not None else None, "n_faces": int(face is not None), "sid": sid,
            "crop": f"{key}_{t}"}


def test_face_quality_bins_gate_and_anchors():
    m = _load()
    re_ = m._script("reid_eval")
    rng = np.random.default_rng(1)
    ids = [_unit(rng.standard_normal(32)) for _ in range(4)]
    samples = []
    for p in range(4):
        for t in range(8):
            good = t % 2 == 0  # sharp faces carry identity, small ones are noise
            face = ids[p] + 0.1 * rng.standard_normal(32) if good else rng.standard_normal(32)
            samples.append(_s(f"cam_01#{p}", float(t), ids[p] + 0.3 * rng.standard_normal(32), face,
                              iod=30.0 if good else 6.0, x=100 * p))
    pos, neg = m.make_pairs(samples)
    rows = m.binned_verification(samples, pos, neg, "face", lambda x: x["f_iod"], m.IOD_BINS, re_)
    assert rows[-1]["auc"] > 0.95 and rows[0]["auc"] < 0.8
    assert rows[1]["n_pos"] == 0  # pairs land in the bin of the worse face; none have 10–14 px
    G = {f"stu_{p}": {"face": [ids[p]], "body": [ids[p]]} for p in range(4)}
    sids, S = m.gallery_scores(np.stack([x["face"] for x in samples]), {k: v["face"] for k, v in G.items()}, "max")
    fsid, best, margin = m.top1(sids, S)
    gate = lambda x: x["f_iod"] >= 24  # noqa: E731
    anchors = m.face_anchors(samples, fsid, best, margin, gate)
    assert anchors == {f"cam_01#{p}": f"stu_{p}" for p in range(4)}


def test_gallery_scoring_methods_reduce_a_hub():
    m = _load()
    rng = np.random.default_rng(2)
    common = _unit(rng.standard_normal(16))
    people = [_unit(common + 0.6 * _unit(rng.standard_normal(16))) for _ in range(3)]
    X = np.stack([_unit(people[i % 3] + 0.2 * rng.standard_normal(16)) for i in range(60)])
    # stu_hub has one sample that looks like "everybody" (the common component)
    G = {"stu_0": [people[0]], "stu_1": [people[1]], "stu_2": [people[2]], "stu_hub": [common]}
    acc, hub = {}, {}
    for meth in ("max", "centroid", "centered", "csls", "top3"):
        sids, S = m.gallery_scores(X, G, meth, X.mean(0))
        t1, _b, _m = m.top1(sids, S)
        acc[meth] = sum(1 for i, s in enumerate(t1) if s == f"stu_{i % 3}") / len(t1)
        hub[meth] = sum(1 for s in t1 if s == "stu_hub") / len(t1)
    assert hub["max"] > 0.1 and hub["csls"] < hub["max"] and acc["csls"] > acc["max"]


def test_tracking_events_detects_swap_and_ends():
    m = _load()
    a, b = _unit([1, 0, 0, 0]), _unit([0, 1, 0, 0])
    recs = []
    for i in range(0, 61):
        t = round(i / 10, 2)
        xa, xb = 100 + 20 * i, 1300 - 20 * i  # walking towards each other: the boxes overlap once, around t=3
        recs.append({"cam": "cam_01", "t": t, "track_id": 1, "bbox": [xa, 100, xa + 100, 400],
                     "student_id": "stu_a" if t < 3.5 else "stu_b"})
        recs.append({"cam": "cam_01", "t": t, "track_id": 2, "bbox": [xb, 100, xb + 100, 400], "student_id": "stu_b"})
    samples = []
    for t in (1.0, 2.0, 4.0, 5.0):
        swapped = t > 3
        samples.append(_s("cam_01#1", t, b if swapped else a))
        samples.append(_s("cam_01#2", t, a if swapped else b))
    samples += [_s("cam_01#9", 10.0, a, x=1500), _s("cam_01#9", 11.0, b, x=1500)]  # alone, changes appearance
    T = m.tracking_events(recs, samples, neg_p50=0.2, minutes=0.1)
    assert T["crossings"] >= 1 and T["swaps"] == 1 and T["swap_share"] == 1.0
    assert T["flips"] == 1 and T["flips_near_crossing"] == 1.0
    assert T["drift"] == 1  # only the lone track: the crossing swap is not "silent"


# ------------------------------------------------------------------ extraction and the whole run


class _ColorBody:
    def embed(self, bgr, bbox):
        x1, y1, x2, y2 = [int(v) for v in bbox]
        c = bgr[max(0, y1):y2, max(0, x1):x2].reshape(-1, 3).mean(0) / 255.0
        return _unit(np.concatenate([c, 1 - c, [0.05]]))


class _ColorFace:
    """Finds one face at the top-centre of the crop; its identity is the crop colour."""

    def get(self, crop):
        h, w = crop.shape[:2]
        c = crop[: h // 3].reshape(-1, 3).mean(0) / 255.0
        e = np.concatenate([c, 1 - c, [0.05]])
        kps = np.array([[0.32 * w, 0.20 * h], [0.68 * w, 0.20 * h], [0.50 * w, 0.27 * h],  # IOD ≈ 23 px in the frame
                        [0.38 * w, 0.33 * h], [0.62 * w, 0.33 * h]])
        return [SimpleNamespace(bbox=np.array([0.3 * w, 0.1 * h, 0.7 * w, 0.4 * h]), kps=kps, det_score=0.9,
                                embedding=e * 20, normed_embedding=_unit(e))]


COLORS = [(0, 0, 255), (255, 0, 0), (0, 200, 0)]


def _video(path: Path, n: int = 60, fps: float = 10.0):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (640, 480))
    for _ in range(n):
        img = np.full((480, 640, 3), 30, np.uint8)
        for p, col in enumerate(COLORS):
            img[100:400, 50 + 200 * p:150 + 200 * p] = col
        w.write(img)
    w.release()


def _setup(tmp_path, monkeypatch, start=1.0, ref_shift=0.0):
    m = _load()
    data = tmp_path / "data"
    monkeypatch.setattr(config, "DATA", data)
    monkeypatch.setattr(m, "DATA", data)
    video = tmp_path / "c1.avi"
    _video(video)
    run = "q_aaaa1111"
    recs = [{"cam": "cam_01", "t": round(start + i / 10, 2), "track_id": p + 1,
             "bbox": [50 + 200 * p, 100, 150 + 200 * p, 400], "student_id": f"stu_{p}", "confidence": "high"}
            for i in range(40) for p in range(3)]
    diag = data / "outputs" / "diag" / run
    diag.mkdir(parents=True)
    (diag / "tracks.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    # label_tracks reference samples (to check the frames line up); ref_shift corrupts them
    body = _ColorBody()
    img = np.full((480, 640, 3), 30, np.uint8)
    for p, col in enumerate(COLORS):
        img[100:400, 50 + 200 * p:150 + 200 * p] = col
    keys, ts, feats = [], [], []
    for p in range(3):
        for t in (start, start + 1.0):
            keys.append(f"cam_01#{p + 1}")
            ts.append(t)
            bb = [50 + 200 * p + ref_shift, 100, 150 + 200 * p + ref_shift, 400]
            feats.append(body.embed(img, bb))
    lab = data / "outputs" / "label" / run
    lab.mkdir(parents=True)
    np.savez(lab / "features.npz", keys=np.array(keys), feats=np.stack(feats), s_keys=np.array(keys),
             s_t=np.array(ts), s_h=np.full(len(ts), 300.0), s_feats=np.stack(feats))
    suite = data / "outputs" / "eval_suite" / "q"
    suite.mkdir(parents=True)
    sess = {"id": "aaaa1111-x", "short": "aaaa1111", "date": "2026-10-09", "files": {"cam_01": str(video)},
            "start": start, "duration": 4.0, "run": run}
    (suite / "suite.json").write_text(json.dumps({"config": {"gallery": "gal"}, "sessions": [sess]}), encoding="utf-8")
    for p, col in enumerate(COLORS):
        d = data / "enrollment" / "gal" / f"stu_{p}"
        d.mkdir(parents=True)
        e = body.embed(img, [50 + 200 * p, 100, 150 + 200 * p, 400])
        np.save(d / "body_000.npy", e)
        np.save(d / "face_000.npy", _ColorFace().get(img[100:205, 50 + 200 * p:150 + 200 * p])[0].normed_embedding)
    monkeypatch.setattr(m, "_models", lambda: (_ColorFace(), _ColorBody()))
    return m, data, sess, recs


def test_run_end_to_end(tmp_path, monkeypatch):
    m, data, sess, _recs = _setup(tmp_path, monkeypatch)
    html = m.run(argparse.Namespace(suite="q", sessions=["aaaa"], name="q1", every=1.0, seek="auto", force=False))
    out = data / "outputs" / "quality" / "q1"
    assert html.is_file() and (out / "report.md").is_file()
    summ = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    r = summ["results"]["aaaa1111"]
    assert r["face"]["n"] == 12 and r["face"]["detected"] == 1.0  # 3 people × 4 frames (1 s apart)
    assert r["body"]["all"]["auc"] == 1.0
    assert r["face"]["anchored_tracks"] == 3
    assert r["body"]["methods"]["max"]["acc_anchor"] == 1.0 and r["body"]["system_acc_anchor"] == 1.0
    assert (out / "samples_aaaa1111.csv").is_file() and (out / "sheets" / "aaaa1111_faces_by_quality.jpg").is_file()
    # second run reuses the extracted samples (no models needed)
    monkeypatch.setattr(m, "_models", lambda: (_ for _ in ()).throw(AssertionError("re-extracted")))
    m.run(argparse.Namespace(suite="q", sessions=["aaaa"], name="q1", every=1.0, seek="auto", force=False))


def test_misaligned_frames_are_refused(tmp_path, monkeypatch):
    m, data, sess, recs = _setup(tmp_path, monkeypatch, ref_shift=200.0)  # references point at the neighbour
    with pytest.raises(SystemExit):
        m.extract(sess, recs, 1.0, "auto", _ColorFace(), _ColorBody(), tmp_path / "crops")
